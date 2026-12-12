import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from config import loader
from models.rnn import RNN
from scripts.viewer import live_range_doppler as viewer
from scripts.viewer.live_range_doppler import LivePrediction, _mark_stale_if_needed


class FakeModel:
    def __init__(self):
        self.inputs = []

    def predict(self, x):
        self.inputs.append(x)
        return np.asarray(["not_lying"])


def test_live_prediction_preprocesses_and_uses_configured_stride():
    model = FakeModel()
    predictor = LivePrediction(model, window_len=16, stride=8, shape=(256, 16))
    heatmap = np.ones((256, 16), dtype=np.float32)

    for frame_num in range(14, 30):
        prediction = predictor.push(frame_num, heatmap)

    assert prediction == "not_lying"
    assert model.inputs[0].shape == (1, 16, 1, 256, 16)
    np.testing.assert_allclose(model.inputs[0][0, 0, 0], np.log1p(heatmap))

    for frame_num in range(30, 37):
        predictor.push(frame_num, heatmap)
    assert len(model.inputs) == 1
    predictor.push(37, heatmap)
    assert len(model.inputs) == 2


def test_live_prediction_resets_on_gaps_restarts_and_invalid_frames():
    model = FakeModel()
    predictor = LivePrediction(model, window_len=16, stride=8, shape=(256, 16))
    heatmap = np.ones((256, 16), dtype=np.float32)

    for frame_num in range(14, 30):
        predictor.push(frame_num, heatmap)
    assert predictor.prediction == "not_lying"

    predictor.push(31, heatmap)
    assert predictor.frames_collected == 1
    assert predictor.prediction is None
    for frame_num in range(32, 47):
        predictor.push(frame_num, heatmap)
    assert predictor.prediction == "not_lying"
    assert len(model.inputs) == 2

    predictor.push(4, heatmap)
    assert predictor.frames_collected == 1
    assert predictor.prediction is None
    predictor.push(5, None)
    assert predictor.frames_collected == 0
    assert predictor.prediction is None


def test_live_prediction_clears_state_when_heatmap_shape_is_invalid():
    predictor = LivePrediction(FakeModel(), window_len=2, stride=1, shape=(256, 16))
    predictor.push(1, np.ones((256, 16), dtype=np.float32))

    with pytest.raises(ValueError, match="expected"):
        predictor.push(2, np.ones((16, 256), dtype=np.float32))

    assert predictor.frames_collected == 0
    assert predictor.prediction is None


def test_stale_frame_clears_prediction_heatmap_and_rate_history():
    latest = {
        "heatmap": np.ones((2, 2)),
        "frame_num": 19,
        "prediction": "lying",
        "frames_collected": 16,
        "status": None,
        "last_frame_time": 10.0,
        "t": [9.8, 10.0],
    }

    _mark_stale_if_needed(latest, now=11.9, timeout=2.0)
    assert latest["prediction"] == "lying"

    _mark_stale_if_needed(latest, now=12.0, timeout=2.0)
    assert latest["status"] == "No recent radar frames"
    assert latest["heatmap"] is None
    assert latest["frame_num"] is None
    assert latest["prediction"] is None
    assert latest["frames_collected"] == 0
    assert latest["t"] == []


@pytest.mark.parametrize(
    ("use_replay", "expected_status"),
    [(True, "Replay finished"), (False, "Radar disconnected")],
)
def test_viewer_clears_live_display_when_reader_finishes(monkeypatch, use_replay, expected_status):
    model = FakeModel()

    class FakeConfigFile:
        cfg = ["frameCfg 0 0 0 0 200"]

        def parseCfg(self, _path):
            pass

        def sensor(self):
            return SimpleNamespace(range_bins=np.arange(2), doppler_bins=np.arange(2))

    def frames():
        yield b"1"
        yield b"2"

    monkeypatch.setattr(viewer, "ConfigFile", FakeConfigFile)
    monkeypatch.setattr(viewer, "parseStandardFrame", lambda raw, _cfg: SimpleNamespace(
        frame_num=int(raw), error=0, range_doppler_heatmap=np.ones((2, 2), dtype=np.float32)
    ))
    monkeypatch.setattr(viewer, "replay_frames", lambda *_args: frames())
    monkeypatch.setattr(viewer, "live_frames", lambda _uart: frames())
    monkeypatch.setattr(viewer, "connect_radar", lambda _cfg: object())
    monkeypatch.setattr(RNN, "load", classmethod(lambda _cls, _path: (model, {"window_len": 1})))
    monkeypatch.setattr(
        loader, "load_data_config", lambda _root: SimpleNamespace(windowing=SimpleNamespace(stride=1))
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["live_range_doppler.py", "--checkpoint", "checkpoint.pt"]
        + (["--replay", "recording"] if use_replay else []),
    )

    animation = {}

    def capture_animation(fig, update, **_kwargs):
        animation["fig"] = fig
        animation["update"] = update
        return object()

    monkeypatch.setattr(viewer, "FuncAnimation", capture_animation)

    def show_until_reader_finishes():
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            animation["update"](0)
            title = animation["fig"]._suptitle.get_text()
            if title == expected_status:
                assert "Prediction:" not in title
                assert "fps" not in title
                assert np.count_nonzero(animation["fig"].axes[0].images[0].get_array()) == 0
                return
            time.sleep(0.01)
        pytest.fail(f"viewer did not display {expected_status!r}")

    monkeypatch.setattr(viewer.plt, "show", show_until_reader_finishes)

    viewer.main()

    assert len(model.inputs) == 2
    viewer.plt.close(animation["fig"])
