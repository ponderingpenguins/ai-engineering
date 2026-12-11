import numpy as np
import pytest

from scripts.viewer import live_range_doppler
from scripts.viewer.live_combined import (
    CombinedPrediction,
    InvalidFrameInput,
    _extract_points,
    _mark_stale_if_needed,
)
from vt_radar.config.ti_config import ConfigFile
from vt_radar.data.dataset import read_directory
from vt_radar.parsing_utils.parseFrame import parseStandardFrame


class FakeModel:
    def __init__(self, label):
        self.label = label
        self.inputs = []

    def predict(self, model_input):
        self.inputs.append(model_input.copy())
        return np.asarray([self.label])


def test_combined_prediction_preprocesses_and_synchronizes_both_models():
    rnn = FakeModel("lying")
    pointnet = FakeModel("not_lying")
    predictor = CombinedPrediction(rnn, pointnet, 2, 2, 4, (2, 2))
    heatmap = np.full((2, 2), 3, dtype=np.float32)
    first_points = np.asarray([[1, 2, 3, 4, 5]], dtype=np.float32)

    predictor.push(10, heatmap, first_points)
    assert predictor.frames_collected == 1
    assert not rnn.inputs
    predictor.push(11, heatmap * 2, np.empty((0, 5), dtype=np.float32))

    assert predictor.rnn_prediction == "lying"
    assert predictor.pointnet_prediction == "not_lying"
    assert len(rnn.inputs) == len(pointnet.inputs) == 1
    assert rnn.inputs[0].shape == (1, 2, 1, 2, 2)
    np.testing.assert_allclose(rnn.inputs[0][0, :, 0], np.log1p([heatmap, heatmap * 2]))
    assert pointnet.inputs[0].shape == (1, 4, 7)
    np.testing.assert_allclose(pointnet.inputs[0][0, 0, :6], [1, 2, 3, 4, 5, 0])
    np.testing.assert_array_equal(pointnet.inputs[0][0, :, 6], [1, 0, 0, 0])


def test_combined_prediction_uses_stride_and_resets_on_missing_frames_or_restarts():
    rnn = FakeModel("lying")
    pointnet = FakeModel("not_lying")
    predictor = CombinedPrediction(rnn, pointnet, 3, 2, 2, (2, 2))
    heatmap = np.ones((2, 2), dtype=np.float32)
    empty = np.empty((0, 5), dtype=np.float32)

    for frame_num in (20, 21, 22):
        predictor.push(frame_num, heatmap, empty)
    assert len(rnn.inputs) == 1
    predictor.push(23, heatmap, empty)
    assert len(rnn.inputs) == 1
    predictor.push(24, heatmap, empty)
    assert len(rnn.inputs) == len(pointnet.inputs) == 2

    predictor.push(26, heatmap, empty)
    assert predictor.frames_collected == 1
    assert predictor.rnn_prediction is None
    for frame_num in range(27, 29):
        predictor.push(frame_num, heatmap, empty)
    assert len(rnn.inputs) == 3

    predictor.push(1, heatmap, empty)
    assert predictor.frames_collected == 1
    assert predictor.rnn_prediction is None


def test_invalid_inputs_reset_the_shared_window():
    predictor = CombinedPrediction(FakeModel("lying"), FakeModel("not_lying"), 2, 1, 2, (2, 2))
    heatmap = np.ones((2, 2), dtype=np.float32)
    empty = np.empty((0, 5), dtype=np.float32)
    predictor.push(1, heatmap, empty)

    with pytest.raises(InvalidFrameInput, match="expected"):
        predictor.push(2, np.ones((2, 3), dtype=np.float32), empty)

    assert predictor.frames_collected == 0
    assert predictor.rnn_prediction is None
    assert predictor.pointnet_prediction is None


def test_empty_point_cloud_is_valid_but_inconsistent_point_count_is_rejected():
    data = type("Frame", (), {"num_detected_points": 0, "point_cloud": []})()
    assert _extract_points(data).shape == (0, 5)
    data.num_detected_points = 1
    with pytest.raises(ValueError, match="contains no point data"):
        _extract_points(data)


def test_stale_frames_clear_both_predictions_and_display_history():
    latest = {
        "heatmap": np.ones((2, 2)),
        "frame_num": 19,
        "points": np.ones((1, 5)),
        "point_history": [np.ones((1, 4))],
        "rnn_prediction": "lying",
        "pointnet_prediction": "not_lying",
        "rnn_error": None,
        "pointnet_error": None,
        "frames_collected": 16,
        "status": None,
        "last_frame_time": 10.0,
        "t": [9.8, 10.0],
    }

    _mark_stale_if_needed(latest, now=11.9, timeout=2.0)
    assert latest["rnn_prediction"] == "lying"

    _mark_stale_if_needed(latest, now=12.0, timeout=2.0)
    assert latest["status"] == "No recent radar frames"
    assert latest["heatmap"] is None
    assert latest["frame_num"] is None
    assert latest["rnn_prediction"] is None
    assert latest["pointnet_prediction"] is None
    assert latest["frames_collected"] == 0
    assert latest["point_history"] == []
    assert latest["t"] == []


def test_recorded_config4_frames_feed_both_models_from_one_shared_window():
    from pathlib import Path

    recording = Path("data/raw/floor_posture_dataset/data/room1/Config_4__Artem_reduceClutter")
    cfg = ConfigFile()
    cfg.parseCfg(str(recording / "Config_4.cfg"))
    rnn = FakeModel("lying")
    pointnet = FakeModel("not_lying")
    predictor = CombinedPrediction(rnn, pointnet, 16, 8, 128, (256, 16))

    for frame in read_directory(str(recording), config=cfg):
        parsed = parseStandardFrame(frame.frame, cfg)
        if parsed.error:
            predictor.reset()
            continue
        predictor.push(
            parsed.frame_num,
            parsed.range_doppler_heatmap,
            _extract_points(parsed),
        )
        if predictor.has_predicted:
            break

    assert predictor.has_predicted
    assert len(rnn.inputs) == len(pointnet.inputs) == 1
    assert rnn.inputs[0].shape == (1, 16, 1, 256, 16)
    assert pointnet.inputs[0].shape == (1, 128, 7)
    assert pointnet.inputs[0][..., 6].sum() > 0


def test_live_frame_generator_closes_both_serial_ports_even_if_stop_fails():
    class Port:
        def __init__(self, fails_on_write=False):
            self.closed = False
            self.fails_on_write = fails_on_write

        def write(self, _):
            if self.fails_on_write:
                raise OSError("serial port already disconnected")

        def close(self):
            self.closed = True

    class Radar:
        cliCom = Port(fails_on_write=True)
        dataCom = Port()

        def read_continuous(self):
            yield b"frame"

    radar = Radar()
    frames = live_range_doppler.live_frames(radar)
    assert next(frames) == b"frame"
    with pytest.raises(OSError, match="disconnected"):
        frames.close()

    assert radar.cliCom.closed
    assert radar.dataCom.closed
