"""Live RNN heatmap and PointNet point-cloud posture viewer.

    uv run python scripts/viewer/live_combined.py
    uv run python scripts/viewer/live_combined.py --rnn-checkpoint path/to/rnn.pt
    uv run python scripts/viewer/live_combined.py --pointnet-checkpoint path/to/pointnet.pt
"""

import argparse
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from vt_radar.config.ti_config import ConfigFile
from vt_radar.parsing_utils.parseFrame import parseStandardFrame

if __package__:
    from scripts.viewer.live_range_doppler import connect_radar, live_frames, to_db
else:
    from live_range_doppler import connect_radar, live_frames, to_db

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CFG = REPO / "config/radar/Config_4_posture.cfg"
DEFAULT_RNN_CHECKPOINT = REPO / "results/habrok/focused-rnn/fold-01/refinement/checkpoint.pt"
DEFAULT_POINTNET_CHECKPOINT = (
    REPO / "results/habrok/focused-pointnet/final-local/20261205-134303_pointnet_final/final.pt"
)
POINT_HISTORY = 5


class InvalidFrameInput(ValueError):
    """Raised when a radar frame cannot be used by both trained models."""


class CombinedPrediction:
    """Build one shared consecutive-frame window for RNN and PointNet inference."""

    def __init__(
        self,
        rnn: Any,
        pointnet: Any,
        window_len: int,
        stride: int,
        max_points: int,
        heatmap_shape: tuple[int, int],
    ) -> None:
        from data.windowing import _prep, _window_points

        if min(window_len, stride, max_points) < 1:
            raise ValueError("window_len, stride and max_points must be positive")
        self.rnn = rnn
        self.pointnet = pointnet
        self.window_len = window_len
        self.stride = stride
        self.max_points = max_points
        self.heatmap_shape = heatmap_shape
        self._prep = _prep
        self._window_points = _window_points
        self.heatmaps: deque[np.ndarray] = deque(maxlen=window_len)
        self.point_frames: deque[np.ndarray] = deque(maxlen=window_len)
        self.last_frame_num: int | None = None
        self.frames_since_prediction = 0
        self.has_predicted = False
        self.rnn_prediction: str | None = None
        self.pointnet_prediction: str | None = None
        self.rnn_error: str | None = None
        self.pointnet_error: str | None = None

    def reset(self) -> None:
        """Discard the current sequence and both predictions."""
        self.heatmaps.clear()
        self.point_frames.clear()
        self.last_frame_num = None
        self.frames_since_prediction = 0
        self.has_predicted = False
        self.rnn_prediction = None
        self.pointnet_prediction = None
        self.rnn_error = None
        self.pointnet_error = None

    def push(
        self,
        frame_num: int,
        heatmap: np.ndarray | None,
        points: np.ndarray | None,
    ) -> None:
        """Add one frame and run both models on the same completed window."""
        try:
            if heatmap is None:
                raise ValueError("range-Doppler heatmap is missing")
            prepared_heatmap = self._prep(heatmap, self.heatmap_shape)
            if not np.isfinite(prepared_heatmap).all():
                raise ValueError("range-Doppler heatmap contains non-finite values")
            prepared_points = np.asarray(points, dtype=np.float32)
            if prepared_points.size == 0:
                prepared_points = np.empty((0, 5), dtype=np.float32)
            if prepared_points.ndim != 2 or prepared_points.shape[1] < 5:
                raise ValueError(f"point cloud has shape {prepared_points.shape}, expected (N, >=5)")
            prepared_points = prepared_points[:, :5]
            if not np.isfinite(prepared_points).all():
                raise ValueError("point cloud contains non-finite values")
        except (TypeError, ValueError) as error:
            self.reset()
            raise InvalidFrameInput(str(error)) from error

        if self.last_frame_num is not None and frame_num != self.last_frame_num + 1:
            self.reset()
        self.last_frame_num = frame_num
        self.heatmaps.append(prepared_heatmap)
        self.point_frames.append(prepared_points)

        if len(self.heatmaps) < self.window_len:
            return
        self.frames_since_prediction += 1
        should_predict = not self.has_predicted or self.frames_since_prediction >= self.stride
        if not should_predict:
            return

        rnn_input = np.stack(self.heatmaps, axis=0)[None, ...]
        point_input = self._window_points(
            list(self.point_frames), np.arange(self.window_len), self.max_points
        )[None, ...]
        self.rnn_prediction, self.rnn_error = self._predict(self.rnn, rnn_input)
        self.pointnet_prediction, self.pointnet_error = self._predict(self.pointnet, point_input)
        self.frames_since_prediction = 0
        self.has_predicted = True

    @staticmethod
    def _predict(model: Any, model_input: np.ndarray) -> tuple[str | None, str | None]:
        """Return a model's label, or a visible error without stopping acquisition."""
        try:
            labels = model.predict(model_input)
            if len(labels) != 1:
                raise ValueError(f"expected one prediction, got {len(labels)}")
            return str(labels[0]), None
        except (RuntimeError, TypeError, ValueError) as error:
            return None, f"{type(error).__name__}: {error}"

    @property
    def frames_collected(self) -> int:
        return len(self.heatmaps)


def _extract_points(data: Any) -> np.ndarray:
    """Extract the first five training features from detected points in a frame."""
    count = int(data.num_detected_points)
    if count < 0:
        raise ValueError(f"negative detected-point count: {count}")
    cloud = np.asarray(data.point_cloud, dtype=np.float32)
    if cloud.size == 0:
        if count:
            raise ValueError(f"frame reports {count} points but contains no point data")
        return np.empty((0, 5), dtype=np.float32)
    if cloud.ndim != 2 or cloud.shape[1] < 5 or count > len(cloud):
        raise ValueError(f"point cloud has invalid shape/count: {cloud.shape}, {count}")
    points = cloud[:count, :5].copy()
    if not np.isfinite(points).all():
        raise ValueError("point cloud contains non-finite values")
    return points


def _mark_stale_if_needed(latest: dict[str, Any], now: float, timeout: float) -> None:
    """Clear the displayed frame and predictions after radar data goes stale."""
    last_frame_time = latest["last_frame_time"]
    if latest["status"] is not None or last_frame_time is None or now - last_frame_time < timeout:
        return
    latest["heatmap"] = None
    latest["frame_num"] = None
    latest["points"] = np.empty((0, 5), dtype=np.float32)
    latest["point_history"].clear()
    latest["rnn_prediction"] = None
    latest["pointnet_prediction"] = None
    latest["rnn_error"] = None
    latest["pointnet_error"] = None
    latest["frames_collected"] = 0
    latest["t"].clear()
    latest["status"] = "No recent radar frames"


def _display_prediction(prediction: str | None, error: str | None, frames: int, window_len: int) -> str:
    if error:
        return f"Inference error: {error.split(':', 1)[0]}"
    if prediction is None:
        return f"Collecting frames: {frames}/{window_len}"
    if prediction == "lying":
        return "LYING"
    if prediction == "not_lying":
        return "NOT LYING"
    return prediction.replace("_", " ").upper()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rnn-checkpoint", default=str(DEFAULT_RNN_CHECKPOINT))
    parser.add_argument("--pointnet-checkpoint", default=str(DEFAULT_POINTNET_CHECKPOINT))
    parser.add_argument(
        "--cfg-file",
        default=str(DEFAULT_CFG),
        help="TI profile (default: Config_4 posture recording profile)",
    )
    args = parser.parse_args()

    from config.loader import load_data_config
    from models.pointnet import PointNet
    from models.rnn import RNN

    rnn, rnn_windowing = RNN.load(args.rnn_checkpoint)
    pointnet, pointnet_windowing = PointNet.load(args.pointnet_checkpoint)
    if rnn_windowing != pointnet_windowing:
        raise ValueError(
            "RNN and PointNet checkpoints have incompatible window settings: "
            f"{rnn_windowing} != {pointnet_windowing}"
        )
    window_len = int(rnn_windowing["window_len"])
    max_points = int(rnn_windowing["max_points"])
    stride = load_data_config(REPO).windowing.stride

    cfg = ConfigFile()
    cfg.parseCfg(args.cfg_file)
    sensor = cfg.sensor()
    range_bins, doppler_bins = sensor.range_bins, sensor.doppler_bins
    heatmap_shape = (len(range_bins), len(doppler_bins))
    if heatmap_shape != (256, 16):
        raise ValueError(f"the trained models require 256x16 heatmaps, got {heatmap_shape}")
    frame_cfg = next(line.split() for line in cfg.cfg if line.startswith("frameCfg"))
    sensor_fps = 1000 / float(frame_cfg[5])
    no_recent_timeout = max(2.0, 3.0 / sensor_fps)
    predictor = CombinedPrediction(rnn, pointnet, window_len, stride, max_points, heatmap_shape)

    print(f"Radar profile: {args.cfg_file} | {sensor_fps:g} FPS | {window_len} frames per prediction window", flush=True)
    uart = connect_radar(cfg)
    latest: dict[str, Any] = {
        "heatmap": None,
        "frame_num": None,
        "points": np.empty((0, 5), dtype=np.float32),
        "point_history": deque(maxlen=POINT_HISTORY),
        "rnn_prediction": None,
        "pointnet_prediction": None,
        "rnn_error": None,
        "pointnet_error": None,
        "frames_collected": 0,
        "status": None,
        "last_frame_time": None,
        "t": deque(maxlen=20),
    }
    latest_lock = threading.Lock()
    stop = threading.Event()

    def clear_prediction_state() -> None:
        predictor.reset()
        with latest_lock:
            latest["rnn_prediction"] = None
            latest["pointnet_prediction"] = None
            latest["rnn_error"] = None
            latest["pointnet_error"] = None
            latest["frames_collected"] = 0
            latest["point_history"].clear()

    def finish_reader(status: str) -> None:
        predictor.reset()
        with latest_lock:
            latest["heatmap"] = None
            latest["frame_num"] = None
            latest["points"] = np.empty((0, 5), dtype=np.float32)
            latest["point_history"].clear()
            latest["rnn_prediction"] = None
            latest["pointnet_prediction"] = None
            latest["rnn_error"] = None
            latest["pointnet_error"] = None
            latest["frames_collected"] = 0
            latest["t"].clear()
            latest["last_frame_time"] = None
            latest["status"] = status

    def reader() -> None:
        frames = live_frames(uart)
        reader_status: str | None = None
        last_valid_frame_time: float | None = None
        try:
            while not stop.is_set():
                try:
                    raw = next(frames)
                except StopIteration:
                    reader_status = "Radar disconnected"
                    break
                except Exception as error:
                    reader_status = "Radar disconnected"
                    print(f"radar input failed: {type(error).__name__}: {error}", flush=True)
                    break
                if not raw:
                    clear_prediction_state()
                    continue
                try:
                    data = parseStandardFrame(raw, cfg)
                except Exception as error:
                    clear_prediction_state()
                    print(f"skipped corrupt frame: {type(error).__name__}: {error}", flush=True)
                    continue
                if data.error:
                    clear_prediction_state()
                    print(f"skipped invalid frame {data.frame_num}: parser error {data.error}", flush=True)
                    continue

                now = time.monotonic()
                previous_frame_num = predictor.last_frame_num
                if last_valid_frame_time is not None and now - last_valid_frame_time >= no_recent_timeout:
                    clear_prediction_state()
                    previous_frame_num = None
                try:
                    points = _extract_points(data)
                    predictor.push(data.frame_num, data.range_doppler_heatmap, points)
                except (InvalidFrameInput, TypeError, ValueError) as error:
                    clear_prediction_state()
                    print(f"skipped invalid frame {data.frame_num}: {error}", flush=True)
                    continue

                if previous_frame_num is not None and data.frame_num != previous_frame_num + 1:
                    with latest_lock:
                        latest["point_history"].clear()
                points_for_display = points[:, :4].copy()
                last_valid_frame_time = now
                with latest_lock:
                    latest["heatmap"] = data.range_doppler_heatmap
                    latest["frame_num"] = data.frame_num
                    latest["points"] = points
                    latest["point_history"].append(points_for_display)
                    latest["last_frame_time"] = now
                    latest["status"] = None
                    latest["t"].append(now)
                    latest["rnn_prediction"] = predictor.rnn_prediction
                    latest["pointnet_prediction"] = predictor.pointnet_prediction
                    latest["rnn_error"] = predictor.rnn_error
                    latest["pointnet_error"] = predictor.pointnet_error
                    latest["frames_collected"] = predictor.frames_collected
                for name, error in (("RNN", predictor.rnn_error), ("PointNet", predictor.pointnet_error)):
                    if error:
                        print(f"{name} inference failed: {error}", flush=True)
        except Exception as error:
            reader_status = "Radar disconnected"
            print(f"radar reader failed: {type(error).__name__}: {error}", flush=True)
        finally:
            try:
                frames.close()
            except Exception as error:
                if reader_status is None:
                    reader_status = "Radar disconnected"
                print(f"radar cleanup failed: {type(error).__name__}: {error}", flush=True)
            if not stop.is_set():
                finish_reader(reader_status or "Radar disconnected")

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()

    fig = plt.figure(figsize=(14, 7))
    grid = fig.add_gridspec(1, 2, width_ratios=[2, 1])
    ax_rd = fig.add_subplot(grid[0, 0])
    ax_pc = fig.add_subplot(grid[0, 1], projection="3d")
    blank = np.zeros(heatmap_shape, dtype=np.float32)
    extent = (doppler_bins[0], doppler_bins[-1], range_bins[0], range_bins[-1])
    image = ax_rd.imshow(blank, origin="lower", aspect="auto", extent=extent, cmap="viridis")
    fig.colorbar(image, ax=ax_rd, label="power (dB, approx.)")
    ax_rd.set_xlabel("Doppler (m/s)")
    ax_rd.set_ylabel("Range (m)")

    max_range = float(range_bins[-1])
    max_velocity = float(np.abs(doppler_bins).max())
    norm = plt.Normalize(-max_velocity, max_velocity)
    scatter = ax_pc.scatter([], [], [], c=[], cmap="coolwarm", norm=norm, s=12)
    fig.colorbar(scatter, ax=ax_pc, label="radial velocity (m/s)", shrink=0.7)
    ax_pc.set_xlim(-max_range / 2, max_range / 2)
    ax_pc.set_ylim(0, max_range)
    ax_pc.set_zlim(-2, 2)
    ax_pc.set_xlabel("x (m)")
    ax_pc.set_ylabel("y (m)")
    ax_pc.set_zlabel("z (m)")
    ax_pc.scatter([0], [0], [0], marker="^", c="k", s=40)
    ax_rd.set_title("RNN")
    ax_pc.set_title("PointNet")
    header = fig.suptitle("Connecting to radar ...")

    def update(_: int) -> None:
        with latest_lock:
            _mark_stale_if_needed(latest, time.monotonic(), no_recent_timeout)
            heatmap = latest["heatmap"]
            frame_num = latest["frame_num"]
            point_count = len(latest["points"])
            point_history = list(latest["point_history"])
            points = (
                np.concatenate(point_history, axis=0)
                if point_history
                else np.empty((0, 4), dtype=np.float32)
            )
            rnn_prediction = latest["rnn_prediction"]
            pointnet_prediction = latest["pointnet_prediction"]
            rnn_error = latest["rnn_error"]
            pointnet_error = latest["pointnet_error"]
            frames_collected = latest["frames_collected"]
            status = latest["status"]
            last_frame_time = latest["last_frame_time"]
            timestamps = list(latest["t"])

        if heatmap is None:
            image.set_data(blank)
            image.set_clim(0, 1)
        else:
            db = np.fft.fftshift(to_db(heatmap), axes=1)
            image.set_data(db)
            image.set_clim(*np.percentile(db, [5, 99.5]))

        scatter._offsets3d = (points[:, 0], points[:, 1], points[:, 2])
        scatter.set_array(points[:, 3])
        ax_rd.set_title(
            "RNN: " + _display_prediction(rnn_prediction, rnn_error, frames_collected, window_len)
        )
        ax_pc.set_title(
            "PointNet: " + _display_prediction(pointnet_prediction, pointnet_error, frames_collected, window_len)
        )

        rate = (
            (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
            if len(timestamps) > 1 and timestamps[-1] > timestamps[0]
            else 0.0
        )
        if status is not None:
            header.set_text(status)
        elif last_frame_time is None:
            header.set_text("Connected | waiting for radar frames ...")
        else:
            frame_text = f"Frame {frame_num}" if frame_num is not None else "waiting for radar frames"
            header.set_text(f"Connected | {frame_text} | {rate:.1f} FPS | {point_count} points in latest frame")

    _ = FuncAnimation(fig, update, interval=50, cache_frame_data=False)
    plt.tight_layout()
    try:
        plt.show()
    finally:
        stop.set()
        thread.join(timeout=2)
        if thread.is_alive():
            try:
                uart.dataCom.close()
            except Exception as error:
                print(f"radar shutdown failed: {type(error).__name__}: {error}", flush=True)
            thread.join(timeout=2)


if __name__ == "__main__":
    main()
