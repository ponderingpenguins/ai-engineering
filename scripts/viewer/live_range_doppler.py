"""Live range-Doppler heatmap from a TI mmWave radar connected over USB.

    uv run python scripts/viewer/live_range_doppler.py
    uv run python scripts/viewer/live_range_doppler.py --replay data/raw/floor_posture_dataset/data/room1/<session>
    uv run python scripts/viewer/live_range_doppler.py --checkpoint results/habrok/focused-rnn/fold-01/refinement/checkpoint.pt
    uv run python scripts/viewer/live_range_doppler.py --replay data/raw/floor_posture_dataset/data/room1/<session> --checkpoint results/habrok/focused-rnn/fold-01/refinement/checkpoint.pt

The cfg must enable the range-Doppler TLV (6th guiMonitor field = 1). Config_4 does.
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

DEFAULT_CFG = Path(__file__).resolve().parents[2] / "config/radar/Config_4.cfg"
REPO = Path(__file__).resolve().parents[2]


class InvalidHeatmapError(ValueError):
    """Raised when a decoded heatmap cannot be prepared for the checkpoint."""


class LivePrediction:
    """Build consecutive preprocessed heatmap windows and predict at the configured stride."""

    def __init__(self, model: Any, window_len: int, stride: int, shape: tuple[int, int]) -> None:
        from data.windowing import _prep

        if window_len < 1 or stride < 1:
            raise ValueError("window_len and stride must be positive")
        self.model = model
        self.window_len = window_len
        self.stride = stride
        self.shape = shape
        self._prep = _prep
        self.frames: deque[np.ndarray] = deque(maxlen=window_len)
        self.last_frame_num: int | None = None
        self.frames_since_prediction = 0
        self.prediction: str | None = None

    def reset(self) -> None:
        self.frames.clear()
        self.last_frame_num = None
        self.frames_since_prediction = 0
        self.prediction = None

    def push(self, frame_num: int, heatmap: np.ndarray | None) -> str | None:
        if heatmap is None:
            self.reset()
            return None
        try:
            prepared = self._prep(heatmap, self.shape)
        except ValueError as e:
            self.reset()
            raise InvalidHeatmapError(str(e)) from e

        if self.last_frame_num is not None and frame_num != self.last_frame_num + 1:
            self.reset()
        self.last_frame_num = frame_num
        self.frames.append(prepared)
        if len(self.frames) == self.window_len:
            self.frames_since_prediction += 1
            if self.prediction is None or self.frames_since_prediction >= self.stride:
                x = np.stack(self.frames, axis=0)[None, ...]
                self.prediction = str(self.model.predict(x)[0])
                self.frames_since_prediction = 0
        return self.prediction

    @property
    def frames_collected(self) -> int:
        return len(self.frames)


def _mark_stale_if_needed(latest: dict, now: float, timeout: float) -> None:
    last_frame_time = latest["last_frame_time"]
    if latest["status"] is not None or last_frame_time is None or now - last_frame_time < timeout:
        return
    latest["heatmap"] = None
    latest["frame_num"] = None
    latest["prediction"] = None
    latest["frames_collected"] = 0
    latest["t"].clear()
    latest["status"] = "No recent radar frames"


def to_db(heatmap: np.ndarray) -> np.ndarray:
    # TI sends log2 magnitude in Q9; x / 512 * 6 is roughly dB.
    return heatmap.astype(np.float32) / 512 * 6


def connect_radar(cfg: ConfigFile):
    from vt_radar.recording_utils.record_tlv import find_com_ports, uartParser

    cli, data = find_com_ports()
    if cli is None or data is None:
        raise SystemExit(
            "Radar not found on any serial port. Check that the EVM shows on USB "
            "(System Information > USB) and that the Silicon Labs CP210x driver is installed."
        )
    uart = uartParser("SDK Out of Box Demo")
    uart.connectComPorts(cli, data)
    uart.sendCfg(cfg.cfg)
    return uart


def live_frames(uart):
    try:
        yield from uart.read_continuous()
    finally:
        try:
            uart.cliCom.write(b"sensorStop\n")
        finally:
            try:
                uart.cliCom.close()
            finally:
                uart.dataCom.close()


def replay_frames(directory: str, cfg: ConfigFile, fps: float):
    from vt_radar.data.dataset import read_directory

    for frame in read_directory(directory, config=cfg):
        yield frame.frame
        time.sleep(1 / fps)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cfg-file", default=str(DEFAULT_CFG))
    parser.add_argument("--replay", help="recording directory to play back instead of the live radar")
    parser.add_argument("--checkpoint", help="RNN checkpoint for live posture predictions")
    parser.add_argument("--remove-static", action="store_true", help="subtract a running background (hides static clutter)")
    args = parser.parse_args()

    cfg_path = args.cfg_file
    if args.replay:
        cfgs = sorted(Path(args.replay).glob("*.cfg"))
        cfg_path = str(cfgs[0]) if cfgs else cfg_path
    cfg = ConfigFile()
    cfg.parseCfg(cfg_path)
    sensor = cfg.sensor()
    range_bins, doppler_bins = sensor.range_bins, sensor.doppler_bins
    frame_cfg = next(line.split() for line in cfg.cfg if line.startswith("frameCfg"))
    fps = 1000 / float(frame_cfg[5])
    no_recent_timeout = max(2.0, 3.0 / fps)

    predictor = None
    window_len = 0
    if args.checkpoint:
        from config.loader import load_data_config
        from models.rnn import RNN

        model, checkpoint_windowing = RNN.load(args.checkpoint)
        window_len = int(checkpoint_windowing["window_len"])
        stride = load_data_config(REPO).windowing.stride
        predictor = LivePrediction(model, window_len, stride, (len(range_bins), len(doppler_bins)))

    uart = None if args.replay else connect_radar(cfg)

    latest: dict = {
        "heatmap": None,
        "frame_num": None,
        "prediction": None,
        "frames_collected": 0,
        "status": None,
        "last_frame_time": None,
        "t": deque(maxlen=20),
    }
    latest_lock = threading.Lock()
    stop = threading.Event()

    def sync_prediction():
        if predictor is None:
            return
        with latest_lock:
            latest["prediction"] = predictor.prediction
            latest["frames_collected"] = predictor.frames_collected

    def finish_reader(status: str):
        if predictor is not None:
            predictor.reset()
        with latest_lock:
            latest["heatmap"] = None
            latest["frame_num"] = None
            latest["prediction"] = None
            latest["frames_collected"] = 0
            latest["t"].clear()
            latest["last_frame_time"] = None
            latest["status"] = status

    def reader():
        frames = replay_frames(args.replay, cfg, fps) if args.replay else live_frames(uart)
        reader_status = None
        last_valid_frame_time = None
        try:
            while not stop.is_set():
                try:
                    raw = next(frames)
                except StopIteration:
                    reader_status = "Replay finished" if args.replay else "Radar disconnected"
                    break
                except Exception as e:
                    reader_status = "Replay error" if args.replay else "Radar disconnected"
                    print(f"reader input failed: {type(e).__name__}: {e}", flush=True)
                    break
                if not raw:
                    if predictor is not None:
                        predictor.reset()
                        sync_prediction()
                    continue
                try:
                    data = parseStandardFrame(raw, cfg)
                except Exception as e:  # a partial/garbled frame (e.g. right after reconnecting): skip it
                    if predictor is not None:
                        predictor.reset()
                        sync_prediction()
                    print(f"skipped corrupt frame: {type(e).__name__}: {e}", flush=True)
                    continue
                heatmap = data.range_doppler_heatmap
                if data.error:
                    if predictor is not None:
                        predictor.reset()
                        sync_prediction()
                    print(f"skipped invalid frame {data.frame_num}: parser error {data.error}", flush=True)
                    continue
                if heatmap is None:
                    if predictor is not None:
                        predictor.push(data.frame_num, None)
                        sync_prediction()
                    continue
                now = time.monotonic()
                if predictor is not None:
                    if (
                        last_valid_frame_time is not None
                        and now - last_valid_frame_time >= no_recent_timeout
                    ):
                        predictor.reset()
                    try:
                        predictor.push(data.frame_num, heatmap)
                    except InvalidHeatmapError as e:
                        predictor.reset()
                        sync_prediction()
                        print(f"skipped invalid frame {data.frame_num}: {e}", flush=True)
                        continue
                    sync_prediction()
                last_valid_frame_time = now
                with latest_lock:
                    latest["heatmap"] = heatmap
                    latest["frame_num"] = data.frame_num
                    latest["last_frame_time"] = now
                    latest["status"] = None
                    latest["t"].append(now)
        except Exception as e:
            reader_status = "Replay error" if args.replay else "Reader error"
            print(f"reader failed: {type(e).__name__}: {e}", flush=True)
        finally:
            try:
                frames.close()
            except Exception as e:
                if reader_status is None:
                    reader_status = "Replay error" if args.replay else "Radar disconnected"
                print(f"reader cleanup failed: {type(e).__name__}: {e}", flush=True)
            if not stop.is_set():
                if reader_status is None:
                    reader_status = "Replay finished" if args.replay else "Radar disconnected"
                finish_reader(reader_status)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()

    fig, (ax_rd, ax_rp) = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": [2, 1]})
    blank = np.zeros((len(range_bins), len(doppler_bins)))
    extent = (doppler_bins[0], doppler_bins[-1], range_bins[0], range_bins[-1])
    image = ax_rd.imshow(blank, origin="lower", aspect="auto", extent=extent, cmap="viridis")
    fig.colorbar(image, ax=ax_rd, label="power (dB, approx.)")
    ax_rd.set_xlabel("Doppler (m/s)")
    ax_rd.set_ylabel("Range (m)")
    (profile_line,) = ax_rp.plot(blank[:, 0], range_bins)
    ax_rp.set_xlabel("power at 0 m/s (dB)")
    ax_rp.set_ylim(range_bins[0], range_bins[-1])
    title = fig.suptitle("waiting for radar frames ...")
    background: dict = {"db": None}
    window_seconds = window_len / fps if predictor is not None else 0

    def update(_):
        with latest_lock:
            _mark_stale_if_needed(latest, time.monotonic(), no_recent_timeout)
            heatmap = latest["heatmap"]
            frame_num = latest["frame_num"]
            prediction = latest["prediction"]
            frames_collected = latest["frames_collected"]
            status = latest["status"]
            ts = list(latest["t"])
        if status is not None:
            image.set_data(blank)
            image.set_clim(0, 1)
            profile_line.set_xdata(blank[:, 0])
            ax_rp.set_xlim(-1, 1)
            title.set_text(status)
            return
        if heatmap is not None:
            db = to_db(heatmap)
            profile = db[:, 0]
            if args.remove_static:
                bg = background["db"]
                background["db"] = db if bg is None else 0.95 * bg + 0.05 * db
                db = db - background["db"]
            db = np.fft.fftshift(db, axes=1)
            image.set_data(db)
            lo, hi = np.percentile(db, [5, 99.5])
            image.set_clim(lo, hi)
            profile_line.set_xdata(profile)
            ax_rp.set_xlim(profile.min() - 1, profile.max() + 1)
        rate = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else 0
        frame_text = f"frame {frame_num}" if frame_num is not None else "waiting for radar frames"
        title_text = f"{frame_text}  |  {rate:.1f} fps"
        if predictor is not None:
            if prediction is None:
                title_text += f"  |  Collecting frames: {frames_collected}/{window_len}"
            else:
                title_text += (
                    f"  |  Prediction: {prediction} "
                    f"(lying means detected somewhere in the last {window_len} frames, "
                    f"~{window_seconds:.1f} s)"
                )
        title.set_text(title_text)

    anim = FuncAnimation(fig, update, interval=50, cache_frame_data=False)  # noqa: F841
    plt.tight_layout()
    try:
        plt.show()
    finally:
        stop.set()
        thread.join(timeout=2)


if __name__ == "__main__":
    main()
