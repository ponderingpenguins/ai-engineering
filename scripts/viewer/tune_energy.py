"""Tune one recording-quality energy function at a time, live from the radar or from a replay.

    uv run python scripts/viewer/tune_energy.py --term visibility --reference data/quality/room1_reference.npz
    uv run python scripts/viewer/tune_energy.py --term point_count --replay data/raw/.../<session>

Every full 16-frame window is plotted against the threshold, with its penalty and the share of windows
the threshold penalises, so you can see how the term reacts as you move around and change the setup.

Keys:
    up/down raise / lower the threshold by 5 %
    w       write the threshold to config/quality.yaml
    c       clear the collected windows
    b       collect a new empty-room reference (leave the room first)

Terms, the window measurement each one penalises, and its threshold in config/quality.yaml:
    visibility    visibility_median      visibility_min     penalised below the threshold
    point_count   roi_points             roi_points_min     penalised below the threshold
    empty_frames  empty_frame_fraction   empty_frames_max   penalised above the threshold
"""

import argparse
import re
import threading
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from live_range_doppler import DEFAULT_CFG, connect_radar, live_frames, replay_frames
from matplotlib.animation import FuncAnimation
from vt_radar.config.ti_config import ConfigFile
from vt_radar.parsing_utils.parseFrame import parseStandardFrame
from vt_radar.quality import (
    REPO,
    EmptyReference,
    QualityMonitor,
    context_from_config,
    load_policy,
    points_from_frame,
    window_measurements,
    window_penalties,
)

# term: (window measurement, threshold key, side of the threshold that is penalised)
TERMS = {
    "visibility": ("visibility_median", "visibility_min", "below"),
    "point_count": ("roi_points", "roi_points_min", "below"),
    "empty_frames": ("empty_frame_fraction", "empty_frames_max", "above"),
}
HISTORY_S = 120.0
STEP = 1.05
QUALITY_YAML = REPO / "config/quality.yaml"


def write_threshold(key: str, value: float, path: Path = QUALITY_YAML) -> None:
    """Replace one `  key: value` line under thresholds, keeping the file's comments and layout."""
    text = path.read_text()
    new, n = re.subn(rf"^(\s+{re.escape(key)}:\s*)[^\s#]+", rf"\g<1>{value:.4g}", text, count=1, flags=re.M)
    if n != 1:
        raise ValueError(f"{key} not found in {path}")
    path.write_text(new)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--term", choices=TERMS, default="visibility")
    parser.add_argument("--cfg-file", default=str(DEFAULT_CFG))
    parser.add_argument("--replay", help="recording directory to play back instead of the live radar")
    parser.add_argument("--reference", type=Path, help="empty-room reference .npz to load, and to save a new one to")
    args = parser.parse_args()

    measurement, threshold_key, side = TERMS[args.term]
    cfg_path = args.cfg_file
    if args.replay:
        cfgs = sorted(Path(args.replay).glob("*.cfg"))
        cfg_path = str(cfgs[0]) if cfgs else cfg_path
    cfg = ConfigFile()
    cfg.parseCfg(cfg_path)
    policy = load_policy()
    context = context_from_config(cfg, policy)
    frame_cfg = next(line.split() for line in cfg.cfg if line.startswith("frameCfg"))
    fps = 1000 / float(frame_cfg[5])

    reference = None
    if args.reference and args.reference.exists():
        try:
            reference = EmptyReference.load(args.reference, context)
            print(f"loaded reference {args.reference}")
        except ValueError as e:
            print(f"reference not used: {e}")
    if args.term == "visibility" and reference is None:
        print(f"{args.term} needs an empty-room reference: leave the room and press b")
    monitor = QualityMonitor(context, policy, reference)

    uart = None if args.replay else connect_radar(cfg)

    lock = threading.Lock()
    stop = threading.Event()
    # windows: (time, window measurements), full windows only
    state: dict = {"windows": deque(), "frames": 0, "saved": reference,
                   "threshold": policy.thresholds[threshold_key], "message": ""}

    def reader():
        frames = replay_frames(args.replay, cfg, fps) if args.replay else live_frames(uart)
        for raw in frames:
            if stop.is_set():
                break
            if not raw:
                continue
            try:
                data = parseStandardFrame(raw, cfg)
            except Exception:  # a partial/garbled frame (e.g. right after reconnecting): skip it
                continue
            points, declared = points_from_frame(data)
            with lock:
                monitor.push(data.frame_num, data.range_doppler_heatmap, points, declared)
                window = list(monitor.frames)
                state["frames"] = len(window)
                added = bool(window) and window[-1].frame_num == data.frame_num  # False if the frame was skipped
                if added and len(window) == policy.window_len:
                    state["windows"].append((time.monotonic(), window_measurements(window)))
                new_reference = monitor.reference
            if new_reference is not None and new_reference is not state["saved"]:
                state["saved"] = new_reference
                if args.reference:
                    args.reference.parent.mkdir(parents=True, exist_ok=True)
                    new_reference.save(args.reference)
                    print(f"saved reference {args.reference}")
        frames.close()

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()

    for keymap in ("keymap.zoom", "keymap.back", "keymap.home"):
        plt.rcParams[keymap] = [k for k in plt.rcParams[keymap] if k not in ("b", "c", "w")]
    fig = plt.figure(figsize=(13, 8))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.3, 1])
    ax_value = fig.add_subplot(grid[0, :])
    ax_penalty = fig.add_subplot(grid[1, 0], sharex=ax_value)
    ax_hist = fig.add_subplot(grid[1, 1])

    def tuned_policy():
        return replace(policy, thresholds={**policy.thresholds, threshold_key: state["threshold"]})

    def on_key(event):
        with lock:
            if event.key == "b":
                monitor.start_reference()
            elif event.key == "c":
                state["windows"].clear()
            elif event.key in ("up", "down"):
                state["threshold"] *= STEP if event.key == "up" else 1 / STEP
            elif event.key == "w":
                write_threshold(threshold_key, state["threshold"])
                state["message"] = f"wrote {threshold_key}: {state['threshold']:.4g} to config/quality.yaml"
                print(state["message"])

    fig.canvas.mpl_connect("key_press_event", on_key)

    def update(_):
        with lock:
            windows = list(state["windows"])
            threshold, n_frames = state["threshold"], state["frames"]
            collecting, notice, message = monitor.reference_progress, monitor.notice, state["message"]
        p = tuned_policy()
        now = time.monotonic()
        rows = [(t - now, m[measurement], window_penalties(m, p)[0][args.term]) for t, m in windows]
        rows = [r for r in rows if r[1] is not None]

        for ax in (ax_value, ax_penalty, ax_hist):
            ax.clear()
        recent = [r for r in rows if r[0] >= -HISTORY_S]
        if recent:
            t, v, pen = zip(*recent)
            ax_value.scatter(t, v, s=8, color="tab:blue", label="window")
            ax_penalty.scatter(t, [np.nan if x is None else x for x in pen], s=8, color="tab:blue")
        ax_value.axhline(threshold, color="red", ls="--", lw=1, label=f"{threshold_key} = {threshold:.3g}")
        ax_value.set_xlim(-HISTORY_S, 0)
        ax_value.set_ylabel(measurement)
        ax_value.legend(loc="upper left", fontsize=8)
        ax_value.grid(alpha=0.3)
        ax_penalty.set_ylim(-0.05, 1.05)
        ax_penalty.set_xlabel("seconds ago")
        ax_penalty.set_ylabel(f"{args.term} penalty")
        ax_penalty.grid(alpha=0.3)

        # Distribution over every collected window (not only the last HISTORY_S seconds).
        title = "collecting windows ..."
        if rows:
            values = [r[1] for r in rows]
            ax_hist.hist(values, bins=np.linspace(min(values), max(values), 30) if len(set(values)) > 1 else 10,
                         color="tab:blue", alpha=0.7)
            pens = [r[2] for r in rows if r[2] is not None]
            if pens:
                title = (f"{len(rows)} windows: {np.mean([x > 0 for x in pens]):.0%} penalised, "
                         f"mean penalty {np.mean(pens):.2f}")
        ax_hist.axvline(threshold, color="red", ls="--", lw=1)
        ax_hist.set_xlabel(measurement)
        ax_hist.set_ylabel("windows")
        ax_hist.set_title(title, fontsize=9)

        current = f"{rows[-1][1]:.3g}" if rows else "n/a"
        status = (f"reference: collecting {collecting}/{policy.reference_frames}" if collecting is not None
                  else f"window {n_frames}/{policy.window_len}")
        fig.suptitle(f"{args.term}: {measurement} = {current}  (penalty when {side} the red line)\n"
                     f"threshold [up/down, w to save]   {status}   {message or notice}",
                     fontsize=10)

    anim = FuncAnimation(fig, update, interval=200, cache_frame_data=False)  # noqa: F841
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    try:
        plt.show()
    finally:
        stop.set()
        thread.join(timeout=2)


if __name__ == "__main__":
    main()
