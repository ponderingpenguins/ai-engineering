"""Propose quality thresholds for config/quality.yaml from annotated Config_4 recordings.

    uv run python scripts/analysis/tune_quality_policy.py
    uv run python scripts/analysis/tune_quality_policy.py --recordings 2311__20231124_152926 2311__20231124_153817

Recordings in selection.exclude_recordings (config/data.yaml) are skipped unless --include-excluded.
Per recording, the empty-room reference is fitted on the first reference_frames empty frames (capture
order, from presence_events.csv), as the live viewer does. The remaining empty frames are held out.
Windows are window_len consecutive frames (stride 8) with one occupancy state and no frame gap.

Proposals:
    visibility_min     95th percentile over held-out empty windows
    roi_points_min     10th percentile over occupied windows
    empty_frames_max   90th percentile over occupied windows

The script prints a report and a YAML block. It does not write config/quality.yaml.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from data.annotations import attach_presence, capture_positions, lying_labels, read_annotations
from datasets import Dataset
from vt_radar.config.ti_config import ConfigFile
from vt_radar.data.dataset import read_directory
from vt_radar.parsing_utils.parseFrame import parseStandardFrame
from vt_radar.quality import (
    context_from_config,
    fit_empty_reference,
    heatmap_problem,
    load_policy,
    measure_frame,
    points_from_frame,
    window_measurements,
)

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data/raw/floor_posture_dataset/data"
STRIDE = 8


def find_recordings(names, include_excluded):
    dirs = sorted(RAW.glob("*/*/Config_4.cfg"))
    found = {p.parent.name: p.parent for p in dirs}
    if names:
        missing = sorted(set(names) - set(found))
        if missing:
            raise SystemExit(f"no Config_4 recording named {missing}")
        return [found[n] for n in names]
    events = pd.read_csv(REPO / "data/annotations/presence_events.csv")
    selected = set(events.recording) & set(found)
    if not include_excluded:
        selected -= set(OmegaConf.load(REPO / "config/data.yaml").selection.exclude_recordings)
    return [found[n] for n in sorted(selected)]


def load_recording(rec_dir, cfg):
    """Parsed frames in capture order, with presence, lying label and a segment id that changes at gaps."""
    frames = list(read_directory(str(rec_dir), config=cfg))
    meta = pd.DataFrame({"recording": rec_dir.name, "frame_idx": np.arange(len(frames)),
                         "timestamp": pd.to_datetime([f.timestamp for f in frames])})
    meta["position"] = capture_positions(meta)
    present = attach_presence(Dataset.from_dict({"recording": meta.recording.tolist(),
                                                 "frame_idx": meta.frame_idx.tolist()}))["person_present"]
    meta["present"] = pd.Series(present, dtype=object)  # True, False or None
    meta["lying"] = lying_labels(meta, read_annotations())
    rows = []
    for i in meta.sort_values("position").index:
        try:
            data = parseStandardFrame(frames[i].frame, cfg)
        except Exception:
            data = None
        rows.append((i, data))
    return meta, rows


def recording_windows(rec_dir, policy):
    cfg = ConfigFile()
    cfg.parseCfg(str(rec_dir / "Config_4.cfg"))
    context = context_from_config(cfg, policy)
    meta, rows = load_recording(rec_dir, cfg)

    frames, segment, last_num = [], 0, None
    for i, data in rows:
        if data is None or heatmap_problem(data.range_doppler_heatmap, context):
            segment, last_num = segment + 1, None
            continue
        if last_num is not None and data.frame_num != last_num + 1:
            segment += 1
        last_num = data.frame_num
        frames.append({"i": i, "data": data, "segment": segment,
                       "present": meta.present[i], "lying": meta.lying[i]})

    empty = [f for f in frames if f["present"] is False]
    reference, fit_ids = None, set()
    if len(empty) >= policy.reference_frames + policy.window_len:
        fit = empty[: policy.reference_frames]
        reference = fit_empty_reference([f["data"].range_doppler_heatmap for f in fit], context, policy)
        fit_ids = {f["i"] for f in fit}

    for f in frames:
        points, declared = points_from_frame(f["data"])
        f["metrics"] = measure_frame(f["data"].range_doppler_heatmap, points, context, reference, policy,
                                     f["data"].frame_num, declared)

    out = []
    for start in range(0, len(frames) - policy.window_len + 1, STRIDE):
        win = frames[start : start + policy.window_len]
        if len({f["segment"] for f in win}) > 1 or len({f["present"] for f in win}) > 1:
            continue
        if win[0]["present"] is None or any(f["i"] in fit_ids for f in win):
            continue
        if win[0]["present"]:
            labels = {f["lying"] for f in win}
            kind = "unreviewed" if None in labels else ("lying" if "lying" in labels else "not_lying")
        else:
            kind = "empty"
        m = window_measurements([f["metrics"] for f in win])
        out.append({"recording": rec_dir.name, "config": context.config_hash, "kind": kind, **m})
    return out, len(empty), reference is not None


def pct(series, q):
    s = series.dropna()
    return float(np.percentile(s, q)) if len(s) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recordings", nargs="*", help="recording names (default: all Config_4 with presence events)")
    parser.add_argument("--include-excluded", action="store_true",
                        help="also use selection.exclude_recordings from config/data.yaml")
    args = parser.parse_args()
    logging.getLogger("data.annotations").setLevel(logging.ERROR)  # warns about every other recording
    policy = load_policy()

    rows = []
    print(f"{'recording':32} {'config':16} {'empty frames':>12} {'reference':>9} {'windows':>7}")
    for rec_dir in find_recordings(args.recordings, args.include_excluded):
        windows, n_empty, has_ref = recording_windows(rec_dir, policy)
        rows += windows
        config = windows[0]["config"] if windows else "-"
        print(f"{rec_dir.name:32} {config:16} {n_empty:12d} {'yes' if has_ref else 'no':>9} {len(windows):7d}")
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no windows")
    if df.config.nunique() > 1:
        print(f"\nnote: {df.config.nunique()} different cfg contents are pooled")

    print("\nmedian per window kind (n = windows):")
    summary = df.groupby("kind")[["visibility_median", "roi_points", "empty_frame_fraction"]].median()
    summary.insert(0, "n", df.groupby("kind").size())
    print(summary.round(3).to_string())

    empty = df[(df.kind == "empty") & df.visibility_median.notna()]
    occupied = df[df.kind.isin(["lying", "not_lying", "unreviewed"])]
    t = policy.thresholds
    proposals = {"visibility_min": pct(empty.visibility_median, 95), "roi_points_min": pct(occupied.roi_points, 10),
                 "empty_frames_max": pct(occupied.empty_frame_fraction, 90)}

    print(f"\nheld-out empty windows: {len(empty)} from {empty.recording.nunique()} recordings")
    if len(empty) < 20:
        print("warning: fewer than 20 held-out empty windows; the visibility proposal is unreliable")
    for name, col in (("visibility_min", "visibility_median"), ("roi_points_min", "roi_points"),
                      ("empty_frames_max", "empty_frame_fraction")):
        v = proposals[name]
        ok = (lambda x, thr: x <= thr) if name.endswith("_max") else (lambda x, thr: x >= thr)
        side = "at or below" if name.endswith("_max") else "at or above"
        print(f"\n{name}: current {t[name]:g}, proposed {'n/a' if v is None else f'{v:.3g}'}")
        for kind, group in df.groupby("kind"):
            vals = group[col].dropna()
            if len(vals):
                at_proposed = "" if v is None else f", proposed {np.mean(ok(vals, v)):6.1%}"
                print(f"  {kind:11} {side}: current {np.mean(ok(vals, t[name])):6.1%}{at_proposed}  (n={len(vals)})")

    print("\nproposed values for config/quality.yaml (review before you copy):")
    print("thresholds:")
    for name in t:
        v = proposals[name]
        print(f"  {name}: {t[name] if v is None or v <= 0 else round(v, 3)}")

if __name__ == "__main__":
    main()
