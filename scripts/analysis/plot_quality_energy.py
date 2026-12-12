"""Plot the quality energy functions over the Config_4 training recordings, by presence and lying label.

    uv run python scripts/analysis/plot_quality_energy.py
    uv run python scripts/analysis/plot_quality_energy.py --min-reference-frames 20 --out results/quality

Writes two PNGs and the window table:
    energy_by_label.png       visibility, ROI points, empty-frame fraction and both scores per window label (stride-8 windows)
    energy_timelines.png      per recording: the three terms over time, with the frame labels
    energy_windows.csv        one row per window (stride 1), for further analysis

Reference: unlike the live viewer (150 frames) and tune_quality_policy.py (held-out empties), each
recording's reference here is fitted on ALL its empty frames when it has at least
--min-reference-frames of them. Empty windows are therefore scored in-sample and look better (lower
visibility) than they would on new data. Recordings with too few empty frames get no visibility.
"""

import argparse
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_quality_policy import REPO, find_recordings, load_recording  # noqa: E402
from vt_radar.config.ti_config import ConfigFile  # noqa: E402
from vt_radar.quality import (  # noqa: E402
    context_from_config,
    fit_empty_reference,
    heatmap_problem,
    load_policy,
    measure_frame,
    points_from_frame,
    score_window,
)

LABELS = ("empty", "not_lying", "lying", "unreviewed", "unknown")
COLORS = {"empty": "#9c9c9c", "not_lying": "#257de0", "lying": "#f47230", "unreviewed": "#d9d9d9",
          "unknown": "#ffffff"}
NAMES = {"empty": "empty room", "not_lying": "present, not lying", "lying": "lying",
         "unreviewed": "present, lying not reviewed", "unknown": "presence unknown"}
INK, INK2 = "#191919", "#666666"


def frame_label(present, lying):
    if present is None:
        return "unknown"
    if present is False:
        return "empty"
    return "unreviewed" if lying is None else ("lying" if lying == "lying" else "not_lying")


def measure(rec_dir, policy, min_ref):
    cfg = ConfigFile()
    cfg.parseCfg(str(rec_dir / "Config_4.cfg"))
    context = context_from_config(cfg, policy)
    meta, rows = load_recording(rec_dir, cfg)
    t0 = meta.timestamp.min()

    frames, segment, last_num = [], 0, None
    for i, data in rows:
        if data is None or heatmap_problem(data.range_doppler_heatmap, context):
            segment, last_num = segment + 1, None
            continue
        if last_num is not None and data.frame_num != last_num + 1:
            segment += 1
        last_num = data.frame_num
        frames.append({"data": data, "segment": segment, "t": (meta.timestamp[i] - t0).total_seconds(),
                       "label": frame_label(meta.present[i], meta.lying[i])})

    empty = [f["data"].range_doppler_heatmap for f in frames if f["label"] == "empty"]
    reference = fit_empty_reference(empty, context, policy) if len(empty) >= min_ref else None
    for f in frames:
        data = f.pop("data")
        points, declared = points_from_frame(data)
        f["metrics"] = measure_frame(data.range_doppler_heatmap, points, context, reference, policy,
                                     data.frame_num, declared)

    windows = []
    n = policy.window_len
    for start in range(len(frames) - n + 1):
        win = frames[start : start + n]
        if win[0]["segment"] != win[-1]["segment"]:
            continue
        labels = {f["label"] for f in win}
        q = score_window([f["metrics"] for f in win], policy)
        m, p = q.measurements, q.penalties
        windows.append({
            "recording": rec_dir.name, "start": start, "t_end": win[-1]["t"],
            "label": labels.pop() if len(labels) == 1 else "mixed",
            "visibility": m["visibility_median"], "roi_points": m["roi_points"],
            "empty_frame_fraction": m["empty_frame_fraction"],
            "e_visibility": p["visibility"], "e_points": p["point_count"], "e_empty": p["empty_frames"],
            "heatmap_score": q.heatmap_score, "pointcloud_score": q.pointcloud_score,
        })
    frame_table = pd.DataFrame({"recording": rec_dir.name, "t": [f["t"] for f in frames],
                                "label": [f["label"] for f in frames]})
    return pd.DataFrame(windows), frame_table, len(empty), reference is not None, context.config_hash


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_by_label(win, policy, path):
    """Strip + box per label for the two measurements and the two scores (stride-8, unmixed windows)."""
    w = win[(win.start % 8 == 0) & (win.label != "mixed")]
    order = [lab for lab in LABELS if lab in set(w.label) and lab not in ("unknown", "unreviewed")]
    t = policy.thresholds
    panels = [("visibility", "Visibility (median top-16 Z)", t["visibility_min"], False),
              ("roi_points", "ROI points, summed over 16 frames", t["roi_points_min"], True),
              ("empty_frame_fraction", "Frames with no ROI points (fraction)", t["empty_frames_max"], False),
              ("heatmap_score", "Heatmap score", None, False),
              ("pointcloud_score", "Point-cloud score (point_count + empty_frames)", None, False)]
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.8))
    rng = np.random.default_rng(0)
    for ax, (col, title, thr, log) in zip(axes, panels):
        style(ax)
        data = [w.loc[w.label == lab, col].dropna().to_numpy(float) for lab in order]
        for k, (lab, vals) in enumerate(zip(order, data)):
            if not len(vals):
                continue
            x = k + rng.uniform(-0.28, 0.28, len(vals))
            ax.scatter(x, vals, s=9, color=COLORS[lab], alpha=0.55, linewidths=0,
                       edgecolors="none", zorder=2)
            ax.boxplot(vals, positions=[k], widths=0.6, showfliers=False, zorder=3,
                       medianprops={"color": INK, "linewidth": 2},
                       boxprops={"color": INK2}, whiskerprops={"color": INK2}, capprops={"color": INK2})
        if thr is not None:
            ax.axhline(thr, color="#dc3c3d", linestyle="--", linewidth=1.2, zorder=4)
            ax.annotate(f"threshold {thr:g}", (len(order) - 0.5, thr), xytext=(0, 3),
                        textcoords="offset points", ha="right", va="bottom", fontsize=8, color="#dc3c3d")
        if log:
            ax.set_yscale("symlog", linthresh=10)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([f"{NAMES[lab].replace(', ', ',\n')}\nn={len(d)}" for lab, d in zip(order, data)], fontsize=7.5)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    fig.suptitle("Quality energy terms by window label (Config_4, 16-frame windows, stride 8; "
                 "empty windows scored in-sample)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def label_spans(times, labels):
    """(start, end, label) runs of equal labels."""
    out, start = [], 0
    for k in range(1, len(labels) + 1):
        if k == len(labels) or labels[k] != labels[start]:
            end = times[k] if k < len(times) else times[-1]
            out.append((times[start], end, labels[start]))
            start = k
    return out


def plot_timelines(win, frames, inventory, policy, path):
    reviewed = set(frames.recording[frames.label.isin(["lying", "not_lying"])])
    recs = [r for r in inventory.recording if r in reviewed]  # fully unreviewed recordings say nothing
    t = policy.thresholds
    titles = ("Visibility (median top-16 Z)", "ROI points, summed over 16 frames",
              "Frames with no ROI points (fraction)")
    fig, axes = plt.subplots(len(recs), 3, figsize=(21, 2.0 * len(recs) + 1.2), squeeze=False)
    for row, rec in enumerate(recs):
        f = frames[frames.recording == rec]
        w = win[win.recording == rec]
        spans = label_spans(f.t.to_numpy(), f.label.tolist())
        info = inventory.set_index("recording").loc[rec]
        for col, (key, thr, log) in enumerate((("visibility", t["visibility_min"], False),
                                               ("roi_points", t["roi_points_min"], True),
                                               ("empty_frame_fraction", t["empty_frames_max"], False))):
            ax = axes[row, col]
            style(ax)
            ax.grid(False)
            for a, b, lab in spans:
                ax.axvspan(a, b, color=COLORS[lab], alpha=0.35 if lab != "unreviewed" else 0.6,
                           linewidth=0, zorder=0)
            vals = w[key].astype(float)
            if vals.notna().any():
                ax.plot(w.t_end, vals, color=INK, linewidth=1.0, zorder=2)
                ax.axhline(thr, color="#dc3c3d", linestyle="--", linewidth=1.0, zorder=3)
            else:
                ax.text(0.5, 0.5, f"no reference ({info.empty_frames} empty frames)", transform=ax.transAxes,
                        ha="center", va="center", fontsize=9, color=INK2)
            if log:
                ax.set_yscale("symlog", linthresh=10)
            ax.set_xlim(f.t.min(), f.t.max())
            if row == 0:
                ax.set_title(titles[col], fontsize=10, color=INK, loc="left")
            if col == 0:
                ax.set_ylabel(rec.replace("__", "\n"), fontsize=7.5, color=INK2, rotation=0, ha="right",
                              va="center")
            if row == len(recs) - 1:
                ax.set_xlabel("time since recording start (s)", fontsize=8, color=INK2)
    handles = [Patch(color=COLORS[lab], alpha=0.5, label=NAMES[lab]) for lab in LABELS if lab not in ("unknown", "unreviewed")]
    handles.append(plt.Line2D([], [], color="#dc3c3d", linestyle="--", label="threshold"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (2.0 * len(recs) + 1.2)))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-reference-frames", type=int, default=20,
                        help="fewest empty frames to fit a per-recording reference (default 20)")
    parser.add_argument("--out", type=Path, default=REPO / "results/quality")
    parser.add_argument("--include-excluded", action="store_true")
    args = parser.parse_args()
    logging.getLogger("data.annotations").setLevel(logging.ERROR)
    policy = load_policy()
    args.out.mkdir(parents=True, exist_ok=True)

    wins, frames, inv = [], [], []
    for rec_dir in find_recordings(None, args.include_excluded):
        w, f, n_empty, has_ref, cfg_hash = measure(rec_dir, policy, args.min_reference_frames)
        wins.append(w)
        frames.append(f)
        inv.append({"recording": rec_dir.name, "config": cfg_hash, "empty_frames": n_empty,
                    "reference": has_ref, "windows": len(w)})
        print(f"{rec_dir.name:32} {cfg_hash} empty={n_empty:4d} reference={'yes' if has_ref else 'no ':3} "
              f"windows={len(w)}")
    win, frames, inventory = pd.concat(wins), pd.concat(frames), pd.DataFrame(inv)

    win.to_csv(args.out / "energy_windows.csv", index=False)
    plot_by_label(win, policy, args.out / "energy_by_label.png")
    plot_timelines(win, frames, inventory, policy, args.out / "energy_timelines.png")

    summary = win[(win.start % 8 == 0)].groupby("label")[["visibility", "roi_points", "empty_frame_fraction", "heatmap_score",
                                                          "pointcloud_score"]].median()
    summary.insert(0, "windows", win[win.start % 8 == 0].groupby("label").size())
    print("\nmedian per window label (stride 8):")
    print(summary.round(2).to_string())
    print(f"\nwrote {args.out}/energy_by_label.png, energy_timelines.png, energy_windows.csv")


if __name__ == "__main__":
    main()
