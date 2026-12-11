"""Write one recording of the baked dataset as a small .h5 file that the website demo can read.

    PYTHONPATH=src uv run python scripts/demo/make_demo_h5.py 2311__20231120_150635 out.h5

Layout (the same arrays the models take, before windowing):
    heatmap  (N, 256, 16)  uint16   raw range-Doppler heatmap of each frame (Config_4)
    points   (M, 6)        float32  one row per radar point: frame, x, y, z, doppler, snr
Frames are in time order at about 5 per second. The page needs at least 16 frames.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
from datasets import load_from_disk

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("recording")
    ap.add_argument("out")
    args = ap.parse_args()
    ds = load_from_disk(str(REPO / "data/processed/floor_posture"))
    ds = ds.select([i for i, r in enumerate(ds["recording"]) if r == args.recording])
    heat = [np.asarray(h, dtype=np.uint16) for h in ds["heatmap"]]
    for i, h in enumerate(heat):                     # a frame without a heatmap repeats its neighbour
        if h.size != 256 * 16:
            heat[i] = next(g for g in (heat[i - 1] if i else None, *heat[i + 1:]) if g is not None and g.size == 256 * 16)
    heat = np.stack([h.reshape(256, 16) for h in heat])
    rows = []
    for i, pc in enumerate(ds["pointcloud"]):
        a = np.asarray(pc, dtype=np.float32).reshape(-1, 7)[:, :5]
        rows.append(np.column_stack([np.full(len(a), i, np.float32), a]))
    points = np.concatenate(rows) if rows else np.zeros((0, 6), np.float32)
    with h5py.File(args.out, "w") as f:
        f.create_dataset("heatmap", data=heat, compression="gzip")
        f.create_dataset("points", data=points.astype(np.float32), compression="gzip")
    print(args.out, heat.shape, points.shape)


if __name__ == "__main__":
    main()
