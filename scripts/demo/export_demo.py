"""Export held-out test recordings as static files for the website demo.

    PYTHONPATH=src uv run python scripts/demo/export_demo.py

For each recording of a held-out participant it runs the saved fold checkpoints of the RNN and the
PointNet, checks the predictions against the evaluation saved at Habrok, and writes the radar data,
the predictions and a coarse dot version of the camera video into site/demo/data/<name>.

The camera frames are reduced to a 48 x 36 grid of colour dots. That is too coarse to show a face,
and it needs no face detection, which fails on a camera that looks straight down.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from datasets import load_from_disk

from config.loader import load_data_config
from data.preprocess import preprocess_dataset
from data.windowing import build_windows, filter_valid_frames
from models.pointnet import PointNet
from models.rnn import RNN

REPO = Path(__file__).resolve().parents[2]
RECORDINGS = {  # public name -> (recording, person held out, fold); the page never shows the person or recording
    "a": ("2311__20231120_150635", "Ian", "fold-01"),
    "b": ("2311__20231115_135843", "Bob", "fold-04"),
    "c": ("2311__20231120_151558", "Frank", "fold-03"),
}
GRID = (48, 36)          # dots across and down
R0, R1 = 8, 168          # range bins kept for the picture: 0.19 m to 3.98 m


def lying_probability(model, x: np.ndarray, batch: int = 16) -> np.ndarray:
    model.net.eval()
    lying = int(np.flatnonzero(np.asarray(model.classes_) == "lying")[0])
    out = []
    with torch.no_grad():
        for s in range(0, len(x), batch):
            xb = torch.as_tensor(x[s:s + batch], dtype=torch.float32).to(model.device)
            out.append(torch.softmax(model.net(xb), dim=1)[:, lying].cpu().numpy())
    return np.concatenate(out)


def export_one(name: str, ds_all, cfg) -> dict:
    recording, person, fold = RECORDINGS[name]
    out = REPO / "site/demo/data" / name
    out.mkdir(parents=True, exist_ok=True)
    ds = ds_all.select([i for i, r in enumerate(ds_all["recording"]) if r == recording])
    ds = preprocess_dataset(ds, cfg.selection, cfg.denoising)
    valid, meta, _ = filter_valid_frames(ds, cfg.windowing.target)
    assert set(meta.person) == {person}
    n = len(ds)                                     # window positions count frames of ds, so use all of them
    assert (ds.select_columns(["frame_idx"]).to_pandas().frame_idx.diff().dropna() > 0).all()
    ok = np.zeros(n, bool); ok[meta.capture_idx.to_numpy()] = True   # frames with a usable heatmap

    results, accuracy = {}, {}
    for model_name, cls, kind in (("rnn", RNN, "heatmap"), ("pointnet", PointNet, "pointcloud")):
        model, _ = cls.load(str(REPO / f"results/habrok/focused-{model_name}/{fold}/refinement/checkpoint.pt"))
        ids: list = []
        x, y, _, _ = build_windows(ds, cfg.windowing, kind, window_ids=ids)
        p = lying_probability(model, x)
        pred = np.where(p >= 0.5, "lying", "not_lying")
        assert (pred == model.predict(x)).all()
        ev = json.loads((REPO / f"results/habrok/focused-{model_name}/{fold}/evaluation.json").read_text())
        saved = {tuple(w): pr for w, pr in zip(ev["window_ids"], ev["selected"]["predictions"])}
        agree = [saved[tuple(i)] == pr for i, pr in zip(ids, pred) if tuple(i) in saved]
        print(f"{name} {model_name}: {len(ids)} windows, {sum(agree)}/{len(agree)} equal the saved evaluation")
        assert all(agree)
        results[model_name] = {tuple(i): (float(pi), str(yi)) for i, pi, yi in zip(ids, p, y)}
        accuracy[model_name] = round(float((pred == y).mean()), 3)

    wins = []
    for (rec, s), (prnn, truth) in results["rnn"].items():
        pp, _ = results["pointnet"][(rec, s)]
        wins.append({"start": int(s), "end": int(s) + 15, "truth": truth, "rnn": round(prnn, 4), "pointnet": round(pp, 4)})
    wins.sort(key=lambda w: w["start"])

    # camera: a coarse grid of colour dots
    video = np.empty((n, GRID[1], GRID[0], 3), np.uint8)
    for i in range(n):
        f = np.array(ds[i]["image"].convert("RGB"))
        video[i] = cv2.resize(f, GRID, interpolation=cv2.INTER_AREA)
    (out / "video.bin").write_bytes(video.tobytes())

    # heatmap: TI sends log2 magnitude in Q9, so x / 512 * 6 is about dB; Doppler shifted so zero speed is in the middle
    raw = [np.asarray(h, dtype=np.float32).reshape(256, 16) if o else None for h, o in zip(ds["heatmap"], ok)]
    for i in range(n):                              # a frame without a heatmap repeats its neighbour
        if raw[i] is None:
            raw[i] = next(r for r in (raw[i - 1] if i else None, *raw[i + 1:]) if r is not None)
    hm = np.fft.fftshift(np.stack(raw) / 512 * 6, axes=2)[:, R0:R1]
    lo, hi = float(np.percentile(hm, 5)), float(np.percentile(hm, 99.5))
    (out / "heatmap.bin").write_bytes(np.clip((hm - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8).tobytes())
    pcs = [np.round(np.asarray(pc, dtype=np.float32).reshape(-1, 7)[:, :5], 3).tolist() for pc in ds["pointcloud"]]
    labels = [str(v) for v in ds["lying_annotation"]]
    lying_share = round(sum(l.startswith("lying") for l in labels) / n, 3)
    meta_out = {
        "name": name, "frames": n, "fps": 5.0, "grid": list(GRID),
        "heatmap": {"r0": R0, "r1": R1, "doppler_bins": 16, "db_lo": lo, "db_hi": hi, "range_res_m": 0.02368},
        "labels": ["lying" if l.startswith("lying") else "not_lying" for l in labels],
        "points": pcs, "windows": wins, "window_len": 16, "stride": 8, "fold": fold,
    }
    (out / "demo.json").write_text(json.dumps(meta_out, separators=(",", ":")))
    print(f"{name}: wrote {n} frames, {len(wins)} windows, accuracy {accuracy}")
    return {"name": name, "minutes": round(n / 5 / 60, 1), "lying_share": lying_share, "accuracy": accuracy, "windows": len(wins)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", default=list(RECORDINGS))
    args = ap.parse_args()
    cfg = load_data_config(REPO)
    ds = load_from_disk(str(REPO / "data/processed/floor_posture"))
    summary = [export_one(n, ds, cfg) for n in args.names]
    (REPO / "site/demo/data/recordings.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
