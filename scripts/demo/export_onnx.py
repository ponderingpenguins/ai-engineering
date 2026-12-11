"""Export the fold checkpoints of the RNN and PointNet to ONNX for the website demo.

    PYTHONPATH=src uv run python scripts/demo/export_onnx.py

One window goes in per call (the browser loops over windows).
Each model is checked against the PyTorch output with onnxruntime before it is kept.
"""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from models.pointnet import PointNet
from models.rnn import RNN

REPO = Path(__file__).resolve().parents[2]
FOLDS = {"a": "fold-01", "c": "fold-03", "b": "fold-04"}   # public name -> fold; the person held out in the fold is not named on the site
OUT = REPO / "site/demo/models"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    info = {}
    for person, fold in FOLDS.items():
        for name, cls, shape in (("rnn", RNN, (1, 16, 1, 256, 16)), ("pointnet", PointNet, (1, 128, 7))):
            path = REPO / f"results/habrok/focused-{name}/{fold}/refinement/checkpoint.pt"
            model, windowing = cls.load(str(path))
            net = model.net.eval().cpu()
            if name == "rnn":
                x = torch.rand(shape) * 6
            else:
                x = torch.randn(shape); x[..., 5] = torch.rand(shape[:2]); x[..., 6] = (torch.rand(shape[:2]) > 0.4).float()
            target = OUT / f"{name}-{person}.onnx"
            torch.onnx.export(net, (x,), str(target), input_names=["x"], output_names=["logits"],
                              opset_version=17, dynamo=False)
            ref = net(x).detach().numpy()
            got = ort.InferenceSession(str(target)).run(None, {"x": x.numpy()})[0]
            err = float(np.abs(ref - got).max())
            assert err < 1e-3, (name, person, err)
            info[f"{name}-{person}"] = {"classes": model.classes_.tolist(), "window_len": int(windowing["window_len"]),
                                       "max_points": int(windowing.get("max_points", 128)), "kb": target.stat().st_size // 1024, "max_abs_error": err}
            print(name, person, info[f"{name}-{person}"])
    (OUT / "models.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
