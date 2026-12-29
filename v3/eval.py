"""Replay held-out predictions from the two downloaded V3 repositories on GPU."""

import json, sys
from pathlib import Path
import torch
from data import Windows
from inference import load
from network import Motion
from safetensors.torch import load_file
import os

folder = Path(sys.argv[1])
root = Path(sys.argv[2])
os.environ.update(R=str(root), O=str(root))
from train import forecast, metrics

ref = json.loads((folder / "scores.json").read_text())
manifest = json.loads((folder / "manifest.json").read_text())
torch.set_float32_matmul_precision("high")
net = load(folder, "cuda")
motion = Motion().cuda()
motion.load_state_dict(load_file(folder / "motion.safetensors"))
for s in ["validation", "test", "fresh", "challenge"]:
    ds = Windows(root, manifest[s]["clips"])
    for mode in ("full", "short", "last", "motion"):
        actual = metrics(forecast(motion if mode == "motion" else net, ds, mode), ds)
        print(
            s,
            mode,
            actual["ADE"],
            actual["FDE"],
            "reference",
            ref[s][mode]["ADE"],
            ref[s][mode]["FDE"],
        )
        for metric in ("ADE", "FDE"):
            if abs(actual[metric] - ref[s][mode][metric]) > 1e-4:
                raise ValueError(
                    (s, mode, metric, "Replay differs by more than 0.1 mm")
                )
