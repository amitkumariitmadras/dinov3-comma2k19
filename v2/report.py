"""Summarize measured results and generate the model card."""

import json, os
from pathlib import Path

root = Path(os.environ["V"]) / "final"
d = json.loads((root / "scores.json").read_text())
m = json.loads((root / "manifest.json").read_text())
labels = {
    "velocity5": "Constant velocity, 0.5 s",
    "velocity1": "Constant velocity, 0.1 s",
    "accel5": "Constant acceleration, 0.5 s",
    "accel10": "Constant acceleration, 1 s",
    "motion": "Motion only",
    "single": "One frame + motion",
    "temporal": "Four frames + motion",
}
table = "| Model | Original ADE | Original FDE | Fresh ADE | Fresh FDE |\n|---|---:|---:|---:|---:|\n"
for key, name in labels.items():
    table += (
        "| "
        + name
        + " | "
        + " | ".join(
            f"{d[s + '_ensemble'][key][metric]:.4f}"
            for s in ("test", "fresh")
            for metric in ("ADE", "FDE")
        )
        + " |\n"
    )
print(table)
card = f"""---
license: other
license_name: dinov3-license
license_link: https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md
base_model: facebook/dinov3-vitb16-pretrain-lvd1689m
datasets:
- amitkumariitm/DINOv3-Comma2k19-Temporal-V2-data
---
# DINOv3 temporal trajectory prediction on comma2k19

This private research release uses Meta DINOv3 ViT-B/16 and four frames at camera indices -10, -2, -1 and 0. Each visual head learns final normalization initialized from DINOv3 and a trajectory network while the transformer blocks stay fixed. The nine Safetensors files contain three seeds each for the motion-only, single-frame and temporal predictors. The DINOv3 backbone is separate. The model predicts eight forward/left waypoints in metres from 0.5 to 4 seconds. It requires 20 historical XY points at 10 Hz through the current pose in the current camera coordinate system.

## Measured open-loop errors

Training used {m["train"]["windows"]:,} windows from {len(m["train"]["recordings"])} recordings. Validation used {m["validation"]["windows"]} windows. The original test contains {m["test"]["windows"]} previously benchmarked windows. The fresh test uses {m["fresh"]["windows"]:,} windows from {len(m["fresh"]["recordings"])} additional recordings withheld before training. ADE and FDE are in metres. Lower is better.

{table}

Each learned prediction averages three seeds (42, 43 and 44), each selected for minimum validation ADE. scores.json includes per-seed ADE and per-recording [ADE, FDE]. Compare the temporal and single-frame rows to assess the contribution of extra frames. V1 had 3.1174 m ADE and 7.3423 m FDE on the original test. V2 changes data size, motion inputs, model, resolution and ensemble size together.

## Reproduce

Download the [features](https://huggingface.co/datasets/amitkumariitm/DINOv3-Comma2k19-Temporal-V2-data) and model repositories locally. From this directory install torch 2.6.0, torchvision 0.21.0 and requirements.txt, then run `python evaluate.py . /path/to/features`. This uses CPU and needs no separate backbone. To use raw frames, obtain Meta's ViT-B/16 LVD-1689M checkpoint and run `python import_meta.py /path/to/checkpoint.pth base`. Use infer.predict with images shaped [batch,4,160,320,3] in RGB uint8 and history [batch,20,2]. The training feature cache uses BF16 autocast on the L40S. Raw CPU inference can differ slightly.

Overlapping windows are correlated. Repeated roads, pose estimation errors, selection of moving clips and highway-only coverage limit interpretation. No closed-loop validation. Do not use for vehicle control. See [code and protocol](https://github.com/amitkumariitmadras/dinov3-comma2k19/tree/v2).
"""
Path("MODEL.md").write_text(card)
