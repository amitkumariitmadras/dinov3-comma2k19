"""Build a comparison table from saved metrics, without selecting checkpoints."""

from pathlib import Path
import json

b = Path("benchmark")


def read(name):
    return json.loads((b / name).read_text())


v2 = json.loads(Path("v2-scores.json").read_text())
d = read("scores.json")
m = read("manifest.json")
comp = read("v2-challenge.json")
assert comp["windows"] == m["challenge"]["windows"]
lines = [
    "| Evaluation | Windows | Recordings | V2 ADE | V3 ADE | V2 FDE | V3 FDE | ADE reduction |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]
details = {}
for s, title in [
    ("validation", "Validation"),
    ("test", "V1 test"),
    ("fresh", "V2 holdout"),
    ("challenge", "V3 holdout"),
]:
    old = comp if s == "challenge" else v2[s + "_ensemble"]["temporal"]
    new = d[s]["full"]
    assert set(new["by_recording"]) == set(old["by_recording"])
    wins = sum(new["by_recording"][k][0] < v[0] for k, v in old["by_recording"].items())
    reduction = 100 * (1 - new["ADE"] / old["ADE"])
    details[s] = dict(v2=old, v3=new, wins=wins, ade_reduction=reduction)
    lines.append(
        f"| {title} | {m[s]['windows']:,} | {len(m[s]['recordings'])} | {old['ADE']:.4f} | {new['ADE']:.4f} | {old['FDE']:.4f} | {new['FDE']:.4f} | {reduction:+.2f}% |"
    )
    print(
        s,
        wins,
        "recording wins",
        [(k, round(d[s][k]["ADE"], 4)) for k in ("motion", "last", "short", "full")],
    )
print(*lines, sep="\n")
(b / "comparison.json").write_text(json.dumps(details, indent=2))
card = f"""---
license: other
license_name: dinov3-license
license_link: https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md
base_model: facebook/dinov3-vitb16-pretrain-lvd1689m
datasets:
- amitkumariitm/DINOv3-Comma2k19-Temporal-V3-data
---
# DINOv3 V3 · eight-frame trajectory prediction

This private research model uses Meta DINOv3 ViT-B/16. The full backbone and forecasting head were optimized end to end on a single L40S. planner.safetensors contains the full custom network. motion.safetensors is a separate motion-only comparison. The V3 run uses one seed (42) and one checkpoint. V2 uses its existing three-seed ensemble.

Training included {m["train"]["windows"]:,} windows from {len(m["train"]["recordings"])} recordings. Two initial epochs on chunks 1–3 were followed by three epochs on the expanded set. The checkpoint selected by lowest validation ADE was epoch {d["epoch"]} of the final stage. See [code](https://github.com/amitkumariitmadras/dinov3-comma2k19/tree/main/v3) for preprocessing, checks and ablations.

## Open-loop metrics in metres

{chr(10).join(lines)}

Lower ADE and FDE are better. Positive reductions favor V3. Only the V3 holdout is new to this project. Both versions used the same anchor timestamps and targets there. V2 used its original sampling and input resolution. Differences include changes to data, history features, camera sampling, resolution, architecture and ensemble size.

## Inference

Install torch 2.6.0, torchvision 0.21.0 and requirements.txt. From the downloaded model directory run `python inference.py . /path/to/decoded-clip.npz`. Use archive.py unpack on the downloaded [dataset](https://huggingface.co/datasets/amitkumariitm/DINOv3-Comma2k19-Temporal-V3-data) to reconstruct clips. The built-in check expects the clip named in example.json. For other inputs call inference.load and inference.predict. Supply RGB uint8 [batch,8,64,192,3] at video indices -35 to 0 every five frames, and float32 pose history [batch,20,2] from -1.9 to 0 seconds at 10 Hz. Coordinates point forward and left in metres in the current camera frame. Outputs are eight positions from 0.5 to 4 seconds. The example check uses CPU FP32. GPU scores use BF16 autocast.

Highway driving, camera-pose labels, motion filtering, overlapping windows and a small number of separate recordings limit generalization. The reference poses may use offline estimation. This experiment does not establish on-road safety. No closed-loop evaluation. Do not use for vehicle control.
"""
Path("MODEL.md").write_text(card)
