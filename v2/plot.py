from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np

p = Path(__file__).parent / "benchmark"
r = json.loads((p / "scores.json").read_text())
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
fig.subplots_adjust(left=0.185, right=0.94, bottom=0.18, top=0.72, wspace=0.13)
ink = "#18314a"
fig.text(
    0.055,
    0.88,
    "DINOv3 V2   /   Four-second trajectory error",
    color=ink,
    fontsize=20,
    weight="bold",
)
fig.text(
    0.055,
    0.79,
    "Mean displacement in metres, lower is better. Each learned model averages three seeds.",
    color="#475c6c",
    fontsize=12,
)
labels = [
    "Constant velocity",
    "Constant acceleration",
    "Motion only",
    "One frame + motion",
    "Four frames + motion",
]
for i, (a, split, title) in enumerate(
    zip(
        ax,
        ["test", "fresh"],
        ["Original test   ·   182 windows", "Fresh test   ·   1,512 windows"],
    )
):
    d = r[split + "_ensemble"]
    vals = [
        d[k]["ADE"] for k in ["velocity5", "accel5", "motion", "single", "temporal"]
    ]
    a.barh(
        np.arange(5),
        vals,
        height=0.58,
        color=["#b6c6d3", "#9eb6c6", "#6385a1", "#305985", "#00826e"],
    )
    a.set_yticks(range(5), labels if not i else [""] * 5, fontsize=11, color=ink)
    a.set_xlim(0, 3.6)
    a.set_xticks([0, 1, 2, 3])
    a.tick_params(length=0, pad=7)
    a.set_axisbelow(True)
    a.grid(axis="x", color="#ebeff2")
    a.invert_yaxis()
    for j, v in enumerate(vals):
        a.text(
            v + 0.06,
            j,
            f"{v:.3f}",
            va="center",
            fontsize=11,
            color=ink,
            weight="bold" if j == 4 else "normal",
        )
    for sp in a.spines.values():
        sp.set_visible(False)
    a.set_title(title, loc="left", pad=12, color=ink, fontsize=13, weight="bold")
fig.text(
    0.055,
    0.05,
    "Four recordings per test set. Windows overlap. Both kinematic baselines use 0.5 seconds of history.",
    fontsize=10,
    color="#475c6c",
)
fig.savefig(p / "comparison.png", dpi=140)
