from pathlib import Path
import matplotlib.pyplot as plt
import json

root = Path(__file__).parent / "benchmark"
r = json.loads((root / "comparison.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.subplots_adjust(left=0.16, right=0.94, bottom=0.18, top=0.71, wspace=0.18)
ink = "#132f46"
fig.text(
    0.04,
    0.88,
    "DINOv3    /    Four-second trajectory forecasts",
    fontsize=21,
    fontweight="bold",
    color=ink,
)
fig.text(
    0.04,
    0.79,
    "Matched prediction times and targets. Lower errors are better.",
    fontsize=12,
    color="#425f70",
)
for i, ax in enumerate(axes):
    metric = ["ADE", "FDE"][i]
    biggest = max(
        r[s][v][metric] for s in ["test", "fresh", "challenge"] for v in ["v2", "v3"]
    )
    for j, s in enumerate(["test", "fresh", "challenge"]):
        for k, v in enumerate(["v2", "v3"]):
            y = j + (k - 0.5) * 0.31
            val = r[s][v][metric]
            ax.barh(
                y,
                val,
                0.265,
                color=["#718da6", "#00806d"][k],
                label=v.upper() if j == 0 else None,
            )
            ax.text(
                val + biggest * 0.019,
                y,
                f"{val:.3f}",
                va="center",
                fontsize=10,
                color=ink,
            )
    ax.set_xlim(0, biggest * 1.23)
    ax.invert_yaxis()
    ax.set_yticks(
        [0, 1, 2], ["Original test", "V2 holdout", "V3 holdout"] if not i else [""] * 3
    )
    ax.set_title(
        ["Average error (m)", "Final error (m)"][i],
        loc="left",
        fontweight="bold",
        pad=8,
        color=ink,
    )
    ax.tick_params(length=0, pad=8)
    ax.grid(axis="x", color="#edf1f3")
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
axes[0].legend(ncol=2, loc="upper left", bbox_to_anchor=(-0.02, -0.13), frameon=False)
fig.text(
    0.51,
    0.06,
    "V2 uses three seeds. V3 uses one end-to-end checkpoint.",
    fontsize=10,
    color="#425f70",
)
fig.savefig(root / "comparison.png", dpi=150)
