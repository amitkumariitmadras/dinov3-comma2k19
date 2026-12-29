"""Score downloaded Parquet features with no internet or backbone download."""

from pathlib import Path
import sys
import json
import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file
from model import Predictor


@torch.no_grad()
def verify(folder, data):
    torch.set_num_threads(3)
    ref = json.loads((folder / "scores.json").read_text())
    for split in ("test", "fresh", "validation"):
        ds = pq.read_table(data / split)

        def tensor(name, *shape):
            return torch.tensor(
                np.array(ds[name].to_pylist(), dtype=np.float32).reshape(-1, *shape)
            )

        h, z, y = (
            tensor("history", 20, 2),
            tensor("features", 4, 3, 768),
            tensor("future", 8, 2),
        )
        for mode in ("temporal", "single", "motion"):
            preds = []
            for seed in ref["seeds"]:
                net = Predictor(mode).eval()
                net.load_state_dict(load_file(folder / f"{mode}-{seed}.safetensors"))
                preds.append(net(h, z))
            err = (torch.stack(preds).mean(0) - y).norm(dim=2)
            expected = ref[split + "_ensemble"][mode]
            vals = [err.mean().item(), err[:, -1].mean().item()]
            np.testing.assert_allclose(
                vals, [expected["ADE"], expected["FDE"]], atol=0.0001
            )
            print(split, mode, *vals)


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
