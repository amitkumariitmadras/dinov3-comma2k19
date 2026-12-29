"""Run the released ensemble from raw uint8 four-frame windows."""

import sys
from pathlib import Path
import torch
import numpy as np
from transformers import AutoModel
from safetensors.torch import load_file
from model import Predictor
from extract import features


@torch.inference_mode()
def predict(folder, base, x, h, mode="temporal"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert x.shape[1:] == (4, 160, 320, 3) and h.shape == (len(x), 20, 2)
    if mode != "motion":
        net = AutoModel.from_pretrained(base, local_files_only=True).eval().to(device)
        net.norm = torch.nn.Identity()
        z = features(net, torch.as_tensor(x, device=device).flatten(0, 1)).reshape(
            len(x), 4, 3, 768
        )
    else:
        z = None
    preds = []
    for seed in [42, 43, 44]:
        model = Predictor(mode)
        model.load_state_dict(load_file(Path(folder) / f"{mode}-{seed}.safetensors"))
        preds.append(
            model.to(device).eval()(
                torch.as_tensor(h, device=device, dtype=torch.float32), z
            )
        )
    return torch.stack(preds).mean(0).cpu()


if __name__ == "__main__":
    with np.load(sys.argv[3]) as d:
        print(
            predict(sys.argv[1], sys.argv[2], d["x"][:1], d["h"][:1], *sys.argv[4:])[
                0
            ].tolist()
        )
