"""Evaluate the saved full backbone and temporal head without access to the base checkpoint."""

import json
import sys
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from network import Planner


def load(folder, device):
    model = Planner(folder, pretrained=False)
    model.load_state_dict(load_file(Path(folder) / "planner.safetensors"), strict=True)
    return model.eval().to(device)


@torch.inference_mode()
def predict(model, images, history):
    assert images.shape[1:] == (8, 64, 192, 3) and images.dtype == np.uint8
    assert history.shape == (len(images), 20, 2) and np.isfinite(history).all()
    device = next(model.parameters()).device
    x = torch.as_tensor(images, device=device).flatten(0, 1)
    ix = torch.arange(len(x), device=device).view(-1, 8)
    h = torch.as_tensor(history, dtype=torch.float32, device=device)
    with torch.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
        return model(x, ix, h).cpu().numpy()


def check(folder, clip, write=False):
    model = load(folder, "cpu")
    with np.load(clip) as f:
        pred = predict(model, f["x"][f["ix"][:2]], f["h"][:2])
    path = folder / "example.json"
    if write:
        path.write_text(json.dumps(dict(clip=clip.stem, xy=pred.tolist()), indent=2))
    else:
        info = json.loads(path.read_text())
        assert info["clip"] == clip.stem
        np.testing.assert_allclose(info["xy"], pred, rtol=0.0001, atol=0.0001)
    print(pred[0])


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]), "--record" in sys.argv)
