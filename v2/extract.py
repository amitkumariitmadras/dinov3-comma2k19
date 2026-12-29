"""Cache pre-normalization features from four frames per window."""

import os
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel
from torch.utils.data import DataLoader, Dataset

V = Path(os.getenv("V", "."))
O = Path(os.getenv("O", "."))


class Parts(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        with np.load(p) as d:
            return p.stem, d["x"], d["h"], d["y"], d["t"]


@torch.no_grad()
def features(net, x):
    x = x.permute(0, 3, 1, 2).float() / 255
    x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        z = net(x).last_hidden_state.float()
    patch = z[:, 5:].reshape(len(x), 10, 20, 768)
    return torch.stack(
        [z[:, 0], patch[:, 3:8, :10].mean((1, 2)), patch[:, 3:8, 10:].mean((1, 2))], 1
    )


def encoder():
    net = AutoModel.from_pretrained(O / "base", local_files_only=True).eval().cuda()
    net.norm = torch.nn.Identity()
    return net


if __name__ == "__main__":
    (V / "features").mkdir(exist_ok=True)
    paths = [
        p
        for p in sorted((V / "parts").glob("*.npz"))
        if ".tmp." not in p.name and not (V / "features" / p.name).exists()
    ]
    net = encoder()
    print(torch.cuda.get_device_name(), len(paths))
    for i, (key, x, h, y, t) in enumerate(
        DataLoader(Parts(paths), batch_size=None, num_workers=2)
    ):
        z = torch.cat(
            [features(net, b.cuda()).cpu() for b in x.flatten(0, 1).split(64)]
        ).reshape(len(x), 4, 3, 768)
        assert torch.isfinite(z).all()
        tmp = V / "features" / (key + ".tmp.npz")
        np.savez(tmp, z=z.numpy(), h=h.numpy(), y=y.numpy(), t=t.numpy())
        tmp.replace(V / "features" / (key + ".npz"))
        if i % 20 == 0:
            print(i, key, len(x))
