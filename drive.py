import json
import math
import os
import random
import shutil
import sys
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from transformers import AutoConfig, AutoModel

from prepare import BASE, SHA, sha

times = torch.arange(1, 9).float().view(1, 8, 1) / 2
transform = T.Compose(
    [
        T.Resize((224, 448), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def velocity(h):
    return ((h[:, -1] - h[:, -6]) / 0.5)[:, None] * times.to(h)


def revision(run):
    marker = run / "base/meta.sha256"
    return "meta-sha256-" + marker.read_text().strip() if marker.exists() else SHA


class Windows(Dataset):
    def __init__(self, folder, split):
        p = folder / (split + ".parquet")
        self.meta = json.loads((folder / "manifest.json").read_text())["splits"][split]
        assert sha(p) == self.meta["sha256"]
        self.rows = pq.read_table(p).to_pylist()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return (
            transform(Image.open(BytesIO(r["image"]["bytes"])).convert("RGB")),
            torch.tensor(r["history"]),
            torch.tensor(r["future"]),
            r["recording"],
        )


class Planner(nn.Module):
    def __init__(self, base, blocks):
        super().__init__()
        self.encoder = base.requires_grad_(False)
        self.blocks = blocks
        if blocks:
            for layer in base.layer[-blocks:]:
                layer.requires_grad_(True)
            base.norm.requires_grad_(True)
        self.head = nn.Sequential(
            nn.Linear(base.config.hidden_size + 40, 256), nn.GELU(), nn.Linear(256, 16)
        )
        nn.init.zeros_(self.head[-1].bias)
        nn.init.normal_(self.head[-1].weight, std=0.001)

    def forward(self, x, h):
        z = self.encoder(pixel_values=x).last_hidden_state[:, 0].float()
        delta = (
            self.head(torch.cat([z, h.flatten(1) / 30], 1)).float().reshape(-1, 8, 2)
        )
        return velocity(h) + times.to(h) * delta


def metrics(errors, ids):
    e = torch.cat(errors)
    assert torch.isfinite(e).all()

    def pair(a):
        return {"ADE_m": a.mean().item(), "FDE_m": a[:, -1].mean().item()}

    by = {i: pair(e[[k == i for k in ids]]) for i in sorted(set(ids))}
    return dict(
        **pair(e),
        windows=len(e),
        by_recording=by,
        mean_recording_ADE_m=sum(v["ADE_m"] for v in by.values()) / len(by),
    )


@torch.no_grad()
def score(model, loader, device):
    errors = []
    ids = []
    if model is not None:
        model.eval()
    for x, h, y, g in loader:
        pred = velocity(h) if model is None else model(x.to(device), h.to(device)).cpu()
        errors.append((pred - y).norm(dim=-1))
        ids.extend(g)
    return metrics(errors, ids)


def train(run, data, device, blocks, epochs, batch, seed, smoke=False):
    name = "tuned" if blocks else "frozen"
    random.seed(seed)
    torch.manual_seed(seed)
    net = Planner(
        AutoModel.from_pretrained(run / "base", local_files_only=True), blocks
    ).to(device)
    params = [p for p in net.encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": net.head.parameters(), "lr": 0.001},
            {"params": params, "lr": 0.00001},
        ],
        weight_decay=0.01,
    )
    best = math.inf
    history = []
    start = 0
    last = run / (name + ".pt")
    weights = run / (name + ".safetensors")
    settings = {
        "seed": seed,
        "batch": batch,
        "blocks": blocks,
        "manifest": sha(run / "data/manifest.json"),
        "base": revision(run),
    }
    if last.exists() and not smoke:
        ck = torch.load(last, map_location="cpu", weights_only=True)
        assert ck["settings"] == settings, "Use a fresh RUN"
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        history = ck["history"]
        start = len(history)
        best = min(history)
    for epoch in range(start, epochs):
        torch.manual_seed(seed + epoch)
        net.train()
        if not blocks:
            net.encoder.eval()
        loader = DataLoader(
            data["train"], batch, shuffle=True, num_workers=0 if smoke else 2
        )
        for j, (x, h, y, _) in enumerate(loader):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                pred = net(x.to(device), h.to(device))
                loss = (pred - y.to(device)).norm(dim=-1).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            if j == 0:
                assert net.head[-1].weight.grad.abs().sum() > 0
                if blocks:
                    assert any(
                        p.grad is not None and p.grad.abs().sum() > 0
                        for p in net.encoder.layer[-1].parameters()
                    )
            opt.step()
            if smoke:
                print("Gradient check passed", name, float(loss.detach()))
                return
        ade = score(net, data["validation"], device)["ADE_m"]
        print(name, epoch + 1, "validation ADE", ade)
        history.append(ade)
        if ade < best:
            save_file(net.state_dict(), str(weights) + ".tmp")
            os.replace(str(weights) + ".tmp", weights)
            best = ade
        torch.save(
            {
                "settings": settings,
                "net": net.state_dict(),
                "opt": opt.state_dict(),
                "history": history,
            },
            str(last) + ".tmp",
        )
        os.replace(str(last) + ".tmp", last)
    net.load_state_dict(load_file(str(weights)))
    return net, {
        "epoch": history.index(best) + 1,
        "validation_ADE_m": history,
        "trainable": sum(p.numel() for p in net.parameters() if p.requires_grad),
    }


def restore(folder):
    net = Planner(
        AutoModel.from_config(
            AutoConfig.from_pretrained(folder, local_files_only=True)
        ),
        2,
    )
    net.load_state_dict(load_file(str(folder / "model.safetensors")))
    return net.eval()


def infer(folder, data):
    x, h, _, _ = Windows(data, "test")[0]
    with torch.no_grad():
        return restore(folder)(x[None], h[None])[0].tolist()


def main(run, device="cuda", smoke=False, epochs=8, batch=16):
    if device == "cuda":
        assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
        print(torch.cuda.get_device_name())
    data = {"train": Windows(run / "data", "train")}
    if smoke:
        return train(run, data, device, 2, 1, batch, 42, True)
    for s in ["validation", "test"]:
        data[s] = DataLoader(Windows(run / "data", s), batch)
    results = {"velocity": score(None, data["test"], device)}
    for name, blocks in [("frozen", 0), ("tuned", 2)]:
        net, record = train(run, data, device, blocks, epochs, batch, 42)
        results[name] = dict(**record, **score(net, data["test"], device))
        if not blocks:
            del net
    dest = run / "model"
    dest.mkdir(exist_ok=True)
    net.encoder.config._name_or_path = BASE
    net.encoder.config.save_pretrained(dest)
    shutil.copyfile(run / "tuned.safetensors", dest / "model.safetensors")
    shutil.copyfile("LICENSE-DINOv3.md", dest / "LICENSE.md")
    shutil.copyfile(run / "data/manifest.json", dest / "split.json")
    for file in ["drive.py", "prepare.py", "requirements.txt"]:
        shutil.copyfile(file, dest / file)
    results.update(
        seed=42,
        batch=batch,
        base=BASE,
        revision=revision(run),
        example_xy=infer(dest, run / "data"),
    )
    (dest / "scores.json").write_text(json.dumps(results, indent=2))
    report = "| Method | ADE (m) | FDE (m) | Mean recording ADE (m) |\n|---|---:|---:|---:|\n"
    for name in ["velocity", "frozen", "tuned"]:
        a = results[name]
        report += f"| {name} | {a['ADE_m']:.4f} | {a['FDE_m']:.4f} | {a['mean_recording_ADE_m']:.4f} |\n"
    print(report)
    (dest / "summary.md").write_text(report)
    (dest / "README.md").write_text(f"""---
license: other
license_name: dinov3-license
license_link: LICENSE.md
base_model: {BASE}
---
# DINOv3 ViT-B/16 on comma2k19
Uses Meta DINOv3 under its included agreement. Full custom PyTorch planner with the final two transformer blocks, final norm and trajectory head trained. See scores.json for settings and selection by minimum validation ADE. Frozen uses the same trainable head with a fixed encoder. Both add residuals to a 0.5 s velocity extrapolation.

{report}

Four-second open-loop XY errors on four held-out recording IDs. Lower is better. One training seed, overlapping windows, possible geographic overlap and a previously used evaluation set. No closed-loop evaluation. Research only. Do not use for vehicle control.

With torch 2.6.0, torchvision 0.21.0 and requirements.txt installed, run from the downloaded model folder after reviewing code. Use `python drive.py infer . /path/to/downloaded/dataset`. The output is eight forward/left XY points in metres. Use drive.restore for custom input. AutoModel alone omits the trajectory head.
""")


if __name__ == "__main__":
    if sys.argv[1] == "infer":
        print(infer(Path(sys.argv[2]), Path(sys.argv[3])))
    else:
        main(
            Path(os.environ["RUN"]),
            smoke=sys.argv[1] == "smoke",
            batch=int(os.getenv("BATCH", "16")),
        )
