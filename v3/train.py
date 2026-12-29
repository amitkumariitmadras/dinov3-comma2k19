import sys
import os
import json
import time
import math
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file, load_file
from network import Planner, Motion
from data import Windows, splits

root = Path(os.environ["R"])
base = Path(os.environ["O"]) / "base"


def grad_check(net):
    mods = [
        net.encoder.embeddings.patch_embeddings,
        *net.encoder.layer,
        net.encoder.norm,
        net.fusion,
    ]
    vals = [
        max(float(p.grad.abs().max()) for p in l.parameters() if p.grad is not None)
        for l in mods
    ]
    assert all(math.isfinite(a) and a > 0 for a in vals), vals
    return vals


def optimizer(net):
    return torch.optim.AdamW(
        [
            {"params": net.encoder.parameters(), "lr": 2e-6},
            {"params": net.motion.parameters(), "lr": 4e-5},
            {
                "params": [
                    *net.visual.parameters(),
                    *net.attn.parameters(),
                    *net.fusion.parameters(),
                ],
                "lr": 4e-4,
            },
        ],
        weight_decay=0.03,
        fused=True,
    )


def epoch(net, ds, opt, ep, smoke=False):
    net.train()
    start = time.time()
    before = [l.attention.q_proj.weight.detach().clone() for l in net.encoder.layer]
    for j, (x, ix, h, y) in enumerate(
        ds.batches(ep, block=12, batch=14) if ep >= 3 else ds.batches(ep)
    ):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(x, ix, h)
            loss = (pred - y).norm(dim=-1).mean()
        loss.backward()
        if j == 0:
            grads = grad_check(net)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if j == 0:
            changes = [
                float((l.attention.q_proj.weight.detach() - v).abs().max())
                for l, v in zip(net.encoder.layer, before)
            ]
            assert all(a > 0 for a in changes)
            print("updated all 12 blocks", min(changes), max(changes))
            (root / f"grad-{ep}.json").write_text(
                json.dumps(dict(gradients=grads, changes=changes))
            )
        if j % 100 == 0 or (smoke and j == 9):
            print(
                ep,
                j,
                len(x),
                float(loss.detach()),
                round(time.time() - start, 2),
                round(torch.cuda.max_memory_allocated() / 1e9, 2),
            )
        if smoke and j >= 9:
            break


@torch.no_grad()
def forecast(net, ds, mode="full"):
    net.eval()
    if mode == "motion":
        return net(ds.h)
    out = []
    for x, ix, h, y in ds.batches():
        if mode == "last":
            ix = ix[:, -1:].expand_as(ix)
        if mode == "short":
            ix = ix[:, -4:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(net(x, ix, h))
    return torch.cat(out).float()


def metrics(p, ds):
    e = (p - ds.y).norm(dim=-1).detach().cpu().numpy()
    assert np.isfinite(e).all()
    by = {
        str(k): [float(e[ds.g == k].mean()), float(e[ds.g == k, -1].mean())]
        for k in sorted(set(ds.g))
    }
    return dict(
        ADE=float(e.mean()),
        FDE=float(e[:, -1].mean()),
        macro_ADE=float(np.mean([a[0] for a in by.values()])),
        by_recording=by,
    )


def save(net, file):
    tmp = file.with_suffix(".partial")
    save_file(net.state_dict(), tmp)
    tmp.replace(file)


def fit_motion(ds, va, out):
    net = Motion().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, fused=True)
    best = math.inf
    for i in range(30):
        if i in [14, 23]:
            opt.param_groups[0]["lr"] *= 0.35
        net.train()
        for ids in torch.randperm(ds.n, device="cuda").split(1024):
            h, y = ds.h[ids], ds.y[ids]
            loss = (net(h) - y).norm(dim=-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        score = metrics(forecast(net, va, "motion"), va)["ADE"]
        if score < best:
            best = score
            save(net, out / "motion.safetensors")
    net.load_state_dict(load_file(out / "motion.safetensors"))
    print("motion validation", best)
    return net


def main():
    stage = sys.argv[1]
    pilot = stage in ["pilot", "warmup"]
    out = root / (stage if pilot else "final")
    out.mkdir(exist_ok=True)
    keys = splits(root, pilot)
    if pilot:
        allowed = set(
            k
            for i in range(1, 4 if stage == "warmup" else 2)
            for k in json.loads((root / f"chunk{i}.json").read_text())
        )
        keys["train"] = [k for k in keys["train"] if k in allowed]
    print("train clips", len(keys["train"]))
    ds = Windows(root, keys["train"])
    va = Windows(root, keys["validation"])
    assert va.n == 182
    torch.set_float32_matmul_precision("high")
    motion = fit_motion(ds, va, out)
    net = Planner(base).cuda()
    net.motion.load_state_dict(motion.state_dict())
    previous = root / "warmup"
    if not pilot and previous.exists():
        net.load_state_dict(load_file(previous / "planner.safetensors"))
        print("continued from warmup", metrics(forecast(net, va), va)["ADE"])
    opt = optimizer(net)
    if stage == "warmup":
        opt.param_groups[0]["lr"] = 4e-6
    history = []
    best = math.inf
    for ep in range(1, 1 + (2 if pilot else 3)):
        if ep > 1:
            for group in opt.param_groups:
                group["lr"] *= 0.55
        epoch(net, ds, opt, ep + (0 if pilot else 2))
        scores = metrics(forecast(net, va), va)
        history.append(scores)
        print("validation", ep, scores["ADE"], scores["FDE"])
        if scores["ADE"] < best:
            best = scores["ADE"]
            save(net, out / "planner.safetensors")
        (out / "history.json").write_text(json.dumps(history, indent=2))
    net.encoder.config._name_or_path = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    net.encoder.config.save_pretrained(out)
    if pilot:
        return
    net.load_state_dict(load_file(out / "planner.safetensors"))
    results = {
        "history": history,
        "epoch": 1 + int(np.argmin([s["ADE"] for s in history])),
        "params": sum(p.numel() for p in net.parameters() if p.requires_grad),
    }
    for s in ["validation", "test", "fresh", "challenge"]:
        d = va if s == "validation" else Windows(root, keys[s])
        if s in ["test", "fresh"]:
            assert d.n == {"test": 182, "fresh": 1512}[s]
        row = {"motion": metrics(forecast(motion, d, "motion"), d)}
        for mode in ["full", "short", "last"]:
            row[mode] = metrics(forecast(net, d, mode), d)
        print(s, [(k, round(a["ADE"], 4), round(a["FDE"], 4)) for k, a in row.items()])
        results[s] = row
        (out / "scores.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    torch.manual_seed(42)
    print(torch.cuda.get_device_name())
    if sys.argv[1] == "smoke":
        ds = Windows(root, splits(root, True)["train"][:18])
        net = Planner(base).cuda()
        epoch(net, ds, optimizer(net), 0, True)
    else:
        main()
