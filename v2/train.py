from pathlib import Path
import json
import os
import numpy as np
import torch
from safetensors.torch import save_file, load_file
from safetensors import safe_open
import pyarrow.parquet as pq
from model import Predictor, time, velocity

V = Path(os.environ["V"])
O = Path(os.getenv("O", "."))
seeds = [42, 43, 44]
modes = ["motion", "single", "temporal"]


def dataset():
    splits = json.loads(Path("split.json").read_text())["splits"]
    held = {g: k for k in ("validation", "test") for g in splits[k]["recordings"]}
    data = {s: [] for s in splits}
    extra = V / "chunk3.json"
    if (V / "fixed.json").exists():
        fixed = json.loads((V / "fixed.json").read_text())
        for g in fixed["fresh"]["recordings"]:
            held[g] = "fresh"
        data["fresh"] = []
    elif extra.exists():
        fresh = sorted(
            set(k.split("-")[0] for k in json.loads(extra.read_text()))
            - set(held)
            - set(splits["train"]["recordings"])
        )
        for g in fresh[: max(4, len(fresh) // 5)]:
            held[g] = "fresh"
        data["fresh"] = []
    for p in sorted((V / "features").glob("*.npz")):
        if ".tmp." in p.name:
            continue
        group = p.stem.split("-")[0]
        split = held.get(group, "train")
        with np.load(p) as f:
            assert (np.diff(f["t"], axis=1) > 0).all()
            data[split].append((p.stem, f["h"], f["y"], f["z"], f["t"]))
    result = {}
    manifest = {}
    for s, rows in data.items():
        keys = [(key, int(t[-1])) for key, _, _, _, ts in rows for t in ts]
        assert len(set(keys)) == len(keys)
        groups = np.array([k.split("-")[0] for k, _ in keys])
        h, y, z = [np.concatenate([r[i] for r in rows]) for i in [1, 2, 3]]
        if s in ("validation", "test") and not (V / "fixed.json").exists():
            ref = {
                (r["clip"], r["time_us"]): r
                for r in pq.read_table(
                    O / "data" / (s + ".parquet"),
                    columns=["clip", "time_us", "history", "future"],
                ).to_pylist()
            }
            assert set(keys) == set(ref), (s, len(keys), len(ref))
            for arr, field in [(h, "history"), (y, "future")]:
                np.testing.assert_allclose(
                    arr, [ref[k][field] for k in keys], atol=1e-4
                )
        manifest[s] = dict(
            windows=len(keys),
            recordings=sorted(set(groups)),
            clips=[r[0] for r in rows],
        )
        result[s] = (
            torch.tensor(h, device="cuda"),
            torch.tensor(y, device="cuda"),
            torch.tensor(z, device="cuda"),
            groups,
        )
        print(s, len(keys), len(set(groups)))
    all_ids = [g for m in manifest.values() for g in m["recordings"]]
    assert len(set(all_ids)) == len(all_ids)
    return result, manifest


def metrics(pred, data):
    _, y, _, g = data
    err = (pred - y).norm(dim=2).cpu().numpy()
    by = {
        k: [float(err[g == k].mean()), float(err[g == k, -1].mean())]
        for k in sorted(set(g))
    }
    return dict(
        macro_ADE=float(np.mean([v[0] for v in by.values()])),
        ADE=float(err.mean()),
        FDE=float(err[:, -1].mean()),
        by_recording=by,
    )


def main():
    ds, manifest = dataset()
    h, y, z, _ = ds["train"]
    vh, vy, vz, _ = ds["validation"]
    dest = V / os.getenv("EXP", "pilot")
    dest.mkdir(exist_ok=True)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
    with safe_open(O / "base/model.safetensors", framework="pt") as f:
        norm = {k: f.get_tensor("norm." + k) for k in ("weight", "bias")}
    results = {"seeds": seeds, "validation": {}}
    torch.set_float32_matmul_precision("high")
    for mode in modes:
        results["validation"][mode] = []
        for seed in seeds:
            torch.manual_seed(seed)
            net = Predictor(mode, norm).cuda()
            opt = torch.optim.AdamW(
                net.parameters(), lr=0.001, weight_decay=0.02, fused=True
            )
            best = float("inf")
            for epoch in range(22):
                net.train()
                if epoch in (12, 18):
                    opt.param_groups[0]["lr"] *= 0.4
                for idx in torch.randperm(len(h), device="cuda").split(1024):
                    opt.zero_grad(set_to_none=True)
                    diff = net(h[idx], z[idx]) - y[idx]
                    loss = diff.norm(dim=2).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        net.parameters(), 1.0, error_if_nonfinite=True
                    )
                    opt.step()
                net.eval()
                with torch.no_grad():
                    ade = float((net(vh, vz) - vy).norm(dim=2).mean())
                if ade < best:
                    best = ade
                    best_epoch = epoch + 1
                    save_file(net.state_dict(), dest / f"{mode}-{seed}.safetensors")
            results["validation"][mode].append([best_epoch, best])
            print(mode, seed, best_epoch, best)
    torch.set_float32_matmul_precision("highest")
    with torch.no_grad():
        for split in [k for k in ds if k != "train"]:
            d = ds[split]
            x, _, f, _ = d
            table = {}
            for k in [5, 1]:
                table["velocity" + str(k)] = metrics(
                    velocity(x, k)[:, None] * time(x), d
                )
            t = time(x)
            for k in (5, 10):
                a = (velocity(x, 1) - velocity(x, k)) * 20 / (k - 1)
                table["accel" + str(k)] = metrics(
                    velocity(x, 1)[:, None] * t + 0.5 * a[:, None] * t * (t + 0.1), d
                )
            for mode in modes:
                preds = []
                for seed in seeds:
                    net = Predictor(mode).cuda().eval()
                    net.load_state_dict(load_file(dest / f"{mode}-{seed}.safetensors"))
                    preds.append(net(x, f))
                table[mode] = metrics(torch.stack(preds).mean(0), d)
                table[mode]["seeds"] = [metrics(p, d)["ADE"] for p in preds]
            results[split + "_ensemble"] = table
            print(
                split,
                [(k, round(v["ADE"], 4), round(v["FDE"], 4)) for k, v in table.items()],
            )
    (dest / "scores.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
