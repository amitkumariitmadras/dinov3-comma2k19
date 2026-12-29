import json
from pathlib import Path
import torch
import numpy as np


def splits(root, partial=False):
    ref = json.loads(Path("v2.json").read_text())
    held = {g: s for s in ("validation", "test", "fresh") for g in ref[s]["recordings"]}
    available = {p.stem for p in (root / "parts").glob("*.npz") if ".tmp" not in p.name}
    sets = {s: [] for s in ("train", "validation", "test", "fresh", "challenge")}
    if (root / "manifest.json").exists() and not partial:
        return {
            s: a["clips"]
            for s, a in json.loads((root / "manifest.json").read_text()).items()
        }
    if not partial:
        chunks = [
            {c.split("-")[0] for c in json.loads((root / f"chunk{i}.json").read_text())}
            for i in range(1, 6)
        ]
        new = sorted(chunks[-1] - set.union(*chunks[:-1]) - set(held))
        for g in new[: max(4, len(new) // 5)]:
            held[g] = "challenge"
    for key in sorted(available):
        sets[held.get(key.split("-")[0], "train")].append(key)
    if not partial:
        for s in ["validation", "test", "fresh"]:
            assert set(sets[s]) == set(ref[s]["clips"]), s
        assert sets["challenge"]
    return sets


class Windows:
    def __init__(self, root, keys, device="cuda"):
        X, H, Y, I, G = [], [], [], [], []
        n = 0
        for key in keys:
            with np.load(root / "parts" / (key + ".npz")) as d:
                x, h, y, ix, ts = [d[k] for k in ["x", "h", "y", "ix", "ts"]]
                assert (np.diff(ts[ix], axis=1) > 0).all() and ix.shape == (len(h), 8)
                X.append(torch.from_numpy(x))
                H.append(h)
                Y.append(y)
                I.append(ix + n)
                G.extend([key.split("-")[0]] * len(h))
                n += len(x)
        self.g = np.array(G)
        self.x = torch.cat(X).to(device)
        self.h = torch.tensor(np.concatenate(H), device=device)
        self.y = torch.tensor(np.concatenate(Y), device=device)
        self.ix = np.concatenate(I)
        self.n = len(self.h)
        print(
            "loaded",
            self.n,
            "windows",
            len(self.x),
            "images",
            len(set(G)),
            "recordings",
        )

    def batches(self, epoch=None, block=24, batch=6):
        rng = np.random.default_rng(42 + (epoch or 0))
        if epoch is None:
            chunks = np.array_split(np.arange(self.n), max(1, (self.n + 47) // 48))
        else:
            order = np.roll(np.arange(self.n), rng.integers(block))
            blocks = [order[i : i + block] for i in range(0, len(order), block)]
            rng.shuffle(blocks)
            chunks = [
                np.concatenate(blocks[j : j + batch])
                for j in range(0, len(blocks), batch)
            ]
        for ids in chunks:
            unique, ix = np.unique(self.ix[ids], return_inverse=True)
            to = lambda x: torch.as_tensor(x, device=self.h.device)
            sel = to(ids)
            yield (
                self.x[to(unique)],
                to(ix.reshape(len(ids), 8)),
                self.h[sel],
                self.y[sel],
            )
