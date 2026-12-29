from data import splits
from pathlib import Path
import numpy as np
import os
import json

root = Path(os.environ["R"])
sets = splits(root)
manifest = {}
all_groups = set()
for s, keys in sets.items():
    groups = sorted(set(k.split("-")[0] for k in keys))
    assert not all_groups.intersection(groups)
    all_groups.update(groups)
    n = 0
    for key in keys:
        with np.load(root / "parts" / (key + ".npz")) as d:
            n += len(d["ix"])
    print(s, n, len(groups))
    manifest[s] = dict(windows=n, recordings=groups, clips=keys)
for s, num in [("validation", 182), ("test", 182), ("fresh", 1512)]:
    assert manifest[s]["windows"] == num
assert manifest["challenge"]["windows"] > 0
(root / "manifest.json").write_text(json.dumps(manifest, indent=2))
