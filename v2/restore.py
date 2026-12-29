"""Rebuild per-clip feature cache for training from downloaded Parquet shards."""

import os
import sys
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
import json

data = Path(sys.argv[1])
v = Path(os.environ["V"])
folder = v / "features"
folder.mkdir(exist_ok=False)
manifest = json.loads((data / "manifest.json").read_text())
for split in manifest:
    for p in sorted((data / split).glob("*.parquet")):
        table = pq.read_table(p)
        keys = np.array(table["clip"].to_pylist())
        for k in np.unique(keys):
            assert k in manifest[split]["clips"] and Path(k).name == k
            idx = keys == k

            def arr(name, *shape):
                vals = table[name].combine_chunks().values.to_numpy()
                return vals.reshape(-1, *shape)[idx]

            np.savez(
                folder / (k + ".npz"),
                z=arr("features", 4, 3, 768),
                h=arr("history", 20, 2),
                y=arr("future", 8, 2),
                t=arr("timestamps_us", 4),
            )
(v / "fixed.json").write_text(json.dumps(manifest))
