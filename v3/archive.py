"""Create private lossless clip shards and reconstruct model inputs."""

import os
import json
import hashlib
import shutil
import sys
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from data import splits
from concurrent.futures import ThreadPoolExecutor


def digest(row):
    h = hashlib.sha256()
    for k in ("x", "ts", "ix", "h", "y"):
        h.update(row[k].tobytes())
    return h.hexdigest()


def restore(row):
    frames = np.frombuffer(row["rgb_delta"], dtype="u1").reshape(-1, 64, 192, 3)
    a = dict(
        x=np.cumsum(frames, axis=2, dtype="u1"),
        ts=np.frombuffer(row["ts"], dtype="<i8"),
        ix=np.frombuffer(row["ix"], dtype="<i8").reshape(-1, 8),
        h=np.frombuffer(row["h"], dtype="<f4").reshape(-1, 20, 2),
        y=np.frombuffer(row["y"], dtype="<f4").reshape(-1, 8, 2),
    )
    assert digest(a) == row["sha256"]
    return a


def unpack(src, root):
    manifest = json.loads((src / "manifest.json").read_text())
    dest = root / "parts"
    dest.mkdir(parents=True, exist_ok=True)
    for split, m in manifest.items():
        keys = []
        for p in sorted((src / split).glob("*.parquet")):
            for batch in pq.ParquetFile(p).iter_batches(batch_size=1):
                r = batch.to_pylist()[0]
                key = r["clip"]
                assert key in m["clips"] and Path(key).name == key
                keys.append(key)
                np.savez(dest / (key + ".npz"), **restore(r))
        assert sorted(keys) == sorted(m["clips"])
    shutil.copyfile(src / "manifest.json", root / "manifest.json")


def pack(root):
    dest = root / "release/dataset"
    dest.mkdir(parents=True, exist_ok=True)
    sets = splits(root)
    assert set(k for keys in sets.values() for k in keys) == {
        p.stem for p in (root / "parts").glob("*.npz")
    }
    manifest = {}
    groups = set()
    for split, keys in sets.items():
        ids = {k.split("-")[0] for k in keys}
        assert not groups.intersection(ids)
        groups.update(ids)
        n = 0
        for key in keys:
            with np.load(root / "parts" / (key + ".npz")) as d:
                n += len(d["ix"])
        manifest[split] = dict(recordings=sorted(ids), clips=keys, windows=n)
        print(split, len(keys), len(ids), n)
    for s, num in [("validation", 182), ("test", 182), ("fresh", 1512)]:
        assert manifest[s]["windows"] == num
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    shutil.copy(root / "manifest.json", dest)
    shutil.copy("LICENSE-comma2k19", dest)
    shutil.copyfile("DATASET.md", dest / "README.md")
    tasks = []
    for split, keys in sets.items():
        folder = dest / split
        folder.mkdir(exist_ok=True)
        for i in range(0, len(keys), 16):
            tasks.append((folder / f"part-{i // 16:03d}.parquet", keys[i : i + 16]))

    def write(task):
        path, keys = task
        rows = []
        for key in keys:
            with np.load(root / "parts" / (key + ".npz")) as f:
                d = dict(f)
            x = d["x"]
            delta = x.copy()
            delta[:, :, 1:] -= x[:, :, :-1]
            row = {k: d[k].tobytes() for k in ["ts", "ix", "h", "y"]}
            row.update(
                clip=key,
                recording=key.split("-")[0],
                windows=len(d["h"]),
                sha256=digest(d),
                rgb_delta=delta.tobytes(),
            )
            rows.append(row)
        pq.write_table(
            pa.Table.from_pylist(rows),
            path,
            row_group_size=1,
            use_dictionary=False,
            compression="zstd",
            compression_level=2,
            write_statistics=["clip", "recording", "windows"],
        )
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1):
            restore(batch.to_pylist()[0])
        print(path.name, "verified")

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(write, tasks))


if __name__ == "__main__":
    if sys.argv[1] == "pack":
        pack(Path(os.environ["R"]))
    else:
        unpack(Path(sys.argv[2]), Path(sys.argv[3]))
