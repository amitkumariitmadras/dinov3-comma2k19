import hashlib
import json
import os
import shutil
from io import BytesIO
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from PIL import Image

SRC = "amitkumariitm/Alpamayo2-Edge-Comma2k19-Expert-data"
REV = "aa378783f58c29f6a0a2595cfc7230052db6639d"
BASE = "facebook/dinov3-vitb16-pretrain-lvd1689m"
SHA = "5931719e67bbdb9737e363e781fb0c67687896bc"


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def convert(src, out):
    out.mkdir(parents=True, exist_ok=True)
    files = json.loads((src / "manifest.json").read_text())["files"]
    groups = {k: Path(k).stem.split("-")[0] for k in files}
    dev = sorted(
        {g for k, g in groups.items() if k.startswith("train/")},
        key=lambda x: hashlib.sha256(("42" + x).encode()).digest(),
    )
    test = {g for k, g in groups.items() if k.startswith("validation/")}
    assert len(dev) == 14 and len(test) == 4 and test.isdisjoint(dev)
    result = {"source": SRC, "revision": REV, "splits": {}}
    for split, ids in [
        ("train", dev[3:]),
        ("validation", dev[:3]),
        ("test", sorted(test)),
    ]:
        rows = []
        for k, g in sorted(groups.items()):
            if g not in ids:
                continue
            p = src / k
            assert sha(p) == files[k][1], k
            table = pq.read_table(
                p, columns=["xyz", "frames_jpeg", "clip_id", "timestamps_us"]
            )
            assert len(table) == files[k][0]
            for r in table.to_pylist():
                xy = np.array(r["xyz"], dtype=np.float32)[:, :2]
                assert (
                    xy.shape == (84, 2)
                    and np.isfinite(xy).all()
                    and np.linalg.norm(xy[19]) < 1e-3
                )
                img = r["frames_jpeg"][-1]
                with Image.open(BytesIO(img)) as im:
                    im.verify()
                rows.append(
                    {
                        "recording": g,
                        "clip": r["clip_id"],
                        "time_us": r["timestamps_us"][-1],
                        "image": {"bytes": img, "path": None},
                        "history": xy[:20].tolist(),
                        "future": xy[24:60:5].tolist(),
                    }
                )
        path = out / (split + ".parquet")
        pq.write_table(
            pa.Table.from_pylist(
                rows,
                schema=pa.schema(
                    [
                        ("recording", pa.string()),
                        ("clip", pa.string()),
                        ("time_us", pa.int64()),
                        (
                            "image",
                            pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
                        ),
                        ("history", pa.list_(pa.list_(pa.float32()))),
                        ("future", pa.list_(pa.list_(pa.float32()))),
                    ]
                ),
            ),
            path,
            row_group_size=32,
        )
        result["splits"][split] = {
            "recordings": ids,
            "windows": len(rows),
            "sha256": sha(path),
        }
        print(split, len(ids), len(rows))
    assert sum(s["windows"] for s in result["splits"].values()) == 962
    shutil.copyfile("LICENSE-comma2k19", out / "LICENSE")
    (out / "manifest.json").write_text(json.dumps(result, indent=2))
    (out / "README.md").write_text(f"""---
license: mit
configs:
- config_name: default
  data_files:
  - split: train
    path: train.parquet
  - split: validation
    path: validation.parquet
  - split: test
    path: test.parquet
---
# comma2k19 single-frame trajectory windows
Copyright 2018 comma.ai. Derived from https://huggingface.co/datasets/{SRC}/tree/{REV} and https://github.com/commaai/comma2k19.
The image struct contains current front JPEG bytes. History contains 20 XY positions from -1.9 s to now at 10 Hz. Future contains eight positions at 0.5 s intervals through 4 s, all in metres forward and left in the current camera frame. Camera motion approximates vehicle motion. time_us is the anchor timestamp in microseconds.
See manifest.json for recording IDs and counts. The previous validation recordings are now test. This is a small, motion-filtered highway sample with overlapping windows and possible geographic overlap. Images may contain faces or plates. Review privacy before sharing. Offline research only.
""")


if __name__ == "__main__":
    run = Path(os.environ["RUN"])
    snapshot_download(
        BASE,
        revision=SHA,
        local_dir=run / "base",
        allow_patterns=[
            "config.json",
            "*.safetensors",
            "*.safetensors.index.json",
            "preprocessor_config.json",
        ],
    )
    src = Path(
        snapshot_download(
            SRC,
            repo_type="dataset",
            revision=REV,
            allow_patterns=["manifest.json", "*/*.parquet"],
        )
    )
    convert(src, run / "data")
