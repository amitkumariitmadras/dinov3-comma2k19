"""Build a reproducible release from the exact float32 features used by training."""

from pathlib import Path
import os
import json
import shutil
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def pack(v, dest):
    manifest = json.loads((dest / "manifest.json").read_text())
    out = v / "release" / "dataset"
    out.mkdir(parents=True, exist_ok=True)
    for s, m in manifest.items():
        folder = out / s
        folder.mkdir(exist_ok=True)
        clips = m["clips"]
        total = 0
        for i in range(0, len(clips), 40):
            tables = []
            for key in clips[i : i + 40]:
                with np.load(v / "features" / (key + ".npz")) as f:
                    n = len(f["h"])
                    total += n
                    table = {"recording": [key.split("-")[0]] * n, "clip": [key] * n}
                    for col, k in [
                        ("timestamps_us", "t"),
                        ("history", "h"),
                        ("future", "y"),
                        ("features", "z"),
                    ]:
                        a = f[k]
                        table[col] = pa.FixedSizeListArray.from_arrays(
                            pa.array(a.ravel()), int(np.prod(a.shape[1:]))
                        )
                    tables.append(pa.table(table))
            pq.write_table(
                pa.concat_tables(tables),
                folder / f"part-{i // 40:03d}.parquet",
                compression="zstd",
                row_group_size=128,
                use_dictionary=["clip", "recording"],
            )
        assert total == m["windows"]
    shutil.copy(dest / "manifest.json", out)
    shutil.copy("LICENSE-comma2k19", out)
    shutil.copy("LICENSE-DINOv3.md", out)
    lines = "".join(f"  - split: {s}\n    path: {s}/*.parquet\n" for s in manifest)
    (out / "README.md").write_text(f"""---
license: other
configs:
- config_name: default
  data_files:
{lines}---
# Four-frame comma2k19 trajectory features
Derived from [comma.ai](https://huggingface.co/datasets/commaai/comma2k19/tree/4bff77c7254c654c28d4c2726186b4e825adccee), chunks 1–3. See LICENSE-comma2k19 and LICENSE-DINOv3.md. Uses Meta DINOv3 ViT-B/16 LVD-1689M. Related [model](https://huggingface.co/amitkumariitm/DINOv3-Comma2k19-Temporal-V2).

Each Parquet row holds the exact features used for training. Reshape features to [4,3,768] in C order for four frames and three vectors per frame (CLS, pooled left and right road regions before final normalization). Camera frames have offsets -10, -2, -1 and 0 in the source video. timestamps_us gives their capture times in microseconds. There are no raw images in this feature release. The code repository includes the video conversion.

Reshape history to [20,2] for -1.9 to 0 seconds in steps of 0.1. Reshape future to [8,2] for 0.5 to 4 seconds in steps of 0.5. XY in metres points forward and left in the current camera frame. Pose estimates approximate vehicle motion.
Train, validation, test and fresh are recording-disjoint. Test is reused from V1. Fresh is drawn from separate recordings in chunk 3. Windows overlap within recordings and roads can repeat. Motion and orientation quality filters select a subset of highway driving. For offline research only.
""")
    model = v / "release" / "model"
    model.mkdir(exist_ok=True)
    for p in list(dest.glob("*.safetensors")) + list(dest.glob("*.json")):
        shutil.copy(p, model)
    for name in [
        "LICENSE-DINOv3.md",
        "model.py",
        "infer.py",
        "extract.py",
        "import_meta.py",
        "requirements.txt",
        "evaluate.py",
    ]:
        shutil.copy(name, model)
    shutil.copy("MODEL.md", model / "README.md")


if __name__ == "__main__":
    v = Path(os.environ["V"])
    pack(v, v / "final")
