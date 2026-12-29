import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, snapshot_download

from drive import infer, sha

run = Path(os.environ["RUN"])
api = HfApi()
owner = api.whoami()["name"]
assert owner == os.environ["HF_OWNER"], "Check HF_OWNER and your login"
slug = os.getenv("SLUG", "DINOv3-ViTB16-Comma2k19-4s")
state = run / "release.json"
record = json.loads(state.read_text()) if state.exists() else {}
files = {
    "dataset": "train.parquet validation.parquet test.parquet manifest.json README.md LICENSE",
    "model": "model.safetensors config.json LICENSE.md README.md scores.json summary.md split.json drive.py prepare.py requirements.txt",
}


def persist():
    tmp = state.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2))
    tmp.replace(state)


assert sha(run / "model/split.json") == sha(run / "data/manifest.json")
with tempfile.TemporaryDirectory(dir=run) as tmp:
    for kind, names in files.items():
        rid = owner + "/" + slug + ("-data" if kind == "dataset" else "")
        folder = run / ("data" if kind == "dataset" else "model")
        stage = Path(tmp) / kind
        stage.mkdir()
        for name in names.split():
            shutil.copyfile(folder / name, stage / name)
        if kind == "model":
            with (stage / "README.md").open("a") as f:
                f.write(
                    f"\nDataset: https://huggingface.co/datasets/{owner}/{slug}-data\n"
                )
        hashes = {p.name: sha(p) for p in stage.iterdir()}
        if kind not in record:
            if sys.argv[1] != "upload":
                raise RuntimeError("Upload first")
            api.create_repo(rid, repo_type=kind, private=True, exist_ok=False)
            record[kind] = {"id": rid, "hashes": hashes}
            persist()
        entry = record[kind]
        assert entry["id"] == rid and entry["hashes"] == hashes, (
            "Release changed. Use a new RUN and slug."
        )
        if "commit" not in entry:
            assert (
                sys.argv[1] == "upload" and api.repo_info(rid, repo_type=kind).private
            )
            entry["commit"] = api.upload_folder(
                repo_id=rid, repo_type=kind, folder_path=stage
            ).oid
            persist()
        path = Path(
            snapshot_download(
                rid,
                repo_type=kind,
                revision=entry["commit"],
                cache_dir=Path(tmp) / "fresh",
                allow_patterns=list(hashes),
            )
        )
        assert all(sha(path / k) == v for k, v in hashes.items())
        if kind == "dataset":
            data = path
        else:
            expected = json.loads((path / "scores.json").read_text())["example_xy"]
            np.testing.assert_allclose(
                infer(path, data), expected, rtol=1e-4, atol=1e-4
            )
        print("Verified", rid, entry["commit"])
