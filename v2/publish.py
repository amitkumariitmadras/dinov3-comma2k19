"""Upload only approved files to new private repositories and verify pinned downloads."""

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
from evaluate import verify

api = HfApi()
owner = os.environ["HF_OWNER"]
assert api.whoami()["name"] == owner
v = Path(os.environ["V"])
state = v / "publication.json"
rec = json.loads(state.read_text()) if state.exists() else {}


def save():
    tmp = state.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=2))
    tmp.replace(state)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


with tempfile.TemporaryDirectory(dir=v) as tmp:
    paths = {}
    for kind in ("dataset", "model"):
        folder = v / "release" / kind
        rid = (
            owner
            + "/DINOv3-Comma2k19-Temporal-V2"
            + ("-data" if kind == "dataset" else "")
        )
        files = {
            str(p.relative_to(folder)): digest(p)
            for p in folder.rglob("*")
            if p.is_file()
        }
        assert len(files) > 5 and all(
            p.endswith((".safetensors", ".py", ".md", ".txt", ".json", ".parquet"))
            or p == "LICENSE-comma2k19"
            for p in files
        )
        if kind not in rec:
            assert sys.argv[1] == "upload"
            api.create_repo(rid, repo_type=kind, private=True, exist_ok=False)
            rec[kind] = dict(id=rid, hashes=files)
            save()
        entry = rec[kind]
        assert entry["hashes"] == files and rid == entry["id"]
        assert api.repo_info(rid, repo_type=kind).private
        if "commit" not in entry:
            assert sys.argv[1] == "upload"
            entry["commit"] = api.upload_folder(
                repo_id=rid,
                repo_type=kind,
                folder_path=folder,
                allow_patterns=list(files),
            ).oid
            save()
        remote = api.repo_info(rid, repo_type=kind)
        assert remote.private and remote.sha == entry["commit"]
        paths[kind] = Path(
            snapshot_download(
                rid,
                repo_type=kind,
                revision=entry["commit"],
                cache_dir=tmp,
                allow_patterns=list(files),
            )
        )
        for p, h in files.items():
            assert digest(paths[kind] / p) == h, p
        print("verified", rid, entry["commit"], len(files))
    verify(paths["model"], paths["dataset"])
