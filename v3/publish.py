"""Create a private V3 repository and verify a fresh download at its commit."""

from pathlib import Path
import hashlib, os, sys, tempfile, json
from huggingface_hub import HfApi, snapshot_download


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def publish(root, kind):
    api = HfApi()
    owner = os.environ["HF_OWNER"]
    assert api.whoami()["name"] == owner
    repo = (
        owner + "/DINOv3-Comma2k19-Temporal-V3" + ("-data" if kind == "dataset" else "")
    )
    folder = root / "release" / kind
    files = {
        p.relative_to(folder).as_posix(): sha(p)
        for p in folder.rglob("*")
        if p.is_file()
    }
    allowed = (
        {".parquet", ".md", ".json"}
        if kind == "dataset"
        else {".py", ".md", ".txt", ".safetensors", ".json"}
    )
    assert len(files) > 5 and all(
        Path(k).suffix in allowed or k == "LICENSE-comma2k19" for k in files
    )
    state = root / f"{kind}-publication.json"
    if not state.exists():
        api.create_repo(repo, repo_type=kind, private=True, exist_ok=False)
        state.write_text(json.dumps(dict(id=repo, files=files)))
    current = json.loads(state.read_text())
    assert (
        current["id"] == repo
        and current["files"] == files
        and api.repo_info(repo, repo_type=kind).private
    )
    if "commit" not in current:
        current["commit"] = api.upload_folder(
            repo_id=repo, folder_path=folder, repo_type=kind, allow_patterns=list(files)
        ).oid
        state.write_text(json.dumps(current, indent=2))
    remote = api.repo_info(repo, repo_type=kind)
    assert remote.private and remote.sha == current["commit"]
    print("private", repo, remote.sha, len(files))
    with tempfile.TemporaryDirectory(dir=root) as cache:
        path = Path(
            snapshot_download(
                repo,
                repo_type=kind,
                cache_dir=cache,
                revision=remote.sha,
                allow_patterns=list(files),
                max_workers=5,
            )
        )
        for k, value in files.items():
            if sha(path / k) != value:
                raise ValueError(k)
        if kind == "model":
            from inference import check

            name = json.loads((path / "example.json").read_text())["clip"]
            check(path, root / "parts" / (name + ".npz"))
        print("verified", repo, remote.sha, len(files))


if __name__ == "__main__":
    publish(Path(os.environ["R"]), sys.argv[1])
