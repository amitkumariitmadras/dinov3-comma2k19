import json, shutil, os
from pathlib import Path
from inference import check

r = Path(os.environ["R"])
folder = r / "release/model"
folder.mkdir(parents=True, exist_ok=True)
for name in (
    "config.json",
    "planner.safetensors",
    "motion.safetensors",
    "scores.json",
    "history.json",
):
    shutil.copy(r / "final" / name, folder)
for name in [
    "LICENSE-DINOv3.md",
    "network.py",
    "inference.py",
    "requirements.txt",
    "archive.py",
    "data.py",
]:
    shutil.copy(name, folder)
shutil.copy(r / "manifest.json", folder)
shutil.copy(r / "v2-challenge.json", folder)
shutil.copy("MODEL.md", folder / "README.md")
check(
    folder,
    r
    / "parts"
    / (json.loads((r / "manifest.json").read_text())["test"]["clips"][0] + ".npz"),
    True,
)
