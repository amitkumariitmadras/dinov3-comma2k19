"""Check the reference scores without downloading model weights."""

import json
import sys
from pathlib import Path

import torch

from drive import Windows, metrics, velocity

rows = Windows(Path(sys.argv[1]), "test").rows
history = torch.tensor([r["history"] for r in rows])
future = torch.tensor([r["future"] for r in rows])
result = metrics(
    [(velocity(history) - future).norm(dim=-1)], [r["recording"] for r in rows]
)
print(json.dumps(result, indent=2))
reference = json.loads(Path(__file__).with_name("velocity.json").read_text())
for k in ("ADE_m", "FDE_m", "mean_recording_ADE_m"):
    assert abs(result[k] - reference[k]) < 1e-4, k
