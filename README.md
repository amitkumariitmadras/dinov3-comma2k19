# V2 · Four-frame DINOv3 on comma2k19

[Open the V2 code and instructions](v2/README.md) · [Benchmark](v2/MODEL.md) · [V1 branch](https://github.com/amitkumariitmadras/dinov3-comma2k19/tree/main)

![Measured results](v2/benchmark/comparison.png)

The root training scripts below reproduce V1. For V2 change into the v2 directory first.

---

# DINOv3 for four-second driving trajectories

Predict eight XY waypoints from one current front-camera image and 20 historical XY positions. This is supervised trajectory regression using [Meta DINOv3 ViT-B/16](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m). It does not reproduce self-supervised pretraining. Offline research only.

## Protocol

[comma2k19](https://github.com/commaai/comma2k19) via [the five-frame derivative](https://huggingface.co/datasets/amitkumariitm/Alpamayo2-Edge-Comma2k19-Expert-data) supplies 962 windows. prepare.py pins both upstream revisions and checks every source shard against its manifest. The current JPEG is resized to 224 by 448 with ImageNet normalization. Positions are forward and left in metres relative to the current pose. History spans -1.9 through 0 seconds and target offsets are 0.5 through 4 seconds. Only the current frame and history enter the network.

| Split | Recordings | Windows |
|---|---:|---:|
| Train | 11 | 598 |
| Validation | 3 | 182 |
| Test | 4 | 182 |

We rank original training recording IDs by SHA-256 of “42” followed by the ID and reserve the first three for validation. The original validation recordings serve as test for this experiment. They have been used for earlier research. Overlapping windows, repeated roads, a motion filter and camera pose noise limit generalization. Recording IDs are disjoint but roads can repeat.

1. Extrapolate velocity measured over the last 0.5 seconds. The measured reference is 3.0391 m ADE and 7.1790 m FDE. See velocity.json for individual recordings.
2. Fit an MLP to the frozen CLS embedding and flattened history divided by 30. Predict time-scaled corrections to velocity extrapolation.
3. Train the same head and also update the last two transformer blocks and final norm. Both experiments start from the same base with seed 42. AdamW uses 0.001 for the head, 0.00001 for the encoder and weight decay 0.01. Train eight epochs with BF16 autocast and gradient clipping at 1. Select each checkpoint by validation ADE. Evaluate in FP32.

ADE averages Euclidean distance across all waypoints and windows. FDE uses only the last waypoint. Mean recording ADE weights recordings equally. Lower is better. Compare tuned against frozen to estimate the effect of backbone updates. Neither comparison isolates vision from motion history. Do not compare absolute numbers with another split or horizon. One seed and four recordings make this a pilot.

## Run on Linux

Use Bash, uv, Python 3.12, a CUDA 12.4 compatible NVIDIA driver and one BF16 GPU. Accept the DINOv3 terms on the model page and wait for approval. Set RUN outside this repository on persistent storage. Keep the same RUN between shells. Use a fresh path for a new experiment.

```bash
export RUN="$HOME/dino-run-01"
bash run.sh setup
bash run.sh login
bash run.sh prepare
"$RUN/venv/bin/python" baseline.py "$RUN/data"
# Inside a single GPU allocation
bash run.sh all
cat "$RUN/model/summary.md"
bash run.sh infer
```

Alternatively submit train.sbatch with site-specific account and GPU options. Preparation requires network access. Training runs offline. The smoke step checks gradient flow on a real batch. Re-submit after interruption to resume the last completed epoch for each arm with matching settings. If needed, use BATCH=8 from the start of a fresh run. See model/scores.json for validation histories, best epochs, trainable counts, test errors and one example. Local .pt files include optimizer state and must stay private.

## Inference

Run from the source directory after training, or download both released repositories and use the downloaded model directory as the working directory. Install torch 2.6.0, torchvision 0.21.0 and requirements.txt first.

```python
from pathlib import Path
import os, torch
from drive import restore, Windows
root = Path(os.environ["RUN"])
net = restore(root / "model")
image, history, target, recording = Windows(root / "data", "test")[0]
with torch.no_grad():
    print(net(image[None], history[None])[0])
```

For new inputs use drive.transform on a PIL RGB image and a float32 tensor of shape [20, 2] in the same coordinate frame. The full custom state dict requires drive.restore.

## Publish privately

With a write-capable Hugging Face login, set HF_OWNER to your username. Run `bash run.sh upload` and optionally `bash run.sh verify` to repeat the fresh-download check. The script creates two private repositories, verifies SHA-256 hashes at pinned commits and checks CPU inference. Resume an interrupted upload with the same command. See RUN/release.json. Set SLUG before first upload to choose a different unused name.

For GitHub use a fresh unpacked source folder, authenticate gh, set GH_OWNER to your username and run `bash github.sh`. The script uses a fixed file list and creates a private repository. Review the files before publication. No data, checkpoints or cluster settings belong in Git.

## Terms

See LICENSE-comma2k19 for comma.ai data and LICENSE-DINOv3.md for Meta DINOv3 and derived weights. Keep the DINOv3 agreement with distributed weights and acknowledge the model in research. Review images for privacy before widening access.

## Alternative setup with the official Meta checkpoint

If you already have the official LVD-1689M ViT-B/16 file and prepared data ZIP, replace the login and prepare steps with the following after setup.

```bash
unzip -n /path/to/comma2k19-4s.zip -d "$RUN"
"$RUN/venv/bin/python" import_meta.py /path/to/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth "$RUN/base"
"$RUN/venv/bin/python" baseline.py "$RUN/data"
```

The converter checks the full checkpoint SHA-256, splits QKV, verifies the zero key bias and BF16 rotary periods, and loads all learned parameters strictly. Transformers recomputes rotary frequencies in FP32. The conversion checks saved-model reload, not numerical equivalence to a native Meta forward pass. Scores record the source SHA-256. Use run.sh login before publishing.

## Measured results on one L40S

| Method | ADE (m) | FDE (m) | Mean recording ADE (m) |
|---|---:|---:|---:|
| velocity | 3.0391 | 7.1790 | 2.9097 |
| frozen | 3.1191 | 7.3401 | 2.9994 |
| tuned | 3.1174 | 7.3423 | 2.9942 |


Validation selected epoch 1 for the frozen arm and epoch 1 for the tuned arm. The differences are descriptive for this split and seed. See [per-recording scores](benchmark/scores.json) and the [split manifest](benchmark/split.json).

![Test errors and validation curves](benchmark/benchmark.png)

[Model](https://huggingface.co/amitkumariitm/DINOv3-ViTB16-Comma2k19-4s) · [Dataset](https://huggingface.co/datasets/amitkumariitm/DINOv3-ViTB16-Comma2k19-4s-data)
