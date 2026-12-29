# DINOv3 V2 · four-frame trajectory forecasting

Predict the next four seconds of motion from four RGB frames and 1.9 seconds of camera pose history. [Private weights](https://huggingface.co/amitkumariitm/DINOv3-Comma2k19-Temporal-V2) · [Private feature dataset](https://huggingface.co/datasets/amitkumariitm/DINOv3-Comma2k19-Temporal-V2-data) · [V1](https://github.com/amitkumariitmadras/dinov3-comma2k19/tree/main)

See [measured results and limitations](MODEL.md), [per-recording metrics](benchmark/scores.json), and [recording IDs and clips](benchmark/manifest.json).

![V2 comparison](benchmark/comparison.png)

## Design and evaluation

For each anchor, decode the original camera frames at indices -10, -2, -1 and 0. Absolute capture times are stored. Resize to 320 × 160, normalize the RGB channels and run the converted DINOv3 ViT-B/16 LVD encoder on the L40S using BF16 autocast. Cache the CLS vector and two average-pooled road regions from the final token grid before the last normalization. The transformer blocks stay frozen. Fine-tune a normalization layer initialized from the encoder and train the forecasting heads. The single-frame arm sees only the latest frame. The temporal arm combines attention pooling across frames with the signed change from first to last.

The motion pathway uses velocity over the most recent 0.1 seconds and changes in velocity at six time scales. A neural correction multiplied by half the squared horizon adjusts the extrapolated path. The output has shape [8,2] in metres, forward and left. Each learned arm averages three validation-selected predictors with seeds 42, 43 and 44. Train 22 epochs using AdamW, batch size 1,024, initial LR 0.001 and two LR reductions. ADE is mean Euclidean error over windows and waypoints. FDE uses the four-second endpoint. Macro ADE weights each recording equally.

| Split | Windows | Recordings |
|---|---:|---:|
| Train | 30,105 | 52 |
| Validation | 182 | 3 |
| Reused V1 test | 182 | 4 |
| Fresh test | 1,512 | 4 |

Training windows use a one-second stride in chunks 1 and 2 and a half-second stride in chunk 3. The seven original validation and test recordings contribute only the exact V1 anchors. Their timestamps and XY values were checked against V1. Additional test IDs were reserved by sorting chunk 3 recording hashes after excluding V1 IDs and taking the first fifth (at least four). Splits share no recording IDs. Motion filtering and orientation checks discard some segments. The pilot used chunk 1 with a different batch size and schedule. Its test results were observed before the final run. Treat the new recordings as the stronger check. Overlap between windows and geography limits what can be inferred. This is an offline experiment with pose-derived inputs, unsuitable for vehicle control.

## Reproduce with the released data

Use a fresh working directory for data and Python 3.12. Run commands from this source directory. In the V2 branch the root files are V1 and the V2 code lives in the v2 subdirectory.

```bash
export V="$HOME/dino-v2-run" O="$HOME/dino-v2-inputs"
mkdir -p "$V/logs" "$O"
uv venv --python 3.12 "$V/venv"
source "$V/venv/bin/activate"
uv pip install --index https://download.pytorch.org/whl/cu124 torch==2.6.0 torchvision==0.21.0
uv pip install -r requirements.txt
hf auth login
hf download amitkumariitm/DINOv3-Comma2k19-Temporal-V2 --local-dir "$V/model"
hf download amitkumariitm/DINOv3-Comma2k19-Temporal-V2-data --repo-type dataset --local-dir "$V/dataset"
python evaluate.py "$V/model" "$V/dataset"
```

Evaluation above uses only the released features and checkpoints. For retraining or image inference supply the [official Meta weights](https://github.com/facebookresearch/dinov3). Use the actual checkpoint path.

```bash
python import_meta.py /path/to/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth "$O/base"
python restore.py "$V/dataset"
export EXP=reproduction
# Inside one L40S allocation
python train.py
```

To use the Slurm entry point set PYTHON to the training interpreter and TRAIN=1. gpu.sbatch skips cached features. Set account, partition and GPU options according to your cluster. Scores can vary slightly across GPU and software versions.

## Rebuild from raw video instead

Use a new V directory without restored features. Set HF_HOME to a persistent Hugging Face cache and place the unzipped V1 data folder at "$O/data". Use the Meta checkpoint command above. The V1 validation and test Parquet files provide the anchor timestamps. The separate video environment avoids dependency changes to training.

```bash
export HF_HOME="$V/hf"
python download.py
uv venv --python 3.12 "$V/prep"
uv pip install --python "$V/prep/bin/python" -r requirements-prep.txt
OPENBLAS_NUM_THREADS=1 "$V/prep/bin/python" raw.py 1 2 3
export EXP=final
# In one GPU allocation
python extract.py
python train.py
python infer.py "$V/final" "$O/base" "$(find "$V/parts" -name '*.npz' | head -1)"
```

The feature cache holds float32 vectors derived from BF16 inference. Using a different backbone or preprocessing requires a fresh cache. For an independent private release review the repository names in publish.py, package.py and report.py. finish.sh builds the cards and runs CPU checks. publish.py refuses to replace existing repositories and verifies all files by SHA-256 after downloading pinned revisions.
