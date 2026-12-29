# V3 · End-to-end DINOv3 trajectory prediction

[Model and results](MODEL.md) · [Private full weights](https://huggingface.co/amitkumariitm/DINOv3-Comma2k19-Temporal-V3) · [Private decoded RGB dataset](https://huggingface.co/datasets/amitkumariitm/DINOv3-Comma2k19-Temporal-V3-data) · [V2](../v2/README.md)

## Architecture and training

Eight front-camera frames are sampled every five video frames through the anchor. At nominal 20 Hz this covers 1.75 seconds. Decode the source video, resize to 192 × 96, keep the middle 64 rows and use ImageNet normalization. This lower spatial resolution and sharing frame encodings across overlapping windows keep full gradient computation manageable on one L40S. Each training batch encodes each unique frame once with gradients enabled. Validation uses separate recording IDs.

The full ViT-B/16, temporal attention and trajectory head are trainable. CLS and spatially pooled road features feed a learned temporal average, the current frame embedding and the change from the oldest frame. Motion inputs include finite differences from 20 past XY points. The network predicts an acceleration correction to the velocity estimated over the latest tenth of a second. All poses use metres forward and left in the current camera coordinate system. Prediction horizons are 0.5, 1, …, 4 seconds. Training minimizes mean Euclidean trajectory error.

A motion-only network is trained for 30 epochs with validation selection. It initializes the motion pathway for two warm-up epochs on chunks 1–3. A separate motion-only control is fit on the expanded data. Full training continues from the best warm-up model for three epochs on chunks 1–5 with a new AdamW optimizer. Backbone learning rates start at 4e-6 then 2e-6 for the two stages. Other initial rates are 4e-5 for the motion pathway and 4e-4 for the visual head. Rates decay by 0.55 each epoch within a stage. We clip gradients to norm 1, use BF16 autocast and seed 42. Checkpoint selection uses minimum validation ADE. The first batch of each epoch must have nonzero gradients in the patch projection, all 12 transformer blocks, final norm and fusion head. The code also verifies actual query matrix changes in every block. See benchmark/grad-*.json.

## Interpreting the comparisons

The test and fresh splits are the exact legacy V1 and V2 anchors. The V3 challenge split holds out the first fifth (at least four) of the sorted hashed recording IDs unique to chunk 5 before quality filtering. Both versions use the same targets and anchor timestamps. V2 is its original three-seed ensemble with the four original 320 × 160 input frames reconstructed from source. V3 uses one seed. The two architectures, camera timing, resolution and training sets differ. Consequently their score difference does not isolate the effect of longer sequences.

In benchmark/scores.json, full uses eight frames, short restricts the same weights to the most recent four, and last repeats the current frame. These are inference ablations. Motion is a separately trained network without camera input. Macro ADE weights recordings equally. Other metrics weight windows equally. Each by_recording pair is [ADE, FDE] in metres. Repeated highway locations, overlapping windows, motion filtering and offline camera pose estimates limit generalization. No vehicle deployment or closed-loop validation.

## Replay the released weights

From this directory on Linux with Python 3.12, uv and a CUDA 12.4 compatible driver, use new absolute paths. Keep model files outside the Git checkout.

```bash
export R="$HOME/dino-v3-replay"
mkdir -p "$R"
uv venv --python 3.12 "$R/venv"
export P="$R/venv/bin/python"
uv pip install --python "$P" --index https://download.pytorch.org/whl/cu124 torch==2.6.0 torchvision==0.21.0
uv pip install --python "$P" -r requirements.txt
"$R/venv/bin/hf" auth login
"$R/venv/bin/hf" download amitkumariitm/DINOv3-Comma2k19-Temporal-V3 --local-dir "$R/release/model"
"$R/venv/bin/hf" download amitkumariitm/DINOv3-Comma2k19-Temporal-V3-data --repo-type dataset --local-dir "$R/release/dataset"
"$P" archive.py unpack "$R/release/dataset" "$R"
bash verify.sh
# Within a single GPU allocation
"$P" eval.py "$R/release/model" "$R"
```

For custom inference call inference.load(folder, device) and inference.predict(model, images, history). Use uint8 RGB [batch,8,64,192,3] and float32 [batch,20,2] respectively. The included CPU example uses FP32. Expect small numerical differences across hardware.

## Retrain

Set O to the directory containing the converted Meta base model in base/. Set V to the V2 directory with features/ and final/ for a raw rebuild or V2 evaluation. Set V2_CODE to the absolute v2 directory in this repository. The original Meta file is available under its own agreement. Create base/ using import_meta.py if necessary.

```bash
export O="$HOME/dino-v3-inputs"
export V="$HOME/dino-v2-run"
export V2_CODE="$(cd ../v2 && pwd)"
export HF_HOME="$R/hf"
mkdir -p "$O" "$R/logs"
"$P" import_meta.py /path/to/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth "$O/base"
```

With the released clips already unpacked, reconstruct the warm-up subset using the chunk key lists from benchmark/. This route needs no V2 checkpoint or video downloads.

```bash
cp benchmark/chunk{1,2,3,4,5}.json "$R/"
# Set your cluster account, partition and GPU request before submitting
W=$(STAGE=warmup sbatch --parsable --output="$R/logs/gpu-%j.log" job.sbatch)
STAGE=train sbatch --dependency=afterok:${W%%;*} --output="$R/logs/gpu-%j.log" job.sbatch
```

For a rebuild from source instead, use a new R, an existing training interpreter P, a V2 feature cache (see v2/restore.py) and V2 heads in "$V/final". The video decoder has a separate Python environment. Budget space for the five source archives, clips, model and intermediate files. Run these steps before submitting the two training stages.

```bash
mkdir -p "$R/parts" "$R/logs"
uv venv --python 3.12 "$R/prep"
export PREP="$R/prep/bin/python"
uv pip install --python "$PREP" -r requirements-prep.txt
export OPENBLAS_NUM_THREADS=1
"$P" download.py
"$PREP" prepare.py 1 2 3 4 5
"$P" manifest.py
"$PREP" reference.py prepare
sbatch --output="$R/logs/reference-%j.log" compare.sbatch
```

The source converter checks legacy anchor times, histories and targets against V2. The original data license and Meta agreement are included. Keep the footage private. The publication scripts target separate private V3 repositories, refuse to replace unrelated repos and verify SHA-256 digests on fresh downloads. Review destination IDs before reuse.
