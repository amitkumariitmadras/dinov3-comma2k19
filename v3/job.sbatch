#!/bin/bash
#SBATCH --job-name=dino-v3
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3
"$P" train.py "${STAGE:-train}"
