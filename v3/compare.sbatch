#!/bin/bash
#SBATCH --job-name=v2-check
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3
"$P" reference.py score
