#!/bin/bash
#SBATCH --job-name=dino-v2
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=02:30:00
#SBATCH --gres=gpu:1
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
"${PYTHON:-$O/venv/bin/python}" extract.py
if [[ "${TRAIN:-0}" == 1 ]]; then "${PYTHON:-$O/venv/bin/python}" train.py; fi
