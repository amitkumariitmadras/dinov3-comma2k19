#!/usr/bin/env bash
set -euo pipefail
umask 077
py="${PYTHON:-$O/venv/bin/python}"
export OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
"$py" report.py
"$py" package.py
"$py" evaluate.py "$V/release/model" "$V/release/dataset"
