#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export RUN="${RUN:-$HOME/amit/dino-l40s-01}"
export PATH="$HOME/.local/bin:$PATH" HF_HOME="$RUN/hf" HF_HUB_DOWNLOAD_TIMEOUT=180
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$RUN/logs"
py="$RUN/venv/bin/python"
case "${1:-}" in
 setup)
    test -x "$py" || uv venv --python 3.12 "$RUN/venv"
    uv pip install --python "$py" --index https://download.pytorch.org/whl/cu124 torch==2.6.0 torchvision==0.21.0
    uv pip install --python "$py" -r requirements.txt
    uv pip check --python "$py"
    "$py" -c 'import drive,torch; print(torch.__version__)' ;;
 login) "$py" -c 'from huggingface_hub import login; login(add_to_git_credential=False)' ;;
 prepare) "$py" prepare.py ;;
 smoke|train|all)
    export HF_HUB_OFFLINE=1
    if [[ "$1" != train ]]; then "$py" drive.py smoke; fi
    if [[ "$1" != smoke ]]; then "$py" drive.py train; fi ;;
 infer) "$py" drive.py infer "$RUN/model" "$RUN/data" ;;
 upload|verify) "$py" release.py "$1" ;;
 *) echo 'setup | login | prepare | smoke | train | all | infer | upload | verify'; exit 2 ;;
esac
