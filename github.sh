#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${GH_OWNER:?Set GH_OWNER to your GitHub username}"
[[ "$(gh api user --jq .login)" = "$GH_OWNER" ]] || { echo "Check gh auth status"; exit 1; }
[[ ! -e .git ]] || { echo "Use a fresh unpacked copy for first publication"; exit 1; }
git init -b main
git add .gitignore README.md LICENSE-DINOv3.md LICENSE-comma2k19 requirements.txt import_meta.py prepare.py drive.py release.py baseline.py velocity.json run.sh train.sbatch github.sh
git diff --cached --stat
if git grep --cached -nE 'hf_[a-zA-Z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|BEGIN [A-Z ]*PRIVATE KEY' -- >/dev/null; then
  echo 'Possible secret. Stopping.'; exit 1
fi
git commit -m "Benchmark DINOv3 for four-second trajectories on comma2k19"
gh repo create "$GH_OWNER/dinov3-comma2k19" --private --source=. --remote=origin --push
test "$(git rev-parse HEAD)" = "$(git ls-remote origin refs/heads/main | cut -f1)"
gh repo view --json url,visibility
