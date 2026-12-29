#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=3
"$P" inference.py "$R/release/model" "$R/parts/$("$P" -c 'import sys,json;print(json.load(open(sys.argv[1]))["clip"])' "$R/release/model/example.json").npz"
