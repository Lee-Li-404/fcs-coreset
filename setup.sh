#!/usr/bin/env bash
# One-click setup: install dependencies, download CIFAR-10, self-test, train the 60-epoch proxy,
# write the λ grid. Extra arguments go to pipeline.py, e.g.  ./setup.sh --work-dir /data/work
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
if ! "$PY" -c "import torch" 2>/dev/null; then
  echo "PyTorch not found. Install it first (CUDA build: https://pytorch.org/get-started/locally/)."
  exit 1
fi
"$PY" -m pip install -q -r requirements.txt
"$PY" pipeline.py setup "$@"
"$PY" pipeline.py list "$@"
echo
echo "Setup done. Next:"
echo "  $PY pipeline.py run main mid      # some groups"
echo "  $PY pipeline.py run all           # everything"
echo "  $PY pipeline.py resume            # continue after an interruption"
