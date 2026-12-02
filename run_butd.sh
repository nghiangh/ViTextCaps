#!/usr/bin/env bash
set -e

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD/../ViVQAv2${PYTHONPATH:+:$PYTHONPATH}"

python3 -u train_butd.py evaluate \
  --data-dir dataset \
  --feature-dir dataset/vinvl \
  --output runs/butd_vinvl \
  --device cuda \
  --metrics-package evaluation \
  --eval-batch-size 128 \
  --checkpoint runs/butd_vinvl/best.pt \
  --split test \
  "$@"
