#!/usr/bin/env bash
set -e

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD/../ViVQAv2${PYTHONPATH:+:$PYTHONPATH}"

mode=${1:-train}
if (( $# )); then
  shift
fi

common=(--data-dir dataset --output runs/difnet_vinvl --device cuda --metrics-package evaluation --workers 2)
case "$mode" in
  extract)
    exec python -u extract_difnet_segmentation.py --device cuda "$@"
    ;;
  train)
    exec python -u train_difnet.py train "${common[@]}" "$@"
    ;;
  evaluate)
    exec python -u train_difnet.py evaluate "${common[@]}" \
      --checkpoint runs/difnet_vinvl/best.pt --split test "$@"
    ;;
  *)
    printf 'Usage: %s [extract|train|evaluate] [options]\n' "$0" >&2
    exit 2
    ;;
esac
