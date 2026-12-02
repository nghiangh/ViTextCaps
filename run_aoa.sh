#!/usr/bin/env bash
set -e

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD/../ViVQAv2${PYTHONPATH:+:$PYTHONPATH}"

mode=${1:-train}
if (( $# )); then
  shift
fi

common=(--data-dir dataset --output runs/aoa_vinvl --device cuda --metrics-package evaluation --workers 2)
case "$mode" in
  train)
    exec python -u train_aoa.py train "${common[@]}" "$@"
    ;;
  evaluate)
    exec python -u train_aoa.py evaluate "${common[@]}" \
      --checkpoint runs/aoa_vinvl/best.pt --split test "$@"
    ;;
  *)
    printf 'Usage: %s [train|evaluate] [options]\n' "$0" >&2
    exit 2
    ;;
esac
