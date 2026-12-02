#!/usr/bin/env bash
set -e

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD/../ViVQAv2${PYTHONPATH:+:$PYTHONPATH}"

mode=${1:-train}
if (( $# )); then
  shift
fi

common=(--data-dir dataset --output runs/mmasr_vinvl_swintextspotter --device cuda --metrics-package evaluation --workers 2)
case "$mode" in
  train)
    exec python -u train_mmasr.py train "${common[@]}" "$@"
    ;;
  evaluate)
    exec python -u train_mmasr.py evaluate "${common[@]}" \
      --checkpoint runs/mmasr_vinvl_swintextspotter/best.pt --split test "$@"
    ;;
  *)
    printf 'Usage: %s [train|evaluate] [options]\n' "$0" >&2
    exit 2
    ;;
esac
