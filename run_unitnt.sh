#!/usr/bin/env bash
set -e

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD/../ViVQAv2${PYTHONPATH:+:$PYTHONPATH}"

mode=${1:-train}
if (( $# )); then
  shift
fi

common=(--data-dir dataset --output runs/unitnt_vinvl_swintextspotter --device cuda --metrics-package evaluation --workers 2)
case "$mode" in
  train)
    exec python -u train_unitnt.py train "${common[@]}" "$@"
    ;;
  evaluate)
    exec python -u train_unitnt.py evaluate "${common[@]}" \
      --checkpoint runs/unitnt_vinvl_swintextspotter/best.pt --split test "$@"
    ;;
  *)
    printf 'Usage: %s [train|evaluate] [options]\n' "$0" >&2
    exit 2
    ;;
esac
