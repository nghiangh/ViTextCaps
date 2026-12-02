#!/usr/bin/env bash
set -e

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD/../ViVQAv2${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

mode=${1:-train}
if (( $# )); then
  shift
fi
exec python -u train_sal_captioner.py "$mode" --device cuda --metrics-package evaluation "$@"
