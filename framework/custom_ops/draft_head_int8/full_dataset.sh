#!/usr/bin/env bash
set -eo pipefail
experiment_dir=$(cd "$(dirname "$0")" && pwd -P)
if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    echo 'Usage: bash full_dataset.sh [--from-run draft-head-top8-RUN] [--dataset-dir DIR] [--model-dir DIR] [--tokenizer-python PYTHON] [--inputs ABSOLUTE_FROZEN_JSON] [--resume draft-head-datasets-RUN]'
    exit 0
fi
# Use the caller's model environment for the tokenizer and the measured gate environment for CANN.
export DFLASH_TOKENIZER_PYTHON="${MODEL_PYTHON:-$(command -v python || command -v python3)}"
export DFLASH_TOKENIZER_LD="${LD_LIBRARY_PATH:-}" DFLASH_TOKENIZER_PATH="${PYTHONPATH:-}"
run_prefix=draft-head-datasets
source "$experiment_dir/../draft_w8_e2e/launch_env.sh"
exec "$DFLASH_PYTHON" -B -u "$experiment_dir/dataset_experiment.py" "$@"
