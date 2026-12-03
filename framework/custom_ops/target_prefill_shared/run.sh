#!/usr/bin/env bash
set -eo pipefail
experiment_dir=$(cd "$(dirname "$0")" && pwd -P)
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'Usage: bash run.sh --from-run target-prefill512-RUN [--resume prefill-weights-RUN]'
    exit 0
fi
run_prefix=prefill-weights
source "$experiment_dir/../draft_w8_e2e/launch_env.sh"
exec "$DFLASH_PYTHON" -B -u "$experiment_dir/run.py" "$@"
