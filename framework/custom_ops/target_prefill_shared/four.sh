#!/usr/bin/env bash
set -eo pipefail
experiment_dir=$(cd "$(dirname "$0")" && pwd -P)
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'Usage: bash four.sh --from-run prefill-weights-RUN [--resume prefill-four-RUN]'
    exit 0
fi
run_prefix=prefill-four
source "$experiment_dir/../draft_w8_e2e/launch_env.sh"
exec "$DFLASH_PYTHON" -B -u "$experiment_dir/run.py" "$@" --four-gears
