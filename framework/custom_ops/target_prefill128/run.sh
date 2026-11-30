#!/usr/bin/env bash
set -eo pipefail
exp_home=$(cd "$(dirname "$0")" && pwd -P)
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'Usage: bash run.sh --from-run target-gate-up-e2e-RUN [--resume target-prefill128-RUN] [--split-gate]'
    exit 0
fi
run_prefix=target-prefill128
source "$exp_home/../draft_w8_e2e/launch_env.sh"
exec "$DFLASH_PYTHON" -B -u "$exp_home/run.py" "$@"
