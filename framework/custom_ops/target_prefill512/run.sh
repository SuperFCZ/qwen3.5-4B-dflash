#!/usr/bin/env bash
set -eo pipefail
exp_home=$(cd "$(dirname "$0")" && pwd -P)
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'Usage: bash run.sh --from-run target-prefill256-RUN [--resume target-prefill512-RUN] [--split-gate]'
    exit 0
fi
run_prefix=target-prefill512
source "$exp_home/../draft_w8_e2e/launch_env.sh"
exec "$DFLASH_PYTHON" -B -u "$exp_home/../target_prefill256/run.py" "$@" --rows 512
