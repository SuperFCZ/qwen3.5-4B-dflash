#!/usr/bin/env bash
set -eo pipefail
experiment_dir=$(cd "$(dirname "$0")" && pwd -P)
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'Usage: bash run.sh --from-run prefill-four-RUN [--snapshot-run draft-call-gap-RUN] [--resume draft-head-int8-RUN]'
    exit 0
fi
run_prefix=draft-head-int8
source "$experiment_dir/../draft_w8_e2e/launch_env.sh"
exec "$DFLASH_PYTHON" -B -u "$experiment_dir/experiment_head.py" "$@"
