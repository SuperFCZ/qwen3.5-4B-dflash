#!/usr/bin/env bash
set -eo pipefail
experiment_dir=$(cd "$(dirname "$0")" && pwd -P)
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'Usage: bash rerank.sh --from-run draft-head-int8-RUN [--resume draft-head-top8-RUN]'
    exit 0
fi
run_prefix=draft-head-top8
source "$experiment_dir/../draft_w8_e2e/launch_env.sh"
exec "$DFLASH_PYTHON" -B -u "$experiment_dir/rerank_experiment.py" "$@"
