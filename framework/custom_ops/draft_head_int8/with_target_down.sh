#!/usr/bin/env bash
set -eo pipefail
experiment_dir=$(cd "$(dirname "$0")" && pwd -P)
if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    echo 'Usage: bash with_target_down.sh [--heads-run draft-head-datasets-RUN] [--down-run target-down-RUN]'
    exit 0
fi
run_prefix=draft-head-down
source "$experiment_dir/../draft_w8_e2e/launch_env.sh"
exec "$DFLASH_PYTHON" -B -u "$experiment_dir/with_target_down.py" "$@"
