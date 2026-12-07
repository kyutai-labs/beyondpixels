#!/bin/bash
# Run a script with the project environment, with scripts/ and this folder on PYTHONPATH.
H=$(cd "$(dirname "$0")" && pwd)
W=$(cd "$H/../.." && pwd)
export TMPDIR=${TMPDIR_RL:-${TMPDIR:-/tmp}}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/tmp/triton_cache_dir_$USER/}
exec pixi run --frozen --manifest-path "$W/pixi.toml" env PYTHONPATH="$W/scripts:$H" \
    uv run --project "$W" --no-sync --frozen python "$@"
