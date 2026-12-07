#!/bin/bash
# Run a script with the ViZDoom engine venv (+ sample-factory, docs/data.md) and the
# data generator's code (vizdoom_data/) and training.hub (hf: policy refs) on the path.
# Compute nodes only.
H=$(cd "$(dirname "$0")" && pwd)
VD=$(cd "$H/../../vizdoom_data" && pwd)
export PYTHONPATH=$VD:$H:$(cd "$H/../../packages/training/src" && pwd) OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR=${TMPDIR_RL:-${TMPDIR:-/tmp}}
exec "$VD/.venv-sf/bin/python" "$@"
