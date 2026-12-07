#!/bin/bash
# Usage: srun --ntasks-per-node=1 ./with_nvme.sh <command> [args...]
# A per-job node-local scratch dir ($NVME), created and removed inside the srun step.
NVME=${SCRATCH:-/tmp}/$USER/$SLURM_JOB_ID
mkdir -p "$NVME"
export NVME
cleanup() { [ -n "$PID" ] && kill "$PID" 2>/dev/null; wait 2>/dev/null; rm -rf "$NVME"; }
trap cleanup EXIT TERM INT
"$@" &
PID=$!
wait "$PID"
