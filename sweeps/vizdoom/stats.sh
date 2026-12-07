#!/bin/bash
# Doom physical-state statistics of a train split, at delta strides 1 and 2 (the paper uses stride-1
# deltas for the renderer/DSWM, v7, and stride-2 for the 10 fps transition model, v8_10fps).
# CPU only: one srun with N parallel `partial`s, then `combine`.
#   cd <repo> && sbatch -p $PARTITION -c 64 --mem=128G -t 2:00:00 sweeps/vizdoom/stats.sh <split dir> <out prefix>
set -eu
W=$(pwd)
# pixi provides the ffmpeg libraries torchcodec loads (imported by the data package)
PY="pixi run --frozen uv run --no-sync --frozen python"
S=$W/packages/physical_world_model/scripts/compute_physical_state_stats.py
SPLIT=$1; OUT=$2
cd $W
for stride in 1 2; do
  P=${OUT}_partials_s$stride; mkdir -p $P
  ls $SPLIT | grep '\.tar$' | xargs -P ${SLURM_CPUS_PER_TASK:-16} -I{} $PY $S partial --schema vizdoom_v1 \
      --stride $stride --dataset-dir $SPLIT --output-dir $P --shard {} > ${OUT}_s$stride.log 2>&1
  $PY $S combine --schema vizdoom_v1 --output-dir $P --output ${OUT}_s$stride.safetensors >> ${OUT}_s$stride.log 2>&1
done
echo done
