#!/bin/bash
#SBATCH --job-name=vzd_gen
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=200
#SBATCH --mem=400G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/gen-%A_%a.out
# CPU-only paired-data generation. Array task k of K takes episode indices start + k + j*K (--offset/--stride).
# An episode is complete iff its meta.json exists, so a requeue resumes. No GPUs, no ports.
# Usage (Slurm needs logs/ to exist): mkdir -p logs && sbatch --array=0-(K-1) generate.sbatch <gen out dir> <start> <n> [extra generate args]
OUT=$1; START=$2; N=$3; shift 3
K=${SLURM_ARRAY_TASK_COUNT:-1}; k=${SLURM_ARRAY_TASK_ID:-0}
cd ${VIZDOOM_REPO:-$SLURM_SUBMIT_DIR}
export OMP_NUM_THREADS=1 TMPDIR=/tmp
srun --ntasks-per-node=1 .venv-sf/bin/python -m ego.generate --out "$OUT" --start "$START" --n "$N" \
  --offset "$k" --stride "$K" --procs "${SLURM_CPUS_PER_TASK:-64}" "$@"
