#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --output=logs/%x-%A_%a.out
# Policy training in imagination: one node runs 8 train.py processes, one per GPU. Array task k
# takes lines 8k..8k+7 of the runs file ("task width seed checkpoint out" per line). Each process
# leaves after --max-wall-hours with its state saved; resubmitting the same array resumes it.
# Memory: the node's default, or sbatch --mem=... / SBATCH_MEM_PER_NODE.
# Usage (from scripts/vizdoom_rl; Slurm needs logs/ to exist):
#   mkdir -p logs && sbatch -p $PARTITION --time=2:00:00 --array=0-N rl_node.sbatch <runs file> <wall hours> [train args]
RUNS=$1; WALL=$2; shift 2
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"  # submit from scripts/vizdoom_rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR_RL=/tmp
k=${SLURM_ARRAY_TASK_ID:-0}
mapfile -t L < <(sed -n "$((8*k+1)),$((8*k+8))p" "$RUNS")
for g in "${!L[@]}"; do
  read -r task width seed ckpt out <<< "${L[$g]}"
  mkdir -p "$out"
  CUDA_VISIBLE_DEVICES=$g TRITON_CACHE_DIR=/tmp/triton_${USER}_$g ./run_gpu.sh train.py --task "$task" --checkpoint "$ckpt" \
      --seed "$seed" --max-wall-hours "$WALL" --out "$out" "$@" >> "$out/stdout.log" 2>&1 &
done
wait
