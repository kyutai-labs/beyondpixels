#!/bin/bash
# One 8-GPU node of the imagination-RL illustration: up to 8 training runs in parallel, one per
# GPU (CUDA_VISIBLE_DEVICES), each `train.py <args> --seed <seed>`. ARMS is a ';'-separated list
# of "<name>|<seed>|<train.py args>", e.g.
#
#   ITERS=250 ARMS="w256|0|--env wm --width 256;w256|1|--env wm --width 256" \
#     sbatch -p $PARTITION --time=4:00:00 scripts/rl_imagination/run_node.sh
#
# Memory: the node's default, or sbatch --mem=... / SBATCH_MEM_PER_NODE.
# Runs land in $ROOT/runs/<name>/seed<seed>/; an arm whose summary.json exists is skipped.
#SBATCH --job-name=rlimag
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=224
set -u
# The checkout to run (default: where sbatch was called) and the output root (common.ROOT).
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
export RLIMAG_ROOT=${RLIMAG_ROOT:-${LOG_ROOT:-runs}/rl_imagination}
ROOT=$RLIMAG_ROOT
cd "$REPO"
# The node-local scratch dir is created and cleaned inside the node's own srun step. Under
# sbatch, re-launch this script as that step.
if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${RLIMAG_IN_STEP:-}" ]; then
  RLIMAG_IN_STEP=1 exec srun --ntasks-per-node=1 --export=ALL,RLIMAG_IN_STEP=1 bash "$REPO/scripts/rl_imagination/run_node.sh"
fi
NVME=${SCRATCH:-/tmp}/rlimag_${SLURM_JOB_ID:-local}${RLIMAG_TAG:-}  # tag: a second launch in one job
mkdir -p "$NVME"
trap 'kill $(jobs -p) 2>/dev/null; wait; rm -rf "$NVME"' EXIT TERM INT
export TMPDIR=$NVME TRITON_CACHE_DIR=$NVME/triton PYTHONPATH=scripts/rl_imagination:sweeps/paper
export OMP_NUM_THREADS=8
unset $(env | grep -i '^WANDB' | cut -d= -f1)

IFS=';' read -ra LIST <<< "$ARMS"
gpu=${GPU_OFFSET:-0}  # first GPU to use (e.g. a step inside another job's allocation)
for arm in "${LIST[@]}"; do
  IFS='|' read -r name seed rest <<< "$arm"
  out=$ROOT/runs/$name/seed$seed
  if [ -f "$out/summary.json" ]; then echo "skip $name seed$seed (done)"; continue; fi
  mkdir -p "$out"
  iters="--iters ${ITERS:-250}"
  [[ "$rest" == *"--iters"* ]] && iters=""  # an arm's own --iters wins
  dev=$gpu
  # RocketSim-trained arms are CPU-bound: no GPU, so they never contend with a WM arm's timing
  if [[ "$rest" == *"--env rs"* ]]; then dev=""; else gpu=$((gpu + 1)); fi
  if [ -n "$dev" ] && [ "$dev" -ge 8 ]; then echo "too many GPU arms for one 8-GPU node: $name seed $seed skipped" >&2; continue; fi
  echo "GPU '$dev': $name seed $seed -> $out ($rest)"
  CUDA_VISIBLE_DEVICES=$dev pixi run --frozen uv run --no-sync --frozen python \
    scripts/rl_imagination/${TRAINER:-train.py} $rest --seed "$seed" $iters \
    --out "$out" > "$out/train.log" 2>&1 &
done
wait
