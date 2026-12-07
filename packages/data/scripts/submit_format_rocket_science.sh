#!/bin/bash
# Convert one split of the public Rocket Science release (format_rocket_science_to_webdataset.py)
# as a CPU array: task k owns every N-th release shard. Idempotent - existing output shards
# are skipped, so a requeue resumes.
#
#   [CPUS=36] [TIME=12:00:00] [DEPENDENCY=afterok:<jobid>] \
#     ./submit_format_rocket_science.sh <input_dir> <output_dir> <n_tasks>
#   e.g. ./submit_format_rocket_science.sh $DATA_ROOT/rocket_science_v1/hf/test $DATA_ROOT/rocket_science_v1/test 11
#
# The shard list is taken at task start, so with DEPENDENCY on the download jobs the array
# can be queued before the data is there. Afterwards: combine_indices.py on the output dir.

set -euo pipefail

if [ "$#" -ne 3 ]; then
    echo "Usage: $0 <input_dir> <output_dir> <n_tasks>"
    exit 1
fi
IN="$1"
OUT="$2"
N_TASKS="$3"

REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
FFMPEG_DIR="$(dirname "$(readlink -f "$(which ffmpeg)")")"
LOG_DIR="$OUT/logs"
mkdir -p "$LOG_DIR"
DEP=""
if [ -n "${DEPENDENCY:-}" ]; then
    DEP="--dependency=$DEPENDENCY"
fi

JOB_ID=$(sbatch --parsable $DEP \
    --partition=${PARTITION:-gpu} --array=0-$((N_TASKS - 1)) --nodes=1 --ntasks=1 \
    --cpus-per-task="${CPUS:-36}" --mem=100G --gres=gpu:0 --time="${TIME:-12:00:00}" \
    --job-name=format_rocket_science \
    --output="$LOG_DIR/format_%A_%a.out" --chdir "$REPO" \
    --wrap 'env PATH='"$FFMPEG_DIR"':$PATH TMPDIR=${TMPDIR:-/tmp} \
      uv run --no-sync --frozen python packages/data/scripts/format_rocket_science_to_webdataset.py \
      --input-dir '"$IN"' --output-dir '"$OUT"' --workers $SLURM_CPUS_PER_TASK \
      --shards $(ls '"$IN"'/dataset_*.tar | xargs -n1 basename | awk "NR % '"$N_TASKS"' == $SLURM_ARRAY_TASK_ID")')
echo "Submitted: $JOB_ID (logs: $LOG_DIR)"
