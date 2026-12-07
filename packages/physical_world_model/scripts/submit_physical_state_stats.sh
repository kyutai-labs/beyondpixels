#!/bin/bash
#
# Submit the physical-state stats computation to Slurm.
#
# Stage 1 (one array task per video shard):
#   ./submit_physical_state_stats.sh partials <dataset_dir> <output_dir>
#   (STRIDE=2 for a 10 fps model: frame-to-frame deltas two native frames apart)
#
# Stage 2 (reduce, optionally chained on the array with --dependency):
#   ./submit_physical_state_stats.sh combine <output_dir> <final_path> [<afterok_jobid>]

set -eo pipefail

STAGE="$1"
shift

REPO_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
PIN=""
if [ -n "${NODELIST:-}" ]; then
    PIN="--nodelist=$NODELIST"
fi
if [ -n "${DEPENDENCY:-}" ]; then
    PIN="$PIN --dependency=afterok:$DEPENDENCY"
fi

case "$STAGE" in
partials)
    if [ "$#" -ne 2 ]; then
        echo "Usage: $0 partials <dataset_dir> <output_dir>"
        exit 1
    fi
    DATASET_DIR="$1"
    OUTPUT_DIR="$2"

    mkdir -p "$OUTPUT_DIR/logs"
    JOB_ID=$(sbatch --parsable $PIN \
        --job-name="physical_state_stats" \
        --output="$OUTPUT_DIR/logs/partial_%a_%A.out" \
        --error="$OUTPUT_DIR/logs/partial_%a_%A.out" \
        --array=0-255%32 \
        --ntasks=1 --cpus-per-task=4 --mem=32G --time=4:00:00 \
        --partition=${PARTITION:-gpu} --gres=gpu:0 \
        --chdir "$REPO_DIR" \
        --wrap "pixi run --frozen uv run --no-sync --frozen python packages/physical_world_model/scripts/compute_physical_state_stats.py partial \
          --dataset-dir '$DATASET_DIR' \
          --output-dir '$OUTPUT_DIR' \
          --stride ${STRIDE:-1} \
          --shard dataset_\$(printf '%02x' \$SLURM_ARRAY_TASK_ID).tar")
    echo "Stats array submitted: $JOB_ID (logs: $OUTPUT_DIR/logs/)"
    echo "Then: $0 combine '$OUTPUT_DIR' <final_path> $JOB_ID"
    ;;

combine)
    if [ "$#" -lt 2 ]; then
        echo "Usage: $0 combine <output_dir> <final_path> [<afterok_jobid>]"
        exit 1
    fi
    OUTPUT_DIR="$1"
    FINAL_PATH="$2"
    DEPENDENCY=""
    if [ "$#" -ge 3 ]; then
        DEPENDENCY="--dependency=afterok:$3"
    fi

    mkdir -p "$OUTPUT_DIR/logs"
    JOB_ID=$(sbatch --parsable $DEPENDENCY \
        --job-name="physical_state_stats_combine" \
        --output="$OUTPUT_DIR/logs/combine_%A.out" \
        --error="$OUTPUT_DIR/logs/combine_%A.out" \
        --ntasks=1 --cpus-per-task=2 --mem=16G --time=0:30:00 \
        --partition=${PARTITION:-gpu} --gres=gpu:0 \
        --chdir "$REPO_DIR" \
        --wrap "pixi run --frozen uv run --no-sync --frozen python packages/physical_world_model/scripts/compute_physical_state_stats.py combine \
          --output-dir '$OUTPUT_DIR' \
          --output '$FINAL_PATH'")
    echo "Combine submitted: $JOB_ID"
    ;;

*)
    echo "Unknown stage '$STAGE' (expected 'partials' or 'combine')"
    exit 1
    ;;
esac
