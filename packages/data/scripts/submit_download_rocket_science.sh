#!/bin/bash
# Download one split of the public Rocket Science release (kyutai/rocket-science) into <local_dir>/<split> as CPU jobs,
# one per shard-name prefix so several downloads run in parallel. Needs an HF token with
# access to the (gated) dataset in the submitting environment. Resumable: re-running skips
# files already present.
#
#   ./submit_download_rocket_science.sh <split> <local_dir> [prefix ...]
#   e.g. ./submit_download_rocket_science.sh train $DATA_ROOT/rocket_science_v1/hf dataset_00 dataset_01 dataset_02
#
# Prints the submitted job ids, space-separated, on the last line.

set -euo pipefail
ROCKET_SCIENCE_REPO=${ROCKET_SCIENCE_REPO:-kyutai/rocket-science}

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <split> <local_dir> [prefix ...]"
    exit 1
fi
SPLIT="$1"
LOCAL_DIR="$2"
shift 2
PREFIXES=("$@")
if [ "${#PREFIXES[@]}" -eq 0 ]; then
    PREFIXES=("dataset_")
fi

LOG_DIR="$LOCAL_DIR/logs"
mkdir -p "$LOG_DIR"
HF_CLI="$(readlink -f "$(which huggingface-cli)")"

JOB_IDS=()
for prefix in "${PREFIXES[@]}"; do
    JOB_ID=$(sbatch --parsable \
        --partition=${PARTITION:-gpu} --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G --gres=gpu:0 \
        --time=24:00:00 --job-name="hf_download_${SPLIT}_${prefix}" \
        --output="$LOG_DIR/download_${SPLIT}_${prefix}_%j.out" \
        --wrap "$HF_CLI download '$ROCKET_SCIENCE_REPO' --repo-type dataset \
          --include '$SPLIT/index.json' '$SPLIT/${prefix}*' --local-dir '$LOCAL_DIR'")
    JOB_IDS+=("$JOB_ID")
done
echo "Submitted download jobs (logs: $LOG_DIR):"
echo "${JOB_IDS[*]}"
