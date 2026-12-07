#!/bin/bash
#SBATCH --job-name=vizdoom_ego_survey
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=120
#SBATCH --mem=240G
#SBATCH --time=4:00:00
#SBATCH --requeue
#SBATCH --output=logs/ego_survey_slurm-%j.out
# CPU-only. Ego candidates x 14 maps; results.jsonl is appended per episode, so a requeue resumes.
# Usage (Slurm needs logs/ to exist): mkdir -p logs && sbatch survey.sbatch <out subdir> [extra survey_ego args...]
OUT=${SURVEY_ROOT:-ego_survey}/$1; shift
cd ${VIZDOOM_REPO:-$SLURM_SUBMIT_DIR}
export OMP_NUM_THREADS=1 TMPDIR=/tmp
srun --ntasks-per-node=1 .venv-sf/bin/python -m ego.survey_ego --out "$OUT" --procs 120 "$@"
