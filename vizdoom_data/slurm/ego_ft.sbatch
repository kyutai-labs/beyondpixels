#!/bin/bash
#SBATCH --job-name=vzd_ego_ft320
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=224
#SBATCH --mem=480G
#SBATCH --time=4:00:00
# Submit with: mkdir -p logs && sbatch slurm/ego_ft.sbatch (Slurm needs logs/ to exist).
#SBATCH --output=logs/ego_ft320_slurm-%j.out
cd ${VIZDOOM_REPO:-$SLURM_SUBMIT_DIR}/slurm
srun --ntasks-per-node=1 ./with_nvme.sh ./ego_ft_runs.sh
