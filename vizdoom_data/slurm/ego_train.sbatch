#!/bin/bash
#SBATCH --job-name=vizdoom_ego_sf2
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=224
#SBATCH --mem=480G
#SBATCH --time=2-00:00:00
# Submit with: mkdir -p logs && sbatch slurm/ego_train.sbatch (Slurm needs logs/ to exist).
#SBATCH --output=logs/ego_sf2_slurm-%j.out
# 8 independent SF2 APPO trainings, 1 GPU + 28 CPUs each. Resubmitting the same script resumes every run
# from its latest checkpoint (SF restart_behavior=resume). No ports: env is a 1-player host + engine bots.
cd ${VIZDOOM_REPO:-$SLURM_SUBMIT_DIR}/slurm
srun --ntasks-per-node=1 ./with_nvme.sh ./ego_runs.sh
