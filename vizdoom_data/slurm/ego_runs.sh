#!/bin/bash
# Launch the 8 ego trainings (one per GPU) on this node, then wait. Called once per node via with_nvme.sh.
# Diversity: seed x map subset x reward shaping.
set -u
REPO=${VIZDOOM_REPO:-$SLURM_SUBMIT_DIR}
OUT=${EGO_OUT:-${EGO_ROOT:-ego_policies}/ego_sf2}
SECS=${EGO_SECS:-165600}     # 46 h of training, then SF exits cleanly
WORKERS=${EGO_WORKERS:-24}
ENVS=${EGO_ENVS:-8}
RUNS=(
  "r0_all_default   0 all default"
  "r1_all_default   1 all default"
  "r2_all_aggr      2 all aggressive"
  "r3_all_survivor  3 all survivor"
  "r4_s1_default    4 s1  default"
  "r5_s2_default    5 s2  default"
  "r6_all_explorer  6 all explorer"
  "r7_all_frags     7 all frags"
)
mkdir -p "$OUT/logs"
CPUL=($(python3 -c "import os; print(*sorted(os.sched_getaffinity(0)))"))   # CPUs of this allocation
PER=$((${#CPUL[@]} / 8))
pids=()
for i in "${!RUNS[@]}"; do
  read -r NAME SEED MAPS SHAPING <<< "${RUNS[$i]}"
  RUNDIR=$NVME/$NAME; mkdir -p "$RUNDIR/tmp"
  CPUS=$(IFS=,; echo "${CPUL[*]:$((i * PER)):$PER}")
  ( cd "$RUNDIR" && export CUDA_VISIBLE_DEVICES=$i TMPDIR=$RUNDIR/tmp OMP_NUM_THREADS=1 PYTHONPATH=$REPO && \
    exec taskset -c "$CPUS" $REPO/.venv-sf/bin/python -m ego.train_ego \
      --experiment="$NAME" --train_dir="$OUT/train_dir" --seed="$SEED" \
      --ego_maps="$MAPS" --ego_shaping="$SHAPING" --ego_bots_min=4 --ego_bots_max=8 \
      --num_workers="$WORKERS" --num_envs_per_worker="$ENVS" --batch_size=2048 \
      --train_for_seconds="$SECS" --save_milestones_sec=1800 --keep_checkpoints=3 \
      --device="${EGO_DEVICE:-gpu}" ) > "$OUT/logs/${NAME}.log" 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"
