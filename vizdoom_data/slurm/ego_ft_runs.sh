#!/bin/bash
# Fine-tune ego policies at the dataset's 320x240 render (the 160x120-trained policies lose ~3x hits when
# the same frames come from a 320x240 render). Each run starts from a copy of a source checkpoint and
# resumes (SF restart_behavior=resume) with --ego_render_res=320x240. Called once per node via with_nvme.sh.
set -u
REPO=${VIZDOOM_REPO:-$SLURM_SUBMIT_DIR}
SRC=${EGO_ROOT:-ego_policies}/ego_sf2/train_dir
OUT=${EGO_OUT:-${EGO_ROOT:-ego_policies}/ego_ft320}
SECS=${EGO_SECS:-10800}
RUNS_ALL=(  # name  source_run  milestone_index(-1 = last)  seed  shaping  maps
  "f0_default_late   r0_all_default   -1 10 default    all"
  "f2_aggr_late      r2_all_aggr      -1 12 aggressive all"
  "f2_aggr_mid       r2_all_aggr      24 22 aggressive all"
  "f3_survivor_late  r3_all_survivor  -1 13 survivor   all"
  "f4_s1_late        r4_s1_default    -1 14 default    s1"
  "f5_s2_late        r5_s2_default    -1 15 default    s2"
  "f6_explorer_late  r6_all_explorer  -1 16 explorer   all"
  "f0_default_early  r0_all_default    8 20 default    all"
  "f2_aggr_early     r2_all_aggr       8 23 aggressive all"
  "f2_aggr_m48       r2_all_aggr      48 24 aggressive all"
  "f6_explorer_mid   r6_all_explorer  32 26 explorer   all"
  "f2_aggr_late_b    r2_all_aggr      -1 32 aggressive all"
)
# EGO_ONLY: space-separated run names to (re)start, default all
RUNS=()
for r in "${RUNS_ALL[@]}"; do n=${r%% *}; if [ -z "${EGO_ONLY:-}" ] || [[ " $EGO_ONLY " == *" $n "* ]]; then RUNS+=("$r"); fi; done
mkdir -p "$OUT/logs" "$OUT/train_dir"
CPUL=($(python3 -c "import os; print(*sorted(os.sched_getaffinity(0)))"))
PER=$((${#CPUL[@]} / ${#RUNS[@]}))
pids=()
for i in "${!RUNS[@]}"; do
  read -r NAME SRUN MS SEED SHAPING MAPS <<< "${RUNS[$i]}"
  D=$OUT/train_dir/$NAME
  if [ ! -d "$D/checkpoint_p0" ]; then
    mkdir -p "$D/checkpoint_p0"
    cp "$SRC/$SRUN/config.json" "$D/config.json"
    if [ "$MS" = "-1" ]; then CK=$(ls $SRC/$SRUN/checkpoint_p0/checkpoint_*.pth | tail -1); else CK=$(ls $SRC/$SRUN/checkpoint_p0/milestones/*.pth | sed -n "$((MS + 1))p"); fi
    cp "$CK" "$D/checkpoint_p0/"
    python3 -c "import json,sys; p='$D/config.json'; c=json.load(open(p)); c['experiment']='$NAME'; c['ego_render_res']='320x240'; json.dump(c,open(p,'w'),indent=2)"
    echo "$CK" > "$D/SOURCE_CHECKPOINT"
  fi
  RUNDIR=$NVME/$NAME; mkdir -p "$RUNDIR/tmp"
  CPUS=$(IFS=,; echo "${CPUL[*]:$((i * PER)):$PER}")
  ( cd "$RUNDIR" && export CUDA_VISIBLE_DEVICES=$i TMPDIR=$RUNDIR/tmp OMP_NUM_THREADS=1 PYTHONPATH=$REPO && \
    exec taskset -c "$CPUS" $REPO/.venv-sf/bin/python -m ego.train_ego \
      --experiment="$NAME" --train_dir="$OUT/train_dir" --seed="$SEED" --restart_behavior=resume \
      --ego_maps="$MAPS" --ego_shaping="$SHAPING" --ego_bots_min=4 --ego_bots_max=8 --ego_render_res=320x240 \
      --num_workers=24 --num_envs_per_worker=8 --batch_size=2048 \
      --train_for_seconds="$SECS" --save_milestones_sec=1800 --keep_checkpoints=3 --device=gpu ) >> "$OUT/logs/${NAME}.log" 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"
