#!/bin/bash
# Per-run progress of the ego trainings: last FPS line, avg reward, latest checkpoint, milestone count.
OUT=${EGO_OUT:-${EGO_ROOT:-ego_policies}/ego_sf2}
squeue -u "$USER" -n vizdoom_ego_sf2 -o "%i %T %M %N" 2>/dev/null
for f in "$OUT"/logs/r*.log; do
  r=$(basename "$f" .log)
  fps=$(grep "Fps is" "$f" | tail -1 | sed -E 's/.*300 sec: ([0-9.]+)\).*Total num frames: ([0-9]+).*/fps300=\1 frames=\2/')
  rew=$(grep "Avg episode reward" "$f" | tail -1 | sed -E "s/.*\(0, '([-0-9.]+)'.*/reward=\1/")
  ck=$(ls "$OUT/train_dir/$r/checkpoint_p0/" 2>/dev/null | grep checkpoint_ | tail -1)
  ms=$(ls "$OUT/train_dir/$r/checkpoint_p0/milestones" 2>/dev/null | wc -l)
  echo "$r $fps $rew latest=$ck milestones=$ms"
done
