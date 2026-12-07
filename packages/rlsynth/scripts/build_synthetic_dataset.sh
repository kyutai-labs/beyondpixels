#!/usr/bin/env bash
# Build one synthetic RoLeSynth dataset, states and actions only: generate -> pack.
#
#   bash packages/rlsynth/scripts/build_synthetic_dataset.sh \
#       --game-profile all_normal --world-profile ground_truth \
#       --games 500 --duration 300 --seed0 1 --jobs 30 --play-overtime --out <dir>
#
# Writes <out>/states/game_*.jsonl.gz (+ one *.sN.actions.jsonl.gz per car), <out>/generation.json
# (what was asked for, the engine generation and commit), and <out>/shards/{part*_NNNN.tar,index.json}
# with the physics members gzipped. The states are gzipped once packed (--keep-states-plain: not).
#
# Generation is parallelised across cores by splitting the seed range into --jobs contiguous
# chunks, one `rlsynth gen` each. That is safe because a run is a pure function of its seed:
# chunking produces exactly the games a single run would have, just faster. Packing is then
# dealt round-robin over --jobs packers (it is the dominant cost of a states-only build).
#
# Stdlib Python only: runs with any python3 >= 3.10, no GPU, no uv environment needed.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG="$(cd "$HERE/.." && pwd)"
REPO="$(cd "$PKG/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"

GAMES=100
DURATION=300
GAME_PROFILE=""
WORLD_PROFILE=""   # empty: let the game profile pick the world it needs
FPS=""
SIM_FPS=""         # empty: the tick rate IS the recording rate
SEED0=1
JOBS="$(( $(nproc) > 2 ? $(nproc) - 2 : 1 ))"
OUT=""
MAX_SHARD_GB=2
PLAY_OVERTIME=0
FORCE=0
GZIP_STATES=1

usage() { sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

# Boolean flags take an OPTIONAL value, because launcheon renders a swept flag as `--flag True`
# while a human types a bare `--flag`.
bool_arg() { case "${1:-}" in True|true|1) echo "1 2" ;; False|false|0) echo "0 2" ;; *) echo "1 1" ;; esac; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --games)          GAMES="$2"; shift 2 ;;
    --duration)       DURATION="$2"; shift 2 ;;
    # The underscore spellings exist because launcheon renders a swept kwarg as `--<key>`.
    --game-profile|--game_profile)   GAME_PROFILE="$2"; shift 2 ;;
    --world-profile|--world_profile) WORLD_PROFILE="$2"; shift 2 ;;
    --fps)            FPS="$2"; shift 2 ;;
    --sim-fps|--sim_fps)             SIM_FPS="$2"; shift 2 ;;
    --seed0)          SEED0="$2"; shift 2 ;;
    --jobs)           JOBS="$2"; shift 2 ;;
    --out)            OUT="$2"; shift 2 ;;
    --max-shard-gb|--max_shard_gb)   MAX_SHARD_GB="$2"; shift 2 ;;
    --play-overtime|--play_overtime) read -r PLAY_OVERTIME n <<< "$(bool_arg "${2:-}")"; shift "$n" ;;
    --force)          read -r FORCE n <<< "$(bool_arg "${2:-}")"; shift "$n" ;;
    --keep-states-plain|--keep_states_plain) GZIP_STATES=0; shift ;;
    -h|--help)        usage 0 ;;
    *) echo "unknown option: $1" >&2; usage 2 ;;
  esac
done
[[ -n "$OUT" && -n "$GAME_PROFILE" ]] || { echo "--out and --game-profile are required" >&2; exit 2; }

STATES="$OUT/states"
SHARDS="$OUT/shards"

# Refuse to add games to a directory that already has some. Filenames are seed-derived, so a
# second run with a different profile would interleave two datasets with no way to tell them
# apart. Nothing is ever deleted here; pick a fresh --out or pass --force.
mkdir -p "$STATES"
existing=$(find "$STATES" -maxdepth 1 -name 'game_*.jsonl' ! -name '*.actions.jsonl' | wc -l)
if [[ "$existing" -gt 0 && "$FORCE" != "1" ]]; then
  echo "!! $STATES already holds $existing trajectories. Use a fresh --out, or --force." >&2
  exit 1
fi

PER=$(( (GAMES + JOBS - 1) / JOBS ))
echo "== generating $GAMES games ($DURATION s each) across $JOBS parallel jobs, $PER per job"
FPS_ARG=(); [[ -n "$FPS" ]] && FPS_ARG=(--fps "$FPS")
SIM_FPS_ARG=(); [[ -n "$SIM_FPS" ]] && SIM_FPS_ARG=(--sim-fps "$SIM_FPS")
# Passed only when asked for: a game profile that uses an ability declares the world it needs.
WORLD_ARG=(); [[ -n "$WORLD_PROFILE" ]] && WORLD_ARG=(--world-profile "$WORLD_PROFILE")
OT_ARG=(); [[ "$PLAY_OVERTIME" == "1" ]] && OT_ARG=(--play-overtime)

pids=()
for (( j=0; j<JOBS; j++ )); do
  start=$(( SEED0 + j * PER ))
  n=$PER
  (( start + n > SEED0 + GAMES )) && n=$(( SEED0 + GAMES - start ))
  (( n <= 0 )) && continue
  "$PYTHON" -m rlsynth gen "$STATES" --game-profile "$GAME_PROFILE" \
      --n "$n" --seed "$start" --duration "$DURATION" \
      "${WORLD_ARG[@]}" "${FPS_ARG[@]}" "${SIM_FPS_ARG[@]}" "${OT_ARG[@]}" \
      > "$STATES/.gen_$j.log" 2>&1 &
  pids+=($!)
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
if [[ "$fail" != "0" ]]; then
  echo "!! at least one generation job failed; see $STATES/.gen_*.log" >&2
  exit 1
fi
n_traj=$(find "$STATES" -maxdepth 1 -name 'game_*.jsonl' ! -name '*.actions.jsonl' | wc -l)
n_act=$(find "$STATES" -maxdepth 1 -name '*.actions.jsonl' | wc -l)
echo "== generated $n_traj trajectories and $n_act action streams in $STATES"

# A self-describing directory: what was asked for, next to what came out. `rlsynth.shards.mix`
# finds a profile's runs by `game_profiles` and orders them by `seed0`.
"$PYTHON" - "$STATES" "$OUT/generation.json" <<PY
import glob, json, sys
states, out = sys.argv[1:]
files = [f for f in sorted(glob.glob(f"{states}/game_*.jsonl")) if ".actions." not in f]
meta = json.loads(open(files[0]).readline())["meta"]
json.dump({
    "games": $GAMES,
    "duration_s": $DURATION,
    "seed0": $SEED0,
    "engine": meta.get("engine", "v6"),
    "world_profile": meta["world_profile"],
    "game_profiles": "$GAME_PROFILE",
    "fps": "${FPS:-20}",
    "sim_fps": "${SIM_FPS:-${FPS:-20}}",
    "generated_at": "$(date -Iseconds)",
    "rlsynth_commit": "$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)",
}, open(out, "w"), indent=2)
PY

echo "== packing $STATES -> $SHARDS (states + actions only, $JOBS parallel packers)"
FPS_ARG=(); [[ -n "$FPS" ]] && FPS_ARG=(--fps "${FPS%.*}")
"$PYTHON" -m rlsynth.shards.pack --states "$STATES" --out "$SHARDS" --workers "$JOBS" \
    --max-shard-gb "$MAX_SHARD_GB" "${FPS_ARG[@]}"
if [[ "$GZIP_STATES" == "1" ]]; then
  # The shards are the dataset; the states are its source, kept for audit and re-packing, ~7x
  # smaller gzipped (`gzip -n`: no name or timestamp, so the bytes depend on the content only).
  echo "== gzipping $STATES"
  find "$STATES" -maxdepth 1 -name 'game_*.jsonl' -print0 | xargs -0 -P "$JOBS" -n 64 gzip -n -6
fi
echo "== done: $SHARDS/index.json"
