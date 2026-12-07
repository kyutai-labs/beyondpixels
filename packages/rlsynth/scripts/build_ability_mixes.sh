#!/usr/bin/env bash
# Appendix H.1's mixes: the ability arm's training data and the probe's prompt windows
# (sweeps/paper/rolesynth_data.py, ROLESYNTH_STAGE=ability_mixes).
#
#   bash packages/rlsynth/scripts/build_ability_mixes.sh --zoo2-root <dir with zoo2_lobby/bedlam
#       run dirs> --ability-root <dir with zoo2_{magnet,hover}_duel run dirs> --out <mixes dir>
#
# Writes, under --out (directories of symlinks plus an index; nothing is copied):
#
#   zoo2_abilities/            zoo2_lobby:10 zoo2_bedlam:2 zoo2_magnet_duel:12 zoo2_hover_duel:12
#                              36 seed-jobs, volume-matched to zoo2_only (the control arm's data),
#                              the old pwm_mixes_v3/zoo_abilities recipe on zoo2
#   prompt_zoo2_magnet_duel/   zoo2_magnet_duel:12 alone; test_index.json = the probe's windows
#   prompt_zoo2_hover_duel/    zoo2_hover_duel:12 alone
#
# The held-out 5% is a hash of (source tag, match id) with mix.py's default salt, so a prompt
# mix's test split is exactly the ability matches zoo2_abilities never trains on.
#
# The two roots may be the same directory. mix.py reads one --root, so both are first linked
# into <out>/_sources (one symlink per generation run dir).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$HERE/../src${PYTHONPATH:+:$PYTHONPATH}"

ZOO2_ROOT=""; ABILITY_ROOT=""; OUT=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --zoo2-root|--zoo2_root)       ZOO2_ROOT="$2"; shift 2 ;;
    --ability-root|--ability_root) ABILITY_ROOT="$2"; shift 2 ;;
    --out)    OUT="$2"; shift 2 ;;
    -h|--help) sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$ZOO2_ROOT" && -n "$ABILITY_ROOT" && -n "$OUT" ]] || {
  echo "--zoo2-root, --ability-root and --out are required" >&2; exit 2; }

SOURCES="$OUT/_sources"
mkdir -p "$SOURCES"
for root in "$ZOO2_ROOT" "$ABILITY_ROOT"; do
  for d in "$root"/*/; do
    d="${d%/}"
    [[ -f "$d/shards/index.json" ]] || continue
    ln -sfn "$d" "$SOURCES/$(basename "$d")"
  done
done

mix() {
  local name="$1"; shift
  local profiles=()
  for p in "$@"; do profiles+=(--profile "$p"); done
  "$PYTHON" -m rlsynth.shards.mix --root "$SOURCES" --out "$OUT/$name" --force "${profiles[@]}"
}

mix zoo2_abilities          zoo2_lobby:10 zoo2_bedlam:2 zoo2_magnet_duel:12 zoo2_hover_duel:12
mix prompt_zoo2_magnet_duel zoo2_magnet_duel:12
mix prompt_zoo2_hover_duel  zoo2_hover_duel:12

echo "ability mixes built under $OUT"
