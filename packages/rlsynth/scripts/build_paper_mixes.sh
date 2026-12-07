#!/usr/bin/env bash
# The paper's training mixes, out of one finished generation sweep (sweeps/paper/rolesynth_data.py).
#
#   bash packages/rlsynth/scripts/build_paper_mixes.sh --root <generation sweep log dir> \
#       --corpus <RoSc physics train index.json> --out <mixes dir>
#
# Writes, under --out (all directories of symlinks plus an index; nothing is copied):
#
#   normal_only/          SynthRoSc: all_normal x 36 seed-jobs        index.json + test_index.json
#   zoo2_only/            SynthZoo:  zoo2_lobby x 30 + zoo2_bedlam x 6 (5:1, bedlam is seasoning)
#   stats_union/          all three profiles: a common synthetic test set / stats source
#   corpus_plus_normal/   RoSc + SynthRoSc, 50/50 by FRAMES, total held at the smaller parent's
#   corpus_plus_zoo2/     RoSc + SynthZoo, same rule
#
# Volume-matched at 36 seed-jobs per synthetic mix. The synthetic test splits hold 5% of matches
# out by a hash of (source tag, match id), so they are stable across rebuilds.
#
# The model sees 45/55, not 50/50, in the corpus mixes: the loader's omit_replays cuts ~17% of
# the corpus half and nothing of the synthetic half. This is not compensated for, deliberately.
#
# NORMALIZATION STATS ARE NOT COMPUTED HERE. The paper's five Figure 5 transition models all use
# the recorded corpus's physical_state_stats_v7, one stats file for every arm, so a loss value is
# comparable across arms. (stats_union is what a synthetic-only stats file would be measured on.)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$HERE/../src${PYTHONPATH:+:$PYTHONPATH}"

ROOT=""; CORPUS=""; OUT=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --root)   ROOT="$2"; shift 2 ;;
    --corpus) CORPUS="$2"; shift 2 ;;
    --out)    OUT="$2"; shift 2 ;;
    -h|--help) sed -n '2,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$ROOT" && -n "$CORPUS" && -n "$OUT" ]] || { echo "--root, --corpus and --out are required" >&2; exit 2; }

mix() {
  local name="$1"; shift
  local profiles=()
  for p in "$@"; do profiles+=(--profile "$p"); done
  "$PYTHON" -m rlsynth.shards.mix --root "$ROOT" --out "$OUT/$name" --force "${profiles[@]}"
}

mix normal_only all_normal:36
mix zoo2_only   zoo2_lobby:30 zoo2_bedlam:6
mix stats_union all_normal:36 zoo2_lobby:30 zoo2_bedlam:6

"$PYTHON" -m rlsynth.shards.mixed --a "$CORPUS" --b "$OUT/normal_only/index.json" --out "$OUT/corpus_plus_normal"
"$PYTHON" -m rlsynth.shards.mixed --a "$CORPUS" --b "$OUT/zoo2_only/index.json" --out "$OUT/corpus_plus_zoo2"

echo "mixes built under $OUT"
