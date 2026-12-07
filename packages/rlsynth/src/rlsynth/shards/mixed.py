"""Build a 50/50 mixed webdataset index out of two source indices.

WHY THIS IS NOT A CONCATENATION. `UnifiedDataset` resolves a shard as `index.parent / shard`, so
every shard an index names must sit next to that index. Two sources live in two directories and
both call their shards `dataset_00.tar`, so the mix needs its own directory holding a SYMLINK per
shard under a prefixed name, and entries whose `shard` field points at those names.

WHAT 50/50 MEANS HERE: equal numbers of FRAMES from the two sources, not equal numbers of clips.
A corpus recording is 8,320 frames and an rlsynth one is not, so matching clips would not match
what the model sees. Whole matches are taken or left - a match is the unit the loader assembles
from four perspectives, so splitting one would drop it.

AND THE TOTAL IS HELD AT THE SMALLER PARENT'S VOLUME, half drawn from each source. The other
reading - take from each source as much as the smaller source HAS - would build a mix of twice
the frames of either parent, and then the first thing anyone asks about a mixed arm beating a
pure one is whether it simply saw more data. The sweep is worth reading only because one variable
moves, so volume is held and composition is the variable. At ~102M match-samples drawn over the
run against a ~103M-frame dataset, repetition is real and this is not a rounding argument.

    python -m rlsynth.shards.mixed --a <index.json> --b <index.json> --out <dir> [--seed 28]

`--whole-smaller` drops the volume match: all of the smaller source, the same frames of the other
(sweeps/paper/scwm_abilities_game.py, whose ability data is the point).
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path


def load(index_path: Path) -> list[dict]:
    with open(index_path) as f:
        return json.load(f)["entries"]


def by_match(entries: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for e in entries:
        groups[e["gi_metadata"]["match_id"]].append(e)
    return groups


def take_frames(groups: dict[str, list[dict]], budget: int, seed: int) -> list[dict]:
    """Whole matches, shuffled, until the frame budget is met."""
    match_ids = sorted(groups)
    random.Random(seed).shuffle(match_ids)
    out, frames = [], 0
    for match_id in match_ids:
        if frames >= budget:
            break
        es = groups[match_id]
        out.extend(es)
        # One perspective's frame count; the four perspectives are the same match.
        frames += max(e["frames"] for e in es)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, type=Path, help="first source index.json")
    ap.add_argument("--b", required=True, type=Path, help="second source index.json")
    ap.add_argument("--out", required=True, type=Path, help="directory to create")
    ap.add_argument("--seed", type=int, default=28)
    ap.add_argument(
        "--whole-smaller",
        action="store_true",
        help="take ALL of the smaller source and as many frames of the other (the total is then "
        "twice the smaller parent's volume): for a model that must see every clip of a small "
        "source, not for a volume-matched comparison",
    )
    args = ap.parse_args(argv)

    sources = [("a", args.a), ("b", args.b)]
    loaded = {tag: by_match(load(path)) for tag, path in sources}
    totals = {
        tag: sum(max(e["frames"] for e in es) for es in groups.values())
        for tag, groups in loaded.items()
    }
    # Hold the MIX's total at the smaller parent's volume, and split it evenly.
    target_total = min(totals.values()) * (2 if args.whole_smaller else 1)
    budget = target_total // 2
    print(f"frames available: {totals}")
    print(f"mix total held at the smaller parent: {target_total}; taking {budget} from each source")

    args.out.mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []
    for tag, path in sources:
        chosen = take_frames(loaded[tag], budget, args.seed)
        for e in chosen:
            new_shard = f"{tag}_{e['shard']}"
            link = args.out / new_shard
            if not link.exists():
                os.symlink((path.parent / e["shard"]).resolve(), link)
            entries.append({**e, "shard": new_shard})
        got = sum(max(x["frames"] for x in es) for es in by_match(chosen).values())
        print(f"  {tag}: {len(by_match(chosen))} matches, {len(chosen)} clips, {got} frames")

    realised = {}
    for tag, _ in sources:
        realised[tag] = sum(
            max(x["frames"] for x in es)
            for es in by_match([e for e in entries if e["shard"].startswith(f"{tag}_")]).values()
        )
    tot = sum(realised.values())
    print(
        f"\nREALISED: {realised}, total {tot} frames "
        f"({realised['a'] / tot:.1%} / {realised['b'] / tot:.1%}), "
        f"target total was {target_total}"
    )
    index = {"total_samples": len(entries), "entries": entries, "mix_realised_frames": realised}
    with open(args.out / "index.json", "w") as f:
        json.dump(index, f, indent=2)
    print(f"wrote {args.out / 'index.json'}: {len(entries)} clips")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
