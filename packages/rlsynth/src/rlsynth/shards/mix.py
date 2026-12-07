"""Assemble one physical-world-model dataset out of several rlsynth game profiles.

A generation sweep (`sweeps/paper/rolesynth_data.py`) writes one output directory per
(game profile, seed-job) pair, each with its own `shards/index.json` and a `generation.json`
saying what it holds. The loader takes a single index, so a mix of profiles has to be
materialised as a directory that looks like one dataset:

    python -m rlsynth.shards.mix --root <generation sweep log dir> --out <mix dir> \
        --profile zoo2_lobby:30 --profile zoo2_bedlam:6

Nothing is copied. Each source shard is symlinked under a name that carries its provenance
(`all_normal-s1__part0_0000.tar`), and the entries are concatenated with their `shard` field
rewritten to match. Two things make this safe that would not be obvious:

  * Shard *filenames* collide -- every source directory has a `part0_0000.tar`. The provenance
    prefix is what makes them distinct, and it is not decoration.
  * Sample *keys* and match ids collide too: every generation run starts again at `game_0001_s0`
    and `synthetic-game_0001`. Those are NOT renamed, because a key has to keep matching its tar
    member's name. The loader keys its lookups by (shard, key), which is unique once the shards are.

`--test-frac` holds matches out by hash of (source tag, match id), so the split is stable across
re-runs and independent of the order profiles are listed in. It splits *matches*, never
perspectives: all four rows of a match land on the same side, or the loader would drop the match
as incomplete on both.

The mix is written as a directory of symlinks, so it is cheap to rebuild and costs no disk. It
does mean the source directories must not be deleted or moved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path


def describe(path: Path) -> tuple[str, int] | None:
    """(game profile, first seed) of one generation run dir, from its `generation.json`."""
    gen = path / "generation.json"
    if not gen.exists():
        return None
    meta = json.loads(gen.read_text())
    return str(meta["game_profiles"]), int(meta["seed0"])


def source_dirs(root: Path, profile: str) -> list[tuple[str, Path]]:
    """The (tag, shards dir) pairs for one profile, ordered by seed so `:n` is reproducible."""
    found = []
    for path in sorted(p for p in root.iterdir() if p.is_dir()):
        described = describe(path)
        if described is None or described[0] != profile:
            continue
        seed0 = described[1]
        if not (path / "shards" / "index.json").exists():
            print(f"  skipping {path.name}: no shards/index.json (job unfinished?)")
            continue
        found.append((seed0, f"{profile}-s{seed0}", path / "shards"))
    return [(tag, shards) for _, tag, shards in sorted(found)]


def is_test(tag: str, match_id: str, test_frac: float, salt: str) -> bool:
    """Stable hash split. Hashing the match id (not the index position) keeps the assignment put
    when seeds are added to the mix later, so a model never trains on a match a sibling tested on."""
    digest = hashlib.sha256(f"{salt}/{tag}/{match_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < test_frac


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    parser.add_argument("--root", type=Path, required=True, help="generation sweep log dir")
    parser.add_argument("--out", type=Path, required=True, help="Mix directory to create")
    parser.add_argument(
        "--profile",
        action="append",
        required=True,
        metavar="NAME[:N_SEEDS]",
        help="Game profile to include, optionally capped to its first N seeds (repeatable)",
    )
    parser.add_argument("--test-frac", type=float, default=0.05, help="Matches held out (0 = none)")
    parser.add_argument("--salt", default="ameleague-pwm", help="Split hash salt")
    parser.add_argument("--force", action="store_true", help="Rebuild over an existing mix dir")
    args = parser.parse_args(argv)

    if args.out.exists() and not args.force:
        raise FileExistsError(f"{args.out} exists; pass --force to rebuild it")
    args.out.mkdir(parents=True, exist_ok=True)

    train: list[dict] = []
    test: list[dict] = []
    frames_by_profile: dict[str, int] = defaultdict(int)
    matches_by_profile: dict[str, int] = defaultdict(int)

    for spec in args.profile:
        profile, _, limit = spec.partition(":")
        sources = source_dirs(args.root, profile)
        if not sources:
            raise FileNotFoundError(f"No finished output directories for profile {profile!r}")
        if limit:
            if int(limit) > len(sources):
                raise ValueError(
                    f"{profile}: asked for {limit} seeds, only {len(sources)} generated. "
                    f"Generate more seed-jobs before building this mix."
                )
            sources = sources[: int(limit)]
        print(f"{profile}: {len(sources)} seed(s)")

        for tag, shards in sources:
            with open(shards / "index.json") as f:
                entries = json.load(f)["entries"]

            # Symlink first: an entry whose shard is missing would only fail at training time.
            for shard_name in sorted({e["shard"] for e in entries}):
                link = args.out / f"{tag}__{shard_name}"
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(shards / shard_name)

            for entry in entries:
                entry["shard"] = f"{tag}__{entry['shard']}"
                entry.setdefault("gi_metadata", {})["mix_source"] = tag
                match_id = entry["gi_metadata"]["match_id"]
                bucket = test if is_test(tag, match_id, args.test_frac, args.salt) else train
                bucket.append(entry)

            by_match = {e["gi_metadata"]["match_id"] for e in entries}
            matches_by_profile[profile] += len(by_match)
            # Unique frames: one perspective per match. The other three carry the same states.
            frames_by_profile[profile] += sum(e["frames"] for e in entries) // 4

    for name, entries in (("index.json", train), ("test_index.json", test)):
        with open(args.out / name, "w") as f:
            json.dump({"total_samples": len(entries), "entries": entries}, f)

    print(f"\n{'profile':22} {'matches':>9} {'unique frames':>15}")
    for profile, frames in frames_by_profile.items():
        print(f"{profile:22} {matches_by_profile[profile]:>9,} {frames:>15,}")
    total = sum(frames_by_profile.values())
    print(f"{'TOTAL':22} {sum(matches_by_profile.values()):>9,} {total:>15,}")
    print(f"\ntrain samples {len(train):,} | test samples {len(test):,} -> {args.out}")
    print(f"tars linked: {len([p for p in os.listdir(args.out) if p.endswith('.tar')])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
