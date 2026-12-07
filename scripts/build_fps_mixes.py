"""Appendix H.2: one frame rate's training mix and its normalisation statistics.

    python scripts/build_fps_mixes.py --root <appf2_fps generation log dir> --fps 60 \\
        --seed-jobs 10 --out <dir> --workers 30

1. MIX. The generation stage of sweeps/paper/appf2_fps.py writes every (rate, seed-job) run into
   one log dir, and `rlsynth.shards.mix` finds runs by game profile alone, so it would pool the
   four rates. This links the runs of ONE rate (their generation.json says fps and sim_fps) into
   a staging root and mixes that. The test split hashes (source tag, match id), and both are the
   same at every rate, so the four rates hold out the SAME matches - which is what lets the
   evaluation score every arm on the same clips.

2. STATS. Each rate needs its own stats file: the transition model's flow target is the
   normalised frame-to-frame DELTA, and a 60 fps delta is a sixth of a 10 fps one, so a shared
   file would hand the faster arms a target scaled far below unit variance (the old fps zoo made
   the same choice; see the sweep). Absolute and delta mean/std/min/max over every train match,
   one physics stream per match, exactly as compute_physical_state_stats.py accumulates the
   corpus (StatsAccumulator), but read from a webdataset index so it works on RoLeSynth shards.

Writes <out>/{index.json, test_index.json, <shard links>}, <out>/physical_state_stats.safetensors
and <out>/fps_mix.json (what went in).
"""

from __future__ import annotations

import argparse
import datetime
import json
import multiprocessing as mp
import os
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def runs_at_rate(root: Path, fps: int, sim_fps: int, profile: str) -> list[Path]:
    """The finished generation runs under `root` recorded at `fps` from a `sim_fps` tick."""
    found = []
    for path in sorted(p for p in root.iterdir() if p.is_dir()):
        gen = path / "generation.json"
        if not gen.exists():
            continue
        meta = json.loads(gen.read_text())
        if (
            int(meta["fps"]) == fps
            and int(meta["sim_fps"]) == sim_fps
            and meta["game_profiles"] == profile
            and (path / "shards" / "index.json").exists()
        ):
            found.append(path)
    return found


def build_mix(args: argparse.Namespace) -> dict:
    sys.path.insert(0, str(REPO / "packages" / "rlsynth" / "src"))
    from rlsynth.shards import mix

    runs = runs_at_rate(args.root, args.fps, args.sim_fps, args.profile)
    if len(runs) < args.seed_jobs:
        raise FileNotFoundError(
            f"{args.fps} fps: {len(runs)} finished runs under {args.root}, {args.seed_jobs} wanted"
        )
    staging = args.out.parent / f"_staging_{args.out.name}"
    staging.mkdir(parents=True, exist_ok=True)
    for run in runs:
        link = staging / run.name
        if link.is_symlink():
            link.unlink()
        link.symlink_to(run)
    mix.main(
        [
            "--root", str(staging), "--out", str(args.out), "--force",
            "--profile", f"{args.profile}:{args.seed_jobs}",
        ]
    )  # fmt: skip
    return {"runs": [str(r) for r in runs]}


def _accumulate_shard(job: tuple[str, str, list[str]]):
    """Stats over the given keys' physics streams of one shard (one key per match)."""
    from data.physical_states import PhysicalStateSpec
    from physical_world_model.physical_state_stats import StatsAccumulator

    directory, shard, keys = job
    from data.unified_dataset import open_member, split_member_name

    # Canonical names: `.physics`, `.physics.gz` and `.physics.jsonl` are one member.
    wanted = {f"{k}.physics.jsonl" for k in keys}
    spec = PhysicalStateSpec()
    acc = StatsAccumulator(spec=spec)
    seen = 0
    with tarfile.open(Path(directory) / shard, "r") as tar:
        for member in tar:
            name = "".join(split_member_name(os.path.basename(member.name)))
            if member.isfile() and name in wanted:
                acc.update(spec.parse(open_member(tar, member).read().splitlines()))
                seen += 1
                if seen == len(keys):
                    break
    return acc.state_dict(), seen


def compute_stats(index: Path, output: Path, workers: int, max_matches: int = 0) -> dict:
    """One physics stream per match of `index`, accumulated shard-parallel, saved to `output`."""
    from data.physical_states import PhysicalStateSpec
    from physical_world_model.physical_state_stats import StatsAccumulator, save_final

    entries = json.loads(index.read_text())["entries"]
    first_of_match: dict[tuple[str, str], dict] = {}
    for entry in entries:
        key = (entry["shard"].split("__", 1)[0], entry["gi_metadata"]["match_id"])
        first_of_match.setdefault(key, entry)
    chosen = sorted(first_of_match.values(), key=lambda e: (e["shard"], e["key"]))
    if max_matches > 0:
        chosen = chosen[:max_matches]
    by_shard: dict[str, list[str]] = defaultdict(list)
    for entry in chosen:
        by_shard[entry["shard"]].append(entry["key"])
    jobs = [(str(index.parent), shard, keys) for shard, keys in sorted(by_shard.items())]
    total = StatsAccumulator(spec=PhysicalStateSpec())
    n_matches = 0
    with mp.get_context("spawn").Pool(max(1, workers)) as pool:
        for state, seen in pool.imap_unordered(_accumulate_shard, jobs):
            part = StatsAccumulator(spec=PhysicalStateSpec())
            part.load_state_dict(state)
            total.merge(part)
            n_matches += seen
    assert n_matches == len(chosen), f"read {n_matches} of {len(chosen)} physics streams"
    meta = {
        "field_names": json.dumps(PhysicalStateSpec().field_names),
        "n_frames": str(total.n_frames),
        "n_delta_pairs": str(total.n_delta_pairs),
        "n_keys": str(n_matches),
        "source_index": str(index),
        "created": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    save_final(total.finalize(), output, meta)
    return {"stats": str(output), "n_matches": n_matches, "n_frames": total.n_frames}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--root", type=Path, required=True, help="The generation stage's log dir")
    ap.add_argument("--fps", type=int, required=True)
    ap.add_argument("--sim-fps", type=int, default=120)
    ap.add_argument("--profile", default="all_normal")
    ap.add_argument("--seed-jobs", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-stats-matches", type=int, default=0, help="0 = every train match")
    args = ap.parse_args()

    record = {"fps": args.fps, "sim_fps": args.sim_fps, "profile": args.profile}
    record |= build_mix(args)
    stats = args.out / "physical_state_stats.safetensors"
    if stats.exists():
        stats.unlink()  # the mix was just rebuilt, so its stats are rebuilt with it
    record |= compute_stats(args.out / "index.json", stats, args.workers, args.max_stats_matches)
    (args.out / "fps_mix.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
