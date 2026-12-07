"""Compute normalization statistics for the RoLE physical states (or another schema: --schema).

ViZDoom (vizdoom_v1): one recording per match, the physics member gzipped, one index.json per
split; run `partial --schema vizdoom_v1 --stride 1` per shard, then `combine --schema vizdoom_v1`.

Accumulates mean/std/min/max over the full 125-dim state layout, for absolute states AND
frame-to-frame deltas, from the video shards' merged physics members - ONE stream per match
(all four recordings carry the same merged states), extracted seekably so no video byte is
read. Runs as a two-stage map-reduce because the data is ~140M frames of JSON:

    # one array task per shard (see submit_physical_state_stats.sh)
    uv run --no-sync python packages/physical_world_model/scripts/compute_physical_state_stats.py partial \
        --dataset-dir $DATA_ROOT/role_multi_260605_576p_20fps_physics_train_label_v4 \
        --output-dir $DATA_ROOT/role_multi_260605_576p_20fps_physics_train_label_v4/stats_partials_v7 \
        --shard dataset_00.tar

    # then reduce the 256 partials into the final stats file
    uv run --no-sync python packages/physical_world_model/scripts/compute_physical_state_stats.py combine \
        --output-dir $DATA_ROOT/role_multi_260605_576p_20fps_physics_train_label_v4/stats_partials_v7 \
        --output $DATA_ROOT/physical_state_stats_v7.safetensors
"""

import argparse
import datetime
import json
import logging
import os
import sys
import tarfile
from pathlib import Path

import tqdm

from data.physical_states import PhysicalStateSpec
from data.unified_dataset import open_member, split_member_name
from physical_world_model.physical_state_stats import (
    StatsAccumulator,
    load_partial,
    save_final,
    save_partial,
)

logger = logging.getLogger(__name__)


def run_partial(args) -> None:
    stem = Path(args.shard).stem
    output = args.output_dir / f"stats_partial_{stem.removeprefix('dataset_')}.safetensors"
    if output.exists():
        print(f"Refusing to overwrite existing {output}. Skipping.")
        return

    index_path = args.dataset_dir / f"{stem}_index.json"
    if not index_path.exists():
        # one index for the whole split (the ViZDoom packer), filtered to this shard
        index_path = args.dataset_dir / "index.json"
    match_of = {
        e["key"]: e["gi_metadata"]["match_id"]
        for e in json.loads(index_path.read_text())["entries"]
        if e["shard"] == args.shard or index_path.name != "index.json"
    }

    spec = PhysicalStateSpec(schema=args.schema)
    accumulator = StatsAccumulator(spec=spec)
    seen_matches: set[str] = set()

    with tarfile.open(args.dataset_dir / args.shard) as tar:  # seekable: mp4s are seeked over
        for member in tqdm.tqdm(tar, desc=stem):
            name = os.path.basename(member.name)
            key, ext = split_member_name(name)
            if ext != ".physics.jsonl":
                continue
            match_id = match_of.get(key)
            if match_id is None or match_id in seen_matches:
                continue
            seen_matches.add(match_id)
            states = spec.parse(open_member(tar, member))
            for phase in range(args.stride):
                accumulator.update(states[phase :: args.stride])
            if 0 < args.limit_keys <= len(seen_matches):
                break

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_partial(accumulator, output, n_keys=len(seen_matches))
    print(f"{stem}: {len(seen_matches)} matches, {accumulator.n_frames} frames -> {output}")


def run_combine(args) -> None:
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing {args.output}")

    if args.prefixes is not None:
        prefixes = args.prefixes
    elif args.schema in (None, "rocket_league"):
        prefixes = [f"{i:02x}" for i in range(256)]
    else:  # every partial present (ViZDoom shards are numbered, not hex-prefixed)
        prefixes = sorted(
            p.name.removeprefix("stats_partial_").removesuffix(".safetensors")
            for p in args.output_dir.glob("stats_partial_*.safetensors")
        )
    total: StatsAccumulator | None = None
    n_keys = 0
    spec = PhysicalStateSpec(schema=args.schema)
    for prefix in prefixes:
        partial_path = args.output_dir / f"stats_partial_{prefix}.safetensors"
        if not partial_path.exists():
            raise FileNotFoundError(f"Missing partial {partial_path} - did the array finish?")
        accumulator, partial_keys = load_partial(partial_path, spec)
        n_keys += partial_keys
        if total is None:
            total = accumulator
        else:
            total.merge(accumulator)
    assert total is not None

    stats = total.finalize()
    for i, name in enumerate(spec.field_names):
        low, high = stats["min"][i].item(), stats["max"][i].item()
        flat = " CONSTANT" if high - low < 1e-6 else ""
        if stats["std"][i].item() < 1e-4:
            flat += " NEAR-ZERO-STD"
        print(
            f"{i:3d} {name:32s} mean={stats['mean'][i]:12.4f} std={stats['std'][i]:12.4f} "
            f"min={low:12.4f} max={high:12.4f} "
            f"dmean={stats['delta_mean'][i]:9.4f} dstd={stats['delta_std'][i]:9.4f}{flat}"
        )

    metadata = {
        "field_names": json.dumps(spec.field_names),
        "n_frames": str(total.n_frames),
        "n_delta_pairs": str(total.n_delta_pairs),
        "n_keys": str(n_keys),
        "created": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    save_final(stats, args.output, metadata)
    print(f"Saved stats over {total.n_frames} frames / {n_keys} keys to {args.output}")


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    partial = subparsers.add_parser("partial", help="Accumulate one video shard")
    partial.add_argument("--dataset-dir", type=Path, required=True, help="Video shards + indexes")
    partial.add_argument(
        "--output-dir", type=Path, required=True, help="Where partials are written"
    )
    partial.add_argument("--shard", required=True, help="Shard name, e.g. dataset_00.tar")
    partial.add_argument(
        "--limit-keys", type=int, default=-1, help="Stop after N matches (smoke tests)"
    )
    partial.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Frame stride the model trains at (2 = 10 fps): the deltas are taken between "
        "frames this far apart, every phase of the stride accumulated",
    )

    combine = subparsers.add_parser("combine", help="Reduce partials into the final stats file")
    combine.add_argument("--output-dir", type=Path, required=True, help="Dir holding the partials")
    combine.add_argument("--output", type=Path, required=True, help="Final safetensors path")
    combine.add_argument(
        "--prefixes", nargs="+", default=None, help="Subset of prefixes (default all 256)"
    )

    for sub in (partial, combine):
        sub.add_argument(
            "--schema", default=None, help="data.physical_states schema (default rocket_league)"
        )
    args = parser.parse_args()
    if args.command == "partial":
        run_partial(args)
    else:
        run_combine(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
