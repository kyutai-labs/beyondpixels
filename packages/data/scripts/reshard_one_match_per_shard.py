"""Rewrite a multiplayer webdataset split with one match per shard.

The loaders split a dataset across ranks by shard, so a split with fewer shards than ranks
leaves some ranks without data. Members are copied unchanged, a match's perspectives stay
adjacent in index order.

    uv run --no-sync python packages/data/scripts/reshard_one_match_per_shard.py \\
        --input-dir  $DATA_ROOT/rocket_science_v1/test \\
        --output-dir $DATA_ROOT/rocket_science_v1/test_by_match
"""

import argparse
import json
import tarfile
from pathlib import Path

import tqdm


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    entries = json.load(open(args.input_dir / "index.json"))["entries"]
    match_ids = list(dict.fromkeys(e["gi_metadata"]["match_id"] for e in entries))
    new_shard = {m: f"dataset_{i:05d}.tar" for i, m in enumerate(match_ids)}
    shard_of_key = {e["key"]: new_shard[e["gi_metadata"]["match_id"]] for e in entries}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, tarfile.TarFile] = {}
    for src_shard in tqdm.tqdm(sorted({e["shard"] for e in entries})):
        with tarfile.open(args.input_dir / src_shard, "r|") as src:
            for member in src:
                key = member.name.split(".", 1)[0]
                if key not in shard_of_key:
                    continue
                name = shard_of_key[key]
                if name not in outputs:
                    outputs[name] = tarfile.open(args.output_dir / f"{name}.partial", "w")
                outputs[name].addfile(member, src.extractfile(member))
        # A match never spans source shards, so its outputs are complete here.
        for name, out in outputs.items():
            out.close()
            (args.output_dir / f"{name}.partial").rename(args.output_dir / name)
        outputs = {}

    new_entries = [{**e, "shard": shard_of_key[e["key"]]} for e in entries]
    with open(args.output_dir / "index.json", "w") as f:
        json.dump({"total_samples": len(new_entries), "entries": new_entries}, f, indent=2)


if __name__ == "__main__":
    main()
