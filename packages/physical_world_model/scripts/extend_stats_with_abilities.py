"""A stats file for the `rocket_league_abilities` schema: an existing Rocket League stats file
(every column it has, unchanged) plus the RoLeSynth ability car fields, measured on ability duels.

Only the new columns are measured, on `--matches` matches of each ability duel in `--index`
(one perspective each, every `--stride`-th frame, so a 20 fps recording gives 10 fps deltas),
pooled over the four car slots like every car field. The Rocket League columns keep the base
file's values, so a model trained with the result normalizes them exactly like its base-schema
siblings (the w256 game model's physical_state_stats_v8_10fps).

    python packages/physical_world_model/scripts/extend_stats_with_abilities.py \\
        --base <stats>.safetensors --index <zoo2_abilities>/index.json --stride 2 --out <new>.safetensors
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import tarfile
from pathlib import Path

import torch

from data.physical_states import ABILITY_CAR_FIELDS, PhysicalStateSpec
from physical_world_model.physical_state_stats import (
    FINAL_KEYS,
    StatsAccumulator,
    _metadata,
    load_final,
    save_final,
)

DUELS = ("zoo2_magnet_duel", "zoo2_hover_duel")


def physics_lines(index_dir: Path, entry: dict) -> list[bytes]:
    with tarfile.open(index_dir / entry["shard"]) as tar:
        for member in tar.getmembers():
            name = member.name
            if name.startswith(entry["key"] + ".physics"):
                data = tar.extractfile(member).read()
                return (gzip.decompress(data) if name.endswith(".gz") else data).splitlines()
    raise FileNotFoundError(f"no physics member for {entry['key']} in {entry['shard']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--matches", type=int, default=40, help="per ability duel")
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    assert not args.out.exists(), f"refusing to overwrite {args.out}"

    entries = json.loads(args.index.read_text())["entries"]
    spec = PhysicalStateSpec(("cars.is_local",), schema="rocket_league_abilities")
    acc = StatsAccumulator(spec)
    rng = random.Random(args.seed)
    for duel in DUELS:
        firsts = [
            e for e in entries
            if e["gi_metadata"]["synthetic"]["game_profile"] == duel and e["key"].endswith("_s0")
        ]  # fmt: skip
        for entry in rng.sample(firsts, min(args.matches, len(firsts))):
            states = spec.parse(physics_lines(args.index.parent, entry))[:: args.stride]
            acc.update(states)
        print(f"{duel}: {acc.n_frames} frames so far")
    measured = acc.finalize()
    names = spec.field_names
    ability = {f for f, _ in ABILITY_CAR_FIELDS}
    new = [n for n in names if n.startswith("cars.") and n.split(".")[2] in ability]
    cols = [names.index(n) for n in new]

    base, base_names = load_final(args.base)
    out = {k: torch.cat([base[k], measured[k][cols]]) for k in FINAL_KEYS}
    metadata = dict(_metadata(args.base))
    metadata["field_names"] = json.dumps(base_names + new)
    metadata["ability_fields_from"] = (
        f"{args.index} ({args.matches} matches per duel, stride {args.stride})"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_final(out, args.out, metadata)
    for n, i in zip(new[:6], range(6)):
        print(
            f"{n:28} mean {out['mean'][len(base_names) + i]:.4f} std {out['std'][len(base_names) + i]:.4f}"
            f" dstd {out['delta_std'][len(base_names) + i]:.4f} max {out['max'][len(base_names) + i]:.3f}"
        )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
