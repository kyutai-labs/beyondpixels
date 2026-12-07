"""Bake the event labels into a built dataset's physics members, shard by shard.

Runs after scripts/build_physics_dataset.py, and again on its own whenever the label
heuristics improve (always from merge-stage data: labeling drops the attacker blips it feeds
on, so its own output can be re-labeled but not re-derived from scratch).
Each match's merged stream is parsed once, labeled, and re-rendered per recording with its
own `is_local`; every other member is copied verbatim, in order; per-shard indexes are
copied unchanged.

LABELS - the exporter's `is_demolished` hook never fires (a broken game hook), so it is
rebuilt from the despawn freeze: a demolished victim's row is rewritten once at contact
(velocity zeroed, pose and jump flags reset) and then repeats bit-identically until the
respawn teleport ~3 s later. A car's frozen run is a demolition when at least
DEMOLITION_MIN_FRAMES of it fall outside a goal replay (all four cars frozen together) and
both its start and its end are discontinuities: some continuous state - location against
location + velocity * dt, velocity, rotation, angular velocity, boost, jump or dodge timer -
jumps by more than one frame of dynamics allows. A parked car fails the start test, a replay
freeze fails the outside-replay test, a parked car swept away by a kickoff reset fails the
start test. A victim still dead when a replay starts has its frozen state rewritten again on
that frame; frozen runs of a motionless car (zero velocity, moved < TELEPORT_UU) are merged
across such rewrites so the span runs to the respawn. The flag spans the freeze (contact
frame included) up to the respawn or reset frame. The game's ~0.5 s contact blip in
`attacker_player_id` only serves the no_attacker count; the field is dropped.
The merge stage's sparse repeat
marker becomes an explicit per-record `is_replay` field, and the constant max_dodge_time
field is dropped with it.

    uv run --no-sync python packages/physical_world_model/scripts/label_physics_dataset.py \\
        --dataset-dir $DATA_ROOT/role_multi_260605_576p_20fps_physics_train_merged \\
        --output-dir  $DATA_ROOT/role_multi_260605_576p_20fps_physics_train_label_v4 \\
        [--shards dataset_00.tar ...]

After the full run: swap the output dir into the dataset path and recompute the state stats
(the layout lost max_dodge_time).
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import math
import os
import tarfile
from collections import defaultdict
from pathlib import Path

from build_physics_dataset import render_for_player

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

FRAME_DT = 1 / 20
DEMOLITION_MIN_FRAMES = 10  # frozen frames outside a replay; real despawns hold ~58
TELEPORT_UU = 100.0  # a frozen car's state rewrite moves it less than this, a respawn more
# The most one frame of dynamics can change each continuous car state; more is a rewrite.
DISCONTINUITY = {
    "location": 50.0,  # residual against location + velocity * FRAME_DT, in uu
    "velocity": 500.0,
    "rotation": 0.1,  # 1 - |q . q'|, so q and -q agree
    "angular_velocity": 2.0,
    "boost_amount": 0.05,
    "jump_time": 0.1,
    "dodge_time": 0.1,
}


def _car(record: dict | None, pid: int) -> dict | None:
    if record is None:
        return None
    return next((c for c in record["cars"] if c["player_id"] == pid), None)


def _kin(car: dict | None) -> tuple[float, ...] | None:
    if car is None:
        return None
    return tuple(car["location"].values()) + tuple(car["velocity"].values())


def _jumps(a: dict, b: dict) -> dict[str, float]:
    """How far car `b`'s continuous states lie from where car `a`'s would be one frame later."""
    xyz = lambda car, key: [car[key][c] for c in "xyz"]
    predicted = [a["location"][c] + a["velocity"][c] * FRAME_DT for c in "xyz"]
    dot = sum(a["rotation"][c] * b["rotation"][c] for c in "xyzw")
    return {
        "location": math.dist(predicted, xyz(b, "location")),
        "velocity": math.dist(xyz(a, "velocity"), xyz(b, "velocity")),
        "rotation": 1 - abs(dot),
        "angular_velocity": math.dist(xyz(a, "angular_velocity"), xyz(b, "angular_velocity")),
        "boost_amount": abs(a["boost_amount"] - b["boost_amount"]),
        "jump_time": abs(a["jump_time"] - b["jump_time"]),
        "dodge_time": abs(a["dodge_time"] - b["dodge_time"]),
    }


def _discontinuous(a: dict, b: dict) -> bool:
    return any(jump > DISCONTINUITY[key] for key, jump in _jumps(a, b).items())


def _motionless_rewrite(a: dict, b: dict) -> bool:
    """A frozen car's state rewritten in place: still no velocity, still where it was."""
    still = all(v == 0 for v in (*a["velocity"].values(), *b["velocity"].values()))
    return still and _jumps(a, b)["location"] < TELEPORT_UU


def _freeze_runs(kin: list[tuple[float, ...] | None]) -> list[list[int]]:
    """[start, end) frames over which a car's kinematics repeat bit-identically; `start` is
    the first frame carrying the frozen state, `end` the first frame that differs."""
    runs: list[list[int]] = []
    for t in range(1, len(kin)):
        if kin[t] is not None and kin[t] == kin[t - 1]:
            if runs and runs[-1][1] == t:
                runs[-1][1] = t + 1
            else:
                runs.append([t - 1, t + 1])
    return runs


def _merge_rewrites(runs: list[list[int]], cars: list[dict | None]) -> list[list[int]]:
    merged: list[list[int]] = []
    for start, end in runs:
        if merged and merged[-1][1] == start and _motionless_rewrite(cars[start - 1], cars[start]):
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return merged


def label_match(records: list[dict | None]) -> dict[str, int]:
    """Mutates the parsed merged records: is_replay on every record, is_demolished spanning
    each detected demolition, attacker_player_id and max_dodge_time removed."""
    n = len(records)
    replay = [False] * n
    for t, record in enumerate(records):
        if record is None:
            continue
        replay[t] = bool(record.pop("replay", False) or record.pop("is_replay", False))
        records[t] = {"is_replay": replay[t], **record}
    pids: list[int] = []
    for record in records:
        if record is not None:
            pids = sorted(car["player_id"] for car in record["cars"])
            break
    cars = {pid: [_car(record, pid) for record in records] for pid in pids}
    raw_attacker = {
        pid: [-1 if car is None else int(car.get("attacker_player_id", -1)) for car in cars[pid]]
        for pid in pids
    }
    for pid in pids:
        for car in cars[pid]:
            if car is not None:
                car.pop("max_dodge_time", None)
                car.pop("attacker_player_id", None)
                car["is_demolished"] = False

    counts = {"frames": n, "replay_frames": sum(replay), "demolitions": 0, "no_attacker": 0}
    kin = {pid: [_kin(car) for car in cars[pid]] for pid in pids}
    frozen = {
        pid: [t > 0 and k[t] is not None and k[t] == k[t - 1] for t in range(n)]
        for pid, k in kin.items()
    }
    all_frozen = [all(frozen[pid][t] for pid in pids) for t in range(n)]
    for pid in pids:
        for start, end in _merge_rewrites(_freeze_runs(kin[pid]), cars[pid]):
            if start < 1 or end >= n or cars[pid][start - 1] is None or cars[pid][end] is None:
                continue
            if sum(not all_frozen[t] for t in range(start, end)) < DEMOLITION_MIN_FRAMES:
                continue
            if not (
                _discontinuous(cars[pid][start - 1], cars[pid][start])
                and _discontinuous(cars[pid][end - 1], cars[pid][end])
            ):
                continue
            blips = raw_attacker[pid][max(start - 2, 0) : min(end + 2, n)]
            attacker = next((a for a in blips if a != -1), -1)
            counts["demolitions"] += 1
            counts["no_attacker"] += attacker == -1
            for car in cars[pid][start:end]:
                if car is not None:
                    car["is_demolished"] = True
    return counts


def add_bytes(tar: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    tar.addfile(info, io.BytesIO(payload))


def process_shard(dataset_dir: Path, out_dir: Path, shard: str) -> dict[str, int]:
    index_path = dataset_dir / f"{Path(shard).stem}_index.json"
    entries = json.loads(index_path.read_text())["entries"]
    pid_of = {e["key"]: e["gi_metadata"]["player_id"] for e in entries}
    match_of = {e["key"]: e["gi_metadata"]["match_id"] for e in entries}

    totals: dict[str, int] = defaultdict(int)
    # match_id -> labeled records, parsed once from the first member seen (the four
    # recordings carry the same stream, only is_local differs - re-rendered per key).
    labeled: dict[str, list] = {}
    with tarfile.open(dataset_dir / shard, "r|") as src, tarfile.open(out_dir / shard, "w") as out:
        for member in src:
            if not member.isfile():
                continue
            name = os.path.basename(member.name)
            key = name.split(".", 1)[0]
            f_obj = src.extractfile(member)
            assert f_obj is not None
            if not name.endswith(".physics.jsonl"):
                add_bytes(out, name, f_obj.read())
                continue
            match_id = match_of[key]
            if match_id not in labeled:
                if len(labeled) > 1:  # keep only the current and previous match
                    labeled.pop(next(iter(labeled)))
                records = [json.loads(line) for line in f_obj.read().decode().splitlines()]
                counts = label_match(records)
                labeled[match_id] = records
                totals["matches"] += 1
                for k, v in counts.items():
                    totals[k] += v
            add_bytes(out, name, render_for_player(labeled[match_id], pid_of[key]).encode())

    out_index = out_dir / index_path.name
    if not out_index.exists():
        out_index.write_bytes(index_path.read_bytes())
    return dict(totals)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--shards", nargs="*", default=None, help="Shard names (default: all)")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    combined = args.dataset_dir / "index.json"
    if combined.exists() and not (args.output_dir / "index.json").exists():
        (args.output_dir / "index.json").write_bytes(combined.read_bytes())

    for shard in sorted(p.name for p in args.dataset_dir.glob("dataset_*.tar")):
        if args.shards is not None and shard not in args.shards:
            continue
        if (args.output_dir / shard).exists():
            logger.info(f"{shard}: exists, skipping")
            continue
        totals = process_shard(args.dataset_dir, args.output_dir, shard)
        logger.info(f"{shard}: {totals}")


if __name__ == "__main__":
    main()
