"""Package generated rlsynth matches into webdataset shards the physical world model can read.

    python -m rlsynth.shards.pack --states <gen dir>/states --out <gen dir>/shards \
        --workers 30 --max-shard-gb 2

A synthetic match is four *perspectives* of one game, because that is what the recorded dataset
is: one recording per player, each with its own action stream, and the shared physical state
written from that player's point of view. Per match `game_0101` this writes, into one shard:

    <key>.jsonl     that player's action stream              (from `rlsynth gen --actions`)
    <key>.physics.gz  the physical states, one line per frame, gzipped (the trajectory,
                      `is_local` set for that player's car; `--plain` writes `<key>.physics`)

with `<key> = <game profile>_<stem>_s<slot>` (v7; v6's keys had no profile), and an index entry carrying `frames`, `duration` and the
`gi_metadata` the loaders read. `data.unified_dataset` reads `<key>.physics(.gz)` as the same
member as the recorded corpus's `<key>.physics.jsonl`.

COMPRESSION (v7 on). The states are JSON text that gzip shrinks ~7x, and the loader decompresses a
`.gz` member on the fly (`data.unified_dataset.open_member`) into bit-identical tensors. `--plain`
writes the uncompressed member, which is what v6 shipped.

States and actions only: the paper's synthetic data is never rendered. (With `--plain` this is the
pre-release `scripts/pack_synthetic_shards.py --no-video`, byte for byte, which packed the paper's
v6 shards.)

What the loader requires, all verified against its source:

* `.physics` **and** `.jsonl` per key, and all four perspectives of a match **in the same
  shard**, sharing a `match_id` with distinct `player_id`s. A shard therefore never splits a
  match; sharding is by size between matches.
* fps is derived as `frames / duration` and must be an integer multiple of the configured
  `target_fps`, so `duration` is written as `frames / fps` exactly.

PARALLELISM. Packing is the whole cost of a states-only build (generation is ~1.4 s per match),
and one packer is one core. `--workers N` deals the sorted trajectory list round-robin across N
processes that write distinct shard prefixes (`part<k>_NNNN.tar`, `part<k>_index.json`) into one
directory; their indices are then merged, in sorted file order, into `index.json`.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import logging
import multiprocessing as mp
import sys
import tarfile
from pathlib import Path

logger = logging.getLogger("rlsynth.shards.pack")

#: The arena recorded in gi_metadata: it must be one of the dataset's maps.
ARENA = "CHN_Stadium_P"


def open_state(path: Path, binary: bool = False):
    """A states file (`game_*.jsonl`, `*.sN.actions.jsonl`), plain or gzipped as `<name>.gz`
    (v7 gzips its states once packed; scripts/compress_trajectories.py gzips older runs'), read
    as the same text either way."""
    if path.name.endswith(".gz"):
        return gzip.open(path, "rb" if binary else "rt")
    return open(path, "rb" if binary else "r")  # the caller closes it


def _text_size(path: Path) -> int:
    """The uncompressed size of a states file (gzip's trailer holds it, mod 2**32), so shards
    rotate at the same matches whether the states are gzipped or not."""
    if not path.name.endswith(".gz"):
        return path.stat().st_size
    with path.open("rb") as f:
        f.seek(-4, 2)
        return int.from_bytes(f.read(4), "little")


def frame_slice(path: Path, limit: int) -> bytes:
    """The first `limit` records of a JSONL stream (line i is frame i)."""
    out = []
    with open_state(path, binary=True) as f:
        for line in f:
            if not line.strip():
                continue
            out.append(line if line.endswith(b"\n") else line + b"\n")
            if len(out) >= limit:
                break
    return b"".join(out)


def perspective_physics(traj: Path, player_id: int, limit: int) -> bytes:
    """The states as seen BY `player_id`: `is_local` true for that car, false for the rest.

    Each perspective needs its own `.physics`, not a shared copy: the loader cross-checks the
    stream's local car against the index entry's `player_id` and raises "Physical states belong
    to another perspective" otherwise. Streamed into the shard as bytes, never written to disk.
    """
    out: list[str] = []
    with open_state(traj) as src:
        for line in src:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not isinstance(rec, dict) or "cars" not in rec:
                continue  # drop the meta header: a .physics stream is frames only
            for car in rec["cars"]:
                car["is_local"] = car["player_id"] == player_id
            out.append(json.dumps(rec))
            if len(out) >= limit:
                break
    return ("\n".join(out) + "\n").encode()


def count_frames(path: Path) -> int:
    """Frame records in a trajectory, skipping the `meta` header."""
    n = 0
    with open_state(path) as fh:
        for line in fh:
            line = line.strip()
            if line and '"cars"' in line:
                n += 1
    return n


def read_meta(path: Path) -> dict:
    with open_state(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if isinstance(rec, dict) and "meta" in rec and "cars" not in rec:
                return rec["meta"]
            return {}
    return {}


class ShardWriter:
    """Size-bounded shards that never split a match: the size check happens between matches, so
    one oversized match makes one oversized shard rather than a broken one."""

    def __init__(self, out_dir: Path, max_bytes: int, prefix: str = "dataset"):
        self.out_dir = out_dir
        self.max_bytes = max_bytes
        self.prefix = prefix
        self.index = 0
        self.tar: tarfile.TarFile | None = None
        self.written = 0
        self.entries: list[dict] = []
        self.shards: list[str] = []

    @property
    def name(self) -> str:
        return f"{self.prefix}_{self.index:04d}.tar"

    def _open(self) -> None:
        if self.tar is None:
            self.tar = tarfile.open(self.out_dir / self.name, "w")  # noqa: SIM115 (closed by close())
            self.shards.append(self.name)
            logger.info("opened shard %s", self.name)

    def maybe_rotate(self, incoming_bytes: int) -> None:
        if self.tar is not None and self.written and self.written + incoming_bytes > self.max_bytes:
            self.close()
            self.index += 1
            self.written = 0

    def add_bytes(self, arcname: str, payload: bytes) -> None:
        self._open()
        assert self.tar is not None
        info = tarfile.TarInfo(arcname)
        info.size = len(payload)
        self.tar.addfile(info, io.BytesIO(payload))
        self.written += len(payload)

    def close(self) -> None:
        if self.tar is not None:
            self.tar.close()
            logger.info("closed shard %s (%.2f GB)", self.name, self.written / 1e9)
            self.tar = None


def pack_match(
    writer: ShardWriter, traj: Path, states_dir: Path, *, fps: int, compress: bool = True
) -> str | None:
    """Write one match's perspectives and their index entries; returns why it was skipped."""
    stem = traj.name.removesuffix(".gz").removesuffix(".jsonl")
    meta = read_meta(traj)
    roster = {r["slot"]: r for r in (meta.get("roster") or [])}
    if not roster:
        return (
            f"{stem}: trajectory has no roster in its meta header -- regenerate with a "
            "current rlsynth so slots map to player ids"
        )
    gz = ".gz" if traj.name.endswith(".gz") else ""
    actions = {slot: states_dir / f"{stem}.s{slot}.actions.jsonl{gz}" for slot in sorted(roster)}
    if any(not p.exists() for p in actions.values()):
        return f"{stem}: missing action stream(s) -- generate with `rlsynth gen --actions`"
    frames = count_frames(traj)
    if frames <= 0:
        return f"{stem}: no frames"
    # The profile is part of every name (engine v7): a mix of two profiles' runs both start at
    # seed 1, and v6's bare `synthetic-game_0001` made the loader merge, and so drop, those matches.
    stem = f"{meta['game_profile']}_{stem}" if meta.get("engine") else stem
    match_id = trajectory_id = f"synthetic-{stem}"
    writer.maybe_rotate(_text_size(traj) * len(roster))
    for slot in sorted(roster):
        key = f"{stem}_s{slot}"
        player_id = roster[slot]["player_id"]
        writer.add_bytes(f"{key}.jsonl", frame_slice(actions[slot], frames))
        physics = perspective_physics(traj, player_id, frames)
        if compress:  # mtime=0: the same match always packs to the same bytes
            writer.add_bytes(f"{key}.physics.gz", gzip.compress(physics, 6, mtime=0))
        else:
            writer.add_bytes(f"{key}.physics", physics)
        writer.entries.append(
            {
                "key": key,
                "shard": writer.name,
                "frames": frames,
                # Every loader recomputes fps = frames / duration and drops the recording unless
                # that divides its target_fps exactly.
                "duration": frames / fps,
                "audio_duration": 0.0,
                "n_actions": frames,
                "has_physics": True,
                "physics_coverage": 1.0,
                "split": "train",
                "gi_metadata": {
                    "match_id": match_id,
                    "run_id": match_id,
                    "arena": ARENA,
                    "team": roster[slot]["team"],
                    "player_id": player_id,
                    "match_size": len(roster),
                    "fps": fps,
                    # Zero rather than a lie: there is no video, and a plausible 1280x720 would
                    # tell a video loader it could open one.
                    "width": 0,
                    "height": 0,
                    "n_chunks": 1,
                    "media_duration_seconds": frames / fps,
                    "trajectory_id": trajectory_id,
                    "chunk_index": 0,
                    "chunk_first_frame": 0,
                    "game_mouse_sensitivities": {},
                    "anchors": [],
                    "synthetic": {
                        "world_profile": meta.get("world_profile"),
                        "game_profile": meta.get("game_profile"),
                        "seed": meta.get("seed"),
                        "roster": meta.get("roster"),
                        "action_space": meta.get("action_space"),
                    },
                },
            }
        )
    return None


def pack(
    states: Path,
    out: Path,
    *,
    max_shard_gb: float = 2.0,
    fps: int = 20,
    workers: int = 1,
    worker: int = 0,
    shard_prefix: str = "dataset",
    index_name: str = "index.json",
    compress: bool = True,
) -> int:
    """One packer: this worker's share of `states` -> shards + `index_name` under `out`."""
    out.mkdir(parents=True, exist_ok=True)
    trajectories = sorted(
        p
        for p in states.glob("game_*.jsonl*")
        if p.name.endswith((".jsonl", ".jsonl.gz")) and ".actions." not in p.name
    )
    # Deterministic round-robin over a sorted list: the union across workers is the whole set.
    trajectories = trajectories[worker::workers]
    if not trajectories:
        logger.error("pack: no trajectories in %s for worker %d/%d", states, worker, workers)
        return 2
    writer = ShardWriter(out, int(max_shard_gb * 1e9), prefix=shard_prefix)
    skipped = [
        r
        for traj in trajectories
        if (r := pack_match(writer, traj, states, fps=fps, compress=compress))
    ]
    writer.close()
    index = {"total_samples": len(writer.entries), "entries": writer.entries}
    (out / index_name).write_text(json.dumps(index, indent=1) + "\n")
    matches = len({e["gi_metadata"]["match_id"] for e in writer.entries})
    logger.info(
        "wrote %d entries (%d matches) across %d shard(s) -> %s",
        len(writer.entries),
        matches,
        len(writer.shards),
        out,
    )
    if skipped:
        # Never silent: a match dropped here is a match the training run will not see.
        logger.warning("skipped %d match(es):", len(skipped))
        for line in skipped[:10]:
            logger.warning("  %s", line)
    return 0


def combine_indices(directory: Path, output_name: str = "index.json") -> int:
    """Merge every `*_index.json` in `directory` into `output_name`, in sorted file order."""
    entries: list[dict] = []
    total = 0
    for f in sorted(directory.glob("*_index.json")):
        data = json.loads(f.read_text())
        entries.extend(data["entries"])
        total += data["total_samples"]
    (directory / output_name).write_text(
        json.dumps({"total_samples": total, "entries": entries}, indent=2)
    )
    return len(entries)


def _pack_worker(kwargs: dict) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    return pack(**kwargs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--states",
        type=Path,
        required=True,
        help="directory of rlsynth trajectories (game_*.jsonl) and their "
        "*.sN.actions.jsonl streams",
    )
    ap.add_argument("--out", type=Path, required=True, help="output shards directory")
    ap.add_argument(
        "--max-shard-gb",
        type=float,
        default=2.0,
        help="rotate to a new shard past this size; a match is never split",
    )
    ap.add_argument(
        "--fps",
        type=int,
        default=20,
        help="frames per second of the states; the index's duration derives from it",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel packer processes; >1 writes part<k>_* shards and merges the "
        "indices into --index-name",
    )
    ap.add_argument(
        "--plain",
        action="store_true",
        help="write the physics member uncompressed (`<key>.physics`, as v6 did)",
    )
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    common = {
        "states": a.states,
        "out": a.out,
        "max_shard_gb": a.max_shard_gb,
        "fps": a.fps,
        "compress": not a.plain,
    }
    if a.workers <= 1:
        return pack(**common)
    jobs = [
        dict(
            common,
            workers=a.workers,
            worker=k,
            shard_prefix=f"part{k}",
            index_name=f"part{k}_index.json",
        )
        for k in range(a.workers)
    ]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        codes = pool.map(_pack_worker, jobs, chunksize=1)
    if any(codes):
        logger.error("a packer failed (exit codes %s)", codes)
        return 1
    n = combine_indices(a.out)
    logger.info("merged %d entries into %s", n, a.out / "index.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
