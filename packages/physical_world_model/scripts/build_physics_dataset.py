"""Build the merged-physics dataset in one pass: raw physics dump + video-only shards -> shards.

Every recording of the output carries video + actions verbatim plus a `<key>.physics.jsonl`
member holding the match-level MERGED state stream, `is_local` marking that recording's own
car. No temporary files anywhere: each invocation owns a slice of the output shards and

  1. streams the WHOLE raw dump (physics_XX.tar.gz.part-*, gzip so sequential-only, members
     scrambled; one `physics/<params>/<key>_<chunk>.jsonl` per 4-second chunk) as a rolling
     filter, keeping in RAM only the chunks of ITS shards' keys - a key's chunks all live in
     its own 2-hex prefix archive, so each key is assembled (chunks concatenated in order,
     null-padded, line count forced to the index's `frames`) the moment its prefix ends.
     RAM peaks at the slice's assembled streams: ~8 GB per owned shard;

  2. streams its video-only shards (sharded by sha1(match_id)[:2], a match's four recordings
     adjacent) and writes each final shard directly: members copied verbatim in order, each
     match's four client streams merged and re-rendered per recording after its members; the
     per-shard index gains `has_physics` and `physics_coverage` per entry.

MERGE - every recording is one client's own simulation of the shared match, and a client only
knows its OWN car at the current time: remote cars run ~2 frames (~100 ms) behind through
netcode interpolation (measured: own-vs-remote view of the same car disagrees by a median
96 uu, dropping to 38 uu after shifting the remote trace 2 frames forward). A single
recording is therefore internally time-skewed, and it goes fully stale for ~3 s around its
own player's demolition (death cam freezes the whole export, while the other clients keep
simulating). The merged stream takes, per frame: each car from the client that OWNS it
(freshest, uninterpolated), falling back to the primary client while the owner's export is
stale or glitched; game + ball whole from the primary client = the lowest-player_id usable
client (one consistent object beats per-field mixing, which is meaningless for quaternions).
When NO client is usable - a goal replay freezes every client at once - the frame repeats the
last live merged frame plus a `"replay": true` marker, so the freeze-based replay cut stays
frame-exact. Death cams freeze one client only: those spans stay live instead of being
miscut as replays.

    uv run --no-sync python packages/physical_world_model/scripts/build_physics_dataset.py \\
        --physics-dir $DATA_ROOT/role_data_physics_20260603 \\
        --dataset-dir $DATA_ROOT/role_multi_260605_576p_20fps_resharded_train \\
        --output-dir  $DATA_ROOT/role_multi_260605_576p_20fps_physics_train_merged \\
        [--shards dataset_00.tar ...] [--limit-matches N]

After the full run: combine_indices.py on the output dir, then
scripts/label_physics_dataset.py to bake the event labels in.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import io
import json
import logging
import os
import tarfile
from collections import defaultdict
from pathlib import Path

from data.physical_states import MIN_REPLAY_FRAMES, N_CARS, _is_unusable, order_cars

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

LINES_PER_CHUNK = 80  # fps 20 * chunk_duration 4.0
NULL_LINE = "null"


# --- merge ---------------------------------------------------------------------------------


def stale_mask(records: list[dict | None]) -> list[bool]:
    """True where the client's export is unusable: an invalid record, or inside a run of
    >= MIN_REPLAY_FRAMES bit-identical repeats (goal replay or own death cam). As in
    live_frame_indices, the first frame of a run - the original - stays usable."""
    n = len(records)
    invalid = [r is None or _is_unusable(r) for r in records]
    frozen = [False] + [
        not invalid[t] and not invalid[t - 1] and records[t] == records[t - 1] for t in range(1, n)
    ]
    stale = list(invalid)
    t = 0
    while t < n:
        if frozen[t]:
            run_start = t
            while t < n and frozen[t]:
                t += 1
            if t - run_start >= MIN_REPLAY_FRAMES:
                for u in range(run_start, t):
                    stale[u] = True
        else:
            t += 1
    return stale


def merge_match(
    recordings: dict[int, list[dict | None]],
) -> tuple[list[dict | None], dict[str, int]]:
    """{player_id: records} -> merged records (is_local unset; see `render_for_player`) +
    counters."""
    pids = sorted(recordings)
    n = min(len(records) for records in recordings.values())
    stale = {pid: stale_mask(records[:n]) for pid, records in recordings.items()}

    counts = {"frames": n, "replay": 0, "invalid": 0, "fallback_car_frames": 0}
    merged_records: list[dict | None] = []
    last_live: dict | None = None
    for t in range(n):
        usable = [pid for pid in pids if not stale[pid][t]]
        if not usable:
            if last_live is None:
                counts["invalid"] += 1
                merged_records.append(None)
            else:
                # Repeat the last live merged frame: the freeze-based replay cut then sees
                # merged replays exactly as it sees single-recording ones.
                counts["replay"] += 1
                merged_records.append({"replay": True, **last_live})
            continue

        primary = recordings[usable[0]][t]
        by_pid = {
            pid: {car["player_id"]: car for car in recordings[pid][t]["cars"]} for pid in usable
        }
        cars = []
        for car in order_cars(primary["cars"]):
            owner = car["player_id"]
            source = owner if owner in usable else usable[0]
            if source != owner:
                counts["fallback_car_frames"] += 1
            cars.append(dict(by_pid[source][owner]))
        last_live = {"game": primary["game"], "ball": primary["ball"], "cars": cars}
        merged_records.append(last_live)
    return merged_records, counts


def render_for_player(merged_records: list[dict | None], player_id: int) -> str:
    """Merged records -> one recording's `<key>.physics.jsonl` payload: the shared merged
    stream with `is_local` marking this recording's own car."""
    lines = []
    for record in merged_records:
        if record is None:
            lines.append("null")
            continue
        out = dict(record)
        out["cars"] = [{**car, "is_local": car["player_id"] == player_id} for car in record["cars"]]
        lines.append(json.dumps(out))
    return "\n".join(lines) + "\n"


# --- dump scan: assemble this slice's per-POV streams in RAM -------------------------------


class _ConcatFileReader:
    """Read a sequence of files as one contiguous stream (for multi-part tar.gz dumps)."""

    def __init__(self, paths: list[str]):
        self.paths = paths
        self.i = 0
        self.f = open(self.paths[0], "rb") if paths else None  # noqa: SIM115 - a rolling handle

    def read(self, n: int = -1) -> bytes:
        if self.f is None:
            return b""
        out = b""
        while n < 0 or len(out) < n:
            chunk = self.f.read(n if n < 0 else n - len(out))
            if chunk:
                out += chunk
                if n < 0:
                    continue
                if len(out) == n:
                    break
            else:
                self.f.close()
                self.i += 1
                if self.i >= len(self.paths):
                    self.f = None
                    break
                self.f = open(self.paths[self.i], "rb")  # noqa: SIM115
        return out


def assemble_key(entry: dict, chunks: dict[int, bytes], report: dict) -> str:
    """Concatenate a key's chunks in order, null-padding to exactly entry['frames'] lines."""
    frames = entry["frames"]
    n_chunks = entry.get("gi_metadata", {}).get("n_chunks")
    if n_chunks is None:
        n_chunks = (frames + LINES_PER_CHUNK - 1) // LINES_PER_CHUNK

    lines: list[str] = []
    n_missing = 0
    for chunk_idx in range(n_chunks):
        payload = chunks.get(chunk_idx)
        if payload is None:
            n_missing += 1
            remaining = frames - len(lines)
            lines.extend([NULL_LINE] * min(LINES_PER_CHUNK, max(remaining, 0)))
        else:
            lines.extend(payload.decode().splitlines())

    if len(lines) < frames:
        report["n_padded"] += 1
        lines.extend([NULL_LINE] * (frames - len(lines)))
    elif len(lines) > frames:
        report["n_truncated"] += 1
        lines = lines[:frames]

    report["keys_absent" if n_missing == n_chunks else
           "keys_partial" if n_missing else "keys_full"] += 1  # fmt: skip
    report["missing_chunks"] += n_missing
    return "\n".join(lines) + "\n"


def scan_dump(physics_dir: Path, entry_of: dict[str, dict]) -> dict[str, str]:
    """One rolling pass over the whole dump; returns {key: assembled stream} for the wanted
    keys only - everything else is discarded as it flies past. A key's chunks all live in its
    own key[:2] prefix archive, so keys are assembled (and their chunks freed) per prefix."""
    report = {k: 0 for k in
              ("keys_full", "keys_partial", "keys_absent", "n_padded", "n_truncated", "missing_chunks")}  # fmt: skip
    by_prefix: dict[str, set[str]] = defaultdict(set)
    for key in entry_of:
        by_prefix[key[:2]].add(key)

    streams: dict[str, str] = {}
    for prefix in sorted(by_prefix):
        wanted = by_prefix[prefix]
        parts = sorted(glob.glob(str(physics_dir / f"physics_{prefix}.tar.gz.part-*")))
        chunks: dict[str, dict[int, bytes]] = defaultdict(dict)
        if parts:
            stream = gzip.GzipFile(fileobj=_ConcatFileReader(parts))  # type: ignore[arg-type]
            with tarfile.open(fileobj=stream, mode="r|") as tar:
                for member in tar:
                    if not member.isfile() or not member.name.endswith(".jsonl"):
                        continue
                    stem = os.path.basename(member.name)[: -len(".jsonl")]
                    key, _, chunk_idx = stem.rpartition("_")
                    if key not in wanted or not chunk_idx.isdigit():
                        continue
                    f_obj = tar.extractfile(member)
                    assert f_obj is not None
                    chunks[key][int(chunk_idx)] = f_obj.read()
        else:
            logger.warning(f"no physics tar for prefix {prefix}")
        for key in sorted(wanted):
            streams[key] = assemble_key(entry_of[key], chunks.get(key, {}), report)
    logger.info(f"dump scan: {report}")
    return streams


# --- build: video-only shards + in-RAM streams -> final shards -----------------------------


def add_bytes(tar: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    tar.addfile(info, io.BytesIO(payload))


def coverage(payload: str) -> float:
    lines = payload.splitlines()
    return 1.0 - sum(line == NULL_LINE for line in lines) / max(len(lines), 1)


def match_physics(
    keys: list[str], pid_of: dict[str, int], streams: dict[str, str], totals: dict[str, int]
) -> dict[str, str]:
    """One match's per-POV streams (consumed from the RAM slice) -> {key: merged payload}."""
    records = {key: [json.loads(line) for line in streams.pop(key).splitlines()] for key in keys}
    if len(keys) == N_CARS:
        merged, counts = merge_match({pid_of[key]: records[key] for key in keys})
        for name, value in counts.items():
            totals[name] += value
        totals["matches"] += 1
        return {key: render_for_player(merged, pid_of[key]) for key in keys}
    # Incomplete match: each recording keeps its own raw client stream (the loaders skip it).
    totals["unmerged_matches"] += 1
    return {key: render_for_player(records[key], pid_of[key]) for key in keys}


def write_match(
    out: tarfile.TarFile,
    members: list[tuple[str, bytes]],
    keys: list[str],
    physics: dict[str, str],
    entry_of: dict[str, dict],
) -> None:
    """Write one match: members verbatim, each recording's physics after its own members."""
    last_of = {key: max(i for i, (n, _) in enumerate(members) if n.split(".", 1)[0] == key)
               for key in keys}  # fmt: skip
    for i, (name, payload) in enumerate(members):
        add_bytes(out, name, payload)
        key = name.split(".", 1)[0]
        if last_of[key] == i:
            add_bytes(out, f"{key}.physics.jsonl", physics[key].encode())
            cov = coverage(physics[key])
            entry_of[key]["has_physics"] = cov > 0
            entry_of[key]["physics_coverage"] = cov


def build_shard(
    dataset_dir: Path,
    out_dir: Path,
    shard: str,
    streams: dict[str, str],
    limit: int | None,
) -> dict[str, int]:
    index_path = dataset_dir / f"{Path(shard).stem}_index.json"
    index = json.loads(index_path.read_text())
    entry_of = {e["key"]: e for e in index["entries"]}
    pid_of = {e["key"]: e["gi_metadata"]["player_id"] for e in index["entries"]}
    match_of = {e["key"]: e["gi_metadata"]["match_id"] for e in index["entries"]}

    totals: dict[str, int] = defaultdict(int)
    with tarfile.open(dataset_dir / shard, "r|") as src, tarfile.open(out_dir / shard, "w") as out:
        members: list[tuple[str, bytes]] = []
        keys: list[str] = []
        current: str | None = None
        for member in src:
            if not member.isfile():
                continue
            name = os.path.basename(member.name)
            if name.endswith((".physics", ".physics.jsonl")):  # rebuilt from the dump
                continue
            key = name.split(".", 1)[0]
            match_id = match_of.get(key)
            if match_id is None:
                logger.warning(f"{name} not in index, dropped")
                continue
            if current is not None and match_id != current:
                write_match(
                    out, members, keys, match_physics(keys, pid_of, streams, totals), entry_of
                )
                members, keys = [], []
                if limit is not None and totals["matches"] >= limit:
                    current = None
                    break
            current = match_id
            if key not in keys:
                keys.append(key)
            f_obj = src.extractfile(member)
            assert f_obj is not None
            members.append((name, f_obj.read()))
        if members and current is not None:
            write_match(out, members, keys, match_physics(keys, pid_of, streams, totals), entry_of)

    with open(out_dir / index_path.name, "w") as f:
        json.dump(index, f, indent=2)
    return dict(totals)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--physics-dir", required=True, type=Path, help="Raw physics dump dir")
    parser.add_argument("--dataset-dir", required=True, type=Path, help="Video-only shards")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--shards", nargs="*", default=None, help="Shard names (default: all)")
    parser.add_argument("--limit-matches", type=int, default=None, help="Per shard (smoke runs)")
    args = parser.parse_args()

    shards = sorted(p.name for p in args.dataset_dir.glob("dataset_*.tar"))
    if args.shards is not None:
        shards = [s for s in shards if s in args.shards]
    shards = [s for s in shards if not (args.output_dir / s).exists()]
    if not shards:
        logger.info("all shards exist, nothing to do")
        return

    entry_of: dict[str, dict] = {}
    for shard in shards:
        for e in json.loads((args.dataset_dir / f"{Path(shard).stem}_index.json").read_text())[
            "entries"
        ]:
            entry_of[e["key"]] = e
    logger.info(f"{len(shards)} shards, {len(entry_of)} recordings to assemble")

    streams = scan_dump(args.physics_dir, entry_of)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for shard in shards:
        totals = build_shard(args.dataset_dir, args.output_dir, shard, streams, args.limit_matches)
        logger.info(f"{shard}: {totals}")


if __name__ == "__main__":
    main()
