"""Convert the public Rocket Science release into the shard layout our loaders read.

The release stores a match as ~4 s chunks, `{match_id}_c{chunk:05d}.{meta.json, p{i}.mp4,
p{i}.jsonl, p{i}.physics.jsonl}` (AV1 720p 20 fps, one perspective per player, raw per-client
physics), with one index entry per match. The output is what the internal pipeline (format, then
build_physics_dataset.py + label_physics_dataset.py) produced from the internal dumps: per
recording `{key}.mp4` (576p x264, causal), `{key}.jsonl` and `{key}.physics.jsonl` (the
match-level merged and labelled stream, `is_local` marking the recording's own car), keyed
`md5(content_id)[:6]_{content_id}` like the internal data, with a match's perspectives
adjacent in player_id order. One release shard -> one output shard of the same name plus
its `_index.json`; existing outputs are skipped.

    uv run --no-sync python packages/data/scripts/format_rocket_science_to_webdataset.py \\
        --input-dir  $DATA_ROOT/rocket_science_v1/hf/test \\
        --output-dir $DATA_ROOT/rocket_science_v1/test \\
        [--shards dataset_00000.tar ...] [--limit-matches N]

Afterwards: combine_indices.py on the output dir.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tqdm

sys.path.insert(
    0, str(Path(__file__).resolve().parents[3] / "packages/physical_world_model/scripts")
)
from build_physics_dataset import coverage, merge_match, render_for_player
from label_physics_dataset import label_match

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


TARGET_FPS = 20
TARGET_HEIGHT = 576


def get_video_metadata(path: str) -> dict:
    """{"duration": seconds, "frames": count} of an mp4's first video stream (ffprobe)."""
    probe = lambda *extra: json.loads(
        subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", *extra, path],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    stream = next(s for s in probe()["streams"] if s.get("codec_type") == "video")
    duration = float(stream.get("duration", 0.0))
    frames = stream.get("nb_frames")
    if frames in (None, "N/A"):  # count them (slower)
        frames = probe("-count_frames", "-select_streams", "v:0")["streams"][0]["nb_read_frames"]
    return {"duration": duration, "frames": int(frames)}


def process_video(chunks: list[tuple[int, Path]], output_path: str) -> bool:
    """Concatenate video chunks with ffmpeg into one causal x264 mp4 at TARGET_HEIGHT."""
    chunks.sort(key=lambda x: x[0])
    file_list_path = os.path.abspath(f"{output_path}_list.txt")
    try:
        with open(file_list_path, "w") as f:
            for _, path in chunks:
                safe_path = str(path).replace("'", "'\\''")
                f.write(f"file '{safe_path}'\n")
                # The video stream's own duration, so the concat demuxer places the next
                # segment exactly where this one ends.
                duration = get_video_metadata(str(path))["duration"]
                if duration > 0:
                    f.write(f"duration {duration}\n")
        cmd = [
            *("ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", file_list_path, "-map", "0:v:0"),
            # select picks frames by index (no duplicates at chunk boundaries), setpts retimes
            *("-vf", f"scale=-2:{TARGET_HEIGHT},select=not(mod(n\\,1)),setpts=N/TB/{TARGET_FPS}"),
            *("-r", str(TARGET_FPS), "-c:v", "libx264"),
            # Causal: no lookahead, no reordering or B-frames
            *("-x264-params", "rc-lookahead=0", "-tune", "zerolatency", "-bf", "0"),
            str(output_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.error(f"ffmpeg failed ({result.returncode}) for {output_path}:\n{result.stderr}")
            return False
        return True
    finally:
        if os.path.exists(file_list_path):
            os.remove(file_list_path)


def merge_action_chunks(json_chunks: list[tuple[int, Path]]) -> str:
    """The chunks' action JSONL, in chunk order, as one string."""
    json_chunks.sort(key=lambda x: x[0])
    if [idx for idx, _ in json_chunks] != list(range(len(json_chunks))):
        raise ValueError(f"action chunks are not contiguous: {[i for i, _ in json_chunks]}")
    merged = ""
    for _, path in json_chunks:
        content = path.read_text(encoding="utf-8")
        merged += content if not content or content.endswith("\n") else content + "\n"
    return merged


def recording_key(content_id: int) -> str:
    cid = str(content_id)
    return hashlib.md5(cid.encode()).hexdigest()[:6] + "_" + cid


def chunk_path(tmp: Path, match_id: str, chunk: int, member: str) -> Path:
    return tmp / f"{match_id}_c{chunk:05d}.{member}"


def check_meta(tmp: Path, entry: dict) -> None:
    """The p{i} members are in the index's perspective order: verify against meta.json."""
    player_ids = [p["player_id"] for p in entry["perspectives"]]
    for chunk in entry["chunk_indices"]:
        meta = json.loads(chunk_path(tmp, entry["match_id"], chunk, "meta.json").read_text())
        if meta["player_ids"] != player_ids:
            raise ValueError(
                f"{entry['match_id']} chunk {chunk}: meta player_ids {meta['player_ids']} != "
                f"index {player_ids}"
            )


def convert_perspective(
    tmp: Path, entry: dict, i: int
) -> tuple[bytes, str, list[dict | None], dict]:
    """One perspective's chunks -> (mp4 bytes, actions jsonl, raw physics records, ffprobe meta)."""
    match_id = entry["match_id"]
    chunks = [
        (pos, chunk_path(tmp, match_id, c, f"p{i}.mp4"))
        for pos, c in enumerate(entry["chunk_indices"])
    ]
    out_path = tmp / f"{match_id}_p{i}.mp4"
    if not process_video(chunks, str(out_path)):
        raise RuntimeError(f"ffmpeg failed for {match_id} p{i}")
    meta = get_video_metadata(str(out_path))
    video = out_path.read_bytes()
    out_path.unlink()

    actions = merge_action_chunks(
        [
            (pos, chunk_path(tmp, match_id, c, f"p{i}.jsonl"))
            for pos, c in enumerate(entry["chunk_indices"])
        ]
    )
    physics: list[dict | None] = []
    for c in entry["chunk_indices"]:
        lines = chunk_path(tmp, match_id, c, f"p{i}.physics.jsonl").read_text().splitlines()
        physics.extend(json.loads(line) for line in lines)
    return video, actions, physics, meta


def add_bytes(tar: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    tar.addfile(info, io.BytesIO(payload))


def convert_match(
    tmp: Path,
    entry: dict,
    pool: ThreadPoolExecutor,
    out: tarfile.TarFile,
    shard: str,
    totals: dict[str, int],
) -> list[dict]:
    """Transcode a match's perspectives, merge + label their physics, write it. Index entries."""
    match_id = entry["match_id"]
    n_chunks = len(entry["chunk_indices"])
    if entry["chunk_indices"] != list(range(n_chunks)):
        logger.warning(f"{match_id}: chunk_indices not contiguous, skipping")
        totals["skipped_matches"] += 1
        return []
    check_meta(tmp, entry)
    perspectives = entry["perspectives"]
    converted = list(
        pool.map(lambda i: convert_perspective(tmp, entry, i), range(len(perspectives)))
    )

    for p, (_, actions, physics, meta) in zip(perspectives, converted):
        n_lines = actions.count("\n")
        if n_lines != len(physics):
            raise ValueError(
                f"{match_id} player {p['player_id']}: {n_lines} actions, {len(physics)} "
                "physics records"
            )
        # The last chunk's video may run a frame short of its action lines (kept, as in the
        # internal data); more than that and the recording is dropped like format_medal does.
        if meta["frames"] < n_lines - 1:
            logger.warning(
                f"{match_id}: {meta['frames']} video frames for {n_lines} actions, skipping"
            )
            totals["skipped_matches"] += 1
            return []

    merged, counts = merge_match(
        {p["player_id"]: physics for p, (_, _, physics, _) in zip(perspectives, converted)}
    )
    for name, value in counts.items():
        totals[f"merge_{name}"] += value
    for name, value in label_match(merged).items():
        totals[f"label_{name}"] += value

    entries = []
    order = sorted(range(len(perspectives)), key=lambda i: perspectives[i]["player_id"])
    for i in order:
        p = perspectives[i]
        video, actions, _, meta = converted[i]
        key = recording_key(p["content_id"])
        rendered = render_for_player(merged, p["player_id"])
        add_bytes(out, f"{key}.mp4", video)
        add_bytes(out, f"{key}.jsonl", actions.encode())
        add_bytes(out, f"{key}.physics.jsonl", rendered.encode())
        cov = coverage(rendered)
        entries.append(
            {
                **meta,
                "key": key,
                "n_actions": actions.count("\n"),
                "shard": shard,
                "has_physics": cov > 0,
                "physics_coverage": cov,
                "gi_metadata": {
                    "match_id": match_id,
                    "arena": entry["arena"],
                    "team": p["team"],
                    "player_id": p["player_id"],
                    "match_size": entry["n_players"],
                    "content_id": p["content_id"],
                    "n_chunks": n_chunks,
                    "fps": p["fps"],
                    "recording_offset_sec": p["recording_offset_sec"],
                    "anchors": p["anchors"],
                },
            }
        )
    totals["matches"] += 1
    return entries


def convert_shard(
    input_dir: Path, output_dir: Path, shard: str, workers: int, limit: int | None
) -> None:
    output_tar = output_dir / shard
    output_index = output_dir / f"{Path(shard).stem}_index.json"
    if output_tar.exists() and output_index.exists():
        logger.info(f"{shard}: output exists, skipping")
        return

    index = json.load(open(input_dir / "index.json"))
    entries = [e for e in index["entries"] if e["shard"] == shard]
    if limit is not None:
        entries = entries[:limit]
    logger.info(f"{shard}: {len(entries)} matches")

    totals: dict[str, int] = defaultdict(int)
    out_entries: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        t0 = time.time()
        with tarfile.open(input_dir / shard, "r|") as src:
            src.extractall(tmp, filter=tarfile.data_filter)
        logger.info(f"{shard}: extracted in {time.time() - t0:.0f}s")

        output_dir.mkdir(parents=True, exist_ok=True)
        partial = output_tar.with_suffix(".tar.partial")
        with ThreadPoolExecutor(workers) as pool, tarfile.open(partial, "w") as out:
            for entry in tqdm.tqdm(entries, desc=shard):
                out_entries.extend(convert_match(tmp, entry, pool, out, shard, totals))
        partial.rename(output_tar)

    with open(output_index, "w") as f:
        json.dump({"total_samples": len(out_entries), "entries": out_entries}, f, indent=2)
    logger.info(f"{shard}: {dict(totals)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input-dir", required=True, type=Path, help="Release split dir")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--shards", nargs="*", default=None, help="Shard names (default: all)")
    parser.add_argument("--limit-matches", type=int, default=None, help="Per shard (smoke runs)")
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.getenv("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)),
        help="Concurrent ffmpeg processes",
    )
    args = parser.parse_args()

    shards = sorted(p.name for p in args.input_dir.glob("dataset_*.tar"))
    if args.shards is not None:
        shards = [s for s in shards if s in args.shards]
    for shard in shards:
        convert_shard(args.input_dir, args.output_dir, shard, args.workers, args.limit_matches)


if __name__ == "__main__":
    main()
