"""Write the fixed clip lists the evals score (`neural_renderer/eval_clips/<name>.json`).

The paper's metrics passes drew their clips at random per rank and loader worker (seed 38,
2 workers, each rank's batches alternating between them), so which clips were scored depended
on the world size and the batch size. This replays that draw for the paper's geometry, 16 ranks
x 5 batches of 3, without decoding any video, and writes the 240 windows as a list ordered so
that `clips[r::16]` is rank r's clips in batch order: a 16-GPU, batch-3 eval under the list sees
exactly the batches the paper's did, and any other geometry still scores the same 240 clips.

    test   the paper's 240 test windows (Tables 1-3)
    val    240 windows drawn by the same loader (one stream, at most 3 per recording) from the
           test recordings of the matches none of the `test` windows comes from (no recording,
           and no other perspective of one, is shared): the held-out split the DSWM's cache
           re-noise level is chosen on (appg_cache_noise.py)

    python scripts/build_eval_clips.py [--workers 32]
"""

import argparse
import json
import multiprocessing
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from data import unified_dataset
from data.unified_dataset import UnifiedDataset
from neural_renderer.metrics import EVAL_CLIPS_DIR, create_metrics_dataloader, eval_config
from training.distributed_utils import DistributedSettings

WORLD_SIZE, BATCH_SIZE, N_BATCHES = 16, 3, 5  # the paper's: 16 GPUs, 57,600 frames of 240
VAL_CLIPS_PER_RECORDING = 3
_DATASET: UnifiedDataset | None = None  # handed to the forked replay processes


def _replay(job: tuple[int, int, int, int, int]) -> list[tuple[str, int]]:
    """The first `count` clips loader worker `worker` of rank `rank` yields, video unread."""
    rank, world_size, worker, num_workers, count = job
    ingest = UnifiedDataset._ingest_member

    def skip_video(self, uncut, key, ext, f_obj):
        if ext in self.video_extensions:
            uncut.video_bytes = b""  # present, never read or decoded
        else:
            ingest(self, uncut, key, ext, f_obj)

    with (
        mock.patch.object(UnifiedDataset, "_ingest_member", skip_video),
        mock.patch.object(
            UnifiedDataset, "_decode_member", lambda self, m: {"metadata": m.metadata}
        ),
        mock.patch.object(
            unified_dataset,
            "get_distributed_settings",
            lambda: DistributedSettings(device=0, rank=rank, world_size=world_size),
        ),
        mock.patch.object(
            unified_dataset,
            "get_worker_info",
            lambda: SimpleNamespace(id=worker, num_workers=num_workers),
        ),
    ):
        samples = islice(iter(_DATASET), count)
        return [(s["metadata"].key, s["metadata"].frame_indices[0]) for s in samples]


def draw(dataset: UnifiedDataset, num_workers: int, processes: int) -> list[tuple[str, int]]:
    """The clips the paper's loader geometry draws from `dataset`, as a list (see above)."""
    global _DATASET
    _DATASET = dataset
    # Batch b of a rank comes from worker b % num_workers, its (b // num_workers)-th batch.
    jobs = [
        (rank, WORLD_SIZE, w, num_workers, len(range(w, N_BATCHES, num_workers)) * BATCH_SIZE)
        for rank in range(WORLD_SIZE)
        for w in range(num_workers)
    ]
    with multiprocessing.get_context("fork").Pool(processes) as pool:
        streams = dict(zip([(job[0], job[2]) for job in jobs], pool.map(_replay, jobs)))
    per_rank = [
        [
            clip
            for b in range(N_BATCHES)
            for clip in streams[rank, b % num_workers][
                (b // num_workers) * BATCH_SIZE : (b // num_workers + 1) * BATCH_SIZE
            ]
        ]
        for rank in range(WORLD_SIZE)
    ]
    return [list(per_rank[r][i]) for i in range(N_BATCHES * BATCH_SIZE) for r in range(WORLD_SIZE)]


def main() -> None:
    global _DATASET
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=32, help="replay processes")
    args = parser.parse_args()

    cfg = eval_config(clips=None)
    loader = create_metrics_dataloader(
        cfg,
        cfg.model.architecture.config.fps,
        cfg.model.architecture.config.exclude_physical_states,
        cfg.dataset.actions.valid_keys,
    )
    dataset = loader.dataset
    match_of = {e["key"]: e["gi_metadata"]["match_id"] for e in dataset.index["entries"]}
    lists = {"test": draw(dataset, loader.num_workers, args.workers)}
    test_matches = {match_of[key] for key, _ in lists["test"]}
    # The walk skips (with a warning) every member whose key is no longer in the index.
    dataset.index_entry_lookup = {
        k: e for k, e in dataset.index_entry_lookup.items() if match_of[k] not in test_matches
    }
    # Too few recordings are left to give every one of the 32 (rank, worker) streams a window,
    # so the validation clips are the first 240 of a single stream over all of them, at most
    # 3 a recording so that they spread over most of the remaining matches.
    dataset.clips_per_recording = VAL_CLIPS_PER_RECORDING
    _DATASET = dataset
    lists["val"] = [list(c) for c in _replay((0, 1, 0, 1, WORLD_SIZE * N_BATCHES * BATCH_SIZE))]
    assert not {match_of[key] for key, _ in lists["val"]} & test_matches

    EVAL_CLIPS_DIR.mkdir(exist_ok=True)
    for name, clips in lists.items():
        assert len(set(map(tuple, clips))) == len(clips) == WORLD_SIZE * N_BATCHES * BATCH_SIZE
        record = {
            "index": "/".join(Path(cfg.dataset.test_webdataset_index).parts[-2:]),
            "num_frames": int(cfg.metrics.rollout_context) + int(cfg.metrics.rollout_generate),
            "fps": int(cfg.model.architecture.config.fps),
            "drawn_by": f"the metrics loader (seed 38, {loader.num_workers} workers) on "
            f"{WORLD_SIZE} ranks x {N_BATCHES} batches of {BATCH_SIZE}"
            if name == "test"
            else "the metrics loader (seed 38) as one stream over the test recordings of the "
            f"matches no test clip comes from, {VAL_CLIPS_PER_RECORDING} clips per recording",
            "n_recordings": len({key for key, _ in clips}),
            "n_matches": len({match_of[key] for key, _ in clips}),
            "clips": clips,
        }
        path = EVAL_CLIPS_DIR / f"{name}.json"
        path.write_text(json.dumps(record, indent=1) + "\n")
        print(
            f"{path}: {len(clips)} clips, {record['n_recordings']} recordings, "
            f"{record['n_matches']} matches"
        )


if __name__ == "__main__":
    main()
