"""The one dataloader: video world model, codec, neural renderer and physical world model
all read the same webdataset shards through it.

A shard is a tar holding, per recording key, `<key>.mp4` (video), `<key>.jsonl`
(per-frame actions) and `<key>.physics.jsonl` (the match-level MERGED state stream,
`is_local` marking the recording's own car; scripts/build_physics_dataset.py). Any member
may be stored gzipped as `<name>.gz` (RoLeSynth v7 writes `<key>.physics.gz`): it reads as
`<name>`, decompressed on the fly by `open_member`. `modalities`
picks what a batch carries - any subset of {"video", "states", "actions", "latents"} - and
every sample is one clip window with the requested modalities aligned frame-for-frame,
collated into the one `data.batch.Batch` (a field per modality, None for the rest).

THE SAMPLE UNIT FOLLOWS THE MODALITIES. With "video" (or "latents") requested, a sample is a
window of one RECORDING: ego video, its own actions, the states with `slot` naming the ego
car (n_players > 1 instead yields the aligned windows of all perspectives of a match,
adjacent in the batch dim, ascending player_id). Without video, a sample is a window of one
MATCH: the shards are walked seekably (mp4 payloads are never read), states are parsed once
per match from the first physics member, and the actions of all n_players perspectives are
stacked - `batch.actions.key_presses` is (B * P, T, K), perspectives adjacent in the
leading dim like grouped video batches.

VALIDITY IS MODALITY-DRIVEN: a window is yielded only if every requested modality is valid
on every frame - states non-NaN (null-padded and glitch frames), actions present (no
zero-padding, no dummy steps). Windows
are laid non-overlapping inside each contiguous valid stretch with a random per-pass offset,
so epoch boundaries move; `clips_per_recording` caps how many survive per unit (None = all).

REPLAY CUT (`omit_replays`, requires "states"): goal replays freeze all four clients, so
merge-stage records carry `"replay": true` and labeled records `is_replay` on every repeated
frame (never on the live original). Marked frames are dropped and the timeline COMPACTED
before windowing, so a window may stitch across a cut - actions and video frames are
gathered at the same surviving native indices. Validity gaps, by contrast, SPLIT the
timeline: no window pretends continuity across corrupted frames.

Actions are always `ActionTensors` (key presses OR-pooled `source_fps -> action_target_fps`,
mouse movements, sensitivity); at native fps the key presses are bit-identical to the raw
per-frame multi-hot. An `action_target_fps` BELOW `target_fps` gives one step per group of
`target_fps // action_target_fps` frames, for a consumer whose frame is a group of video
frames (a latent rate); windows then start on that grid too.

LATENTS (`"latents"`): `scripts/precompute_renderer_latents.py` stores every recording's
frozen-codec latents as `<key>.latents.safetensors` in a sidecar shard
`<latents_dir>/<shard name>`, one row per `temporal_downsampling` native frames (the
store's manifest.json). The walk then streams the latent shard and pulls the members it
needs out of the video shard by name (seekable); a window is the same native frame indices
sliced from the stored latents, so windows, validity and the replay cut are exactly those
of the video modality. Requested beside "video" (the codec trains a decoder on a frozen
encoder's latents against the video they were encoded from), a downsampling store also
snaps window starts to a multiple of its group size.
"""

from __future__ import annotations

import gzip
import json
import logging
import math
import os
import random
import tarfile
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import IO

import orjson
import safetensors.torch
import torch
from pydantic import BaseModel
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from torchcodec.decoders import VideoDecoder

from data.actions import ActionConfig, ActionTensors, stack_action_tensors
from data.batch import Batch
from data.physical_states import PhysicalStateSpec, slots_by_player
from training.distributed_utils import get_distributed_settings

logger = logging.getLogger(__name__)
logging.getLogger("asyncio").setLevel(logging.ERROR)

MODALITIES = ("video", "states", "actions", "latents")
LATENTS_EXTENSION = ".latents.safetensors"


def split_member_name(fname: str) -> tuple[str, str]:
    """Key and extension of a tar member. `.physics.jsonl` and `.latents.safetensors` are
    compound extensions: os.path.splitext would split off only the last part and mistake
    the physics stream for an unknown key's action file.

    RoLeSynth shards (packages/rlsynth) spell the physics member `<key>.physics`, one suffix,
    so it cannot collide with the actions member `<key>.jsonl` under a plain splitext; it is
    canonicalised to `.physics.jsonl` here, at the one place a member name becomes an
    extension. Reading only one spelling makes the other source yield nothing but per-shard
    "incomplete matches" warnings.

    A gzipped member, `<name>.gz`, has the key and extension of `<name>`; read it through
    `open_member`, which decompresses it."""
    if fname.endswith(".gz"):
        fname = fname[: -len(".gz")]
    for compound in (".physics.jsonl", LATENTS_EXTENSION):
        if fname.endswith(compound):
            return fname[: -len(compound)], compound
    key, ext = os.path.splitext(fname)
    if ext == ".physics":
        return key, ".physics.jsonl"
    return key, ext


def open_member(tar: tarfile.TarFile, member: tarfile.TarInfo) -> IO[bytes]:
    """The payload of `member`, decompressed when its name ends in `.gz` (see
    `split_member_name`), so a reader never needs to know how a member was stored."""
    f_obj = tar.extractfile(member)
    if f_obj is None:
        raise RuntimeError(f"Failed to extract file object for {member.name}")
    return gzip.GzipFile(fileobj=f_obj) if member.name.endswith(".gz") else f_obj


class MedalClipMetadata(BaseModel):
    """Metadata for a single video game clip, cut from a recording from Medal."""

    # Which frames from the original uncut recording does this clip correspond to? Native
    # frame numbers; not consecutive when the window stitches across a replay cut.
    frame_indices: list[int]
    # The name of the original uncut clip. The video name is {key}.mp4,
    # and the corresponding actions are in {key}.jsonl.
    # The format is e.g. b83124_4647693781533862, where the second part is the "content id"
    # used by Medal to identify the clip; it's likely chronological.
    # The first part is its md5 hash: `printf '%s' $content_id | md5sum | head -c 6`
    # Per-match samples use the match_id as the key.
    key: str

    # Grouped loading: the match these clips belong to and which player perspective this
    # clip is. None for single-recording and per-match samples.
    match_id: str | None = None
    perspective: int | None = None

    @property
    def clip_id(self):
        """A unique identifier for the cut clip, useful for logging and visualization."""
        return f"{self.key}_f{self.frame_indices[0]}"


@dataclass
class _UncutRecording:
    """Per-recording tar buffer; only the requested modalities' members are read."""

    video_bytes: bytes | None = None
    latents: torch.Tensor | None = None  # (n_native_frames, c, h, w)
    actions: ActionTensors | None = None
    physics_lines: list[str] | None = None

    def n_frames(self, entry_frames: int, latents_downsampling: int = 1) -> int:
        """The index's frame count, capped by the stored latents when they are shorter."""
        if self.latents is None:
            return entry_frames
        return min(entry_frames, self.latents.shape[0] * latents_downsampling)


@dataclass
class _MemberWindow:
    """One perspective of one window: everything but the video decode, precomputed."""

    sample: dict  # the modality fields that need no decoding (actions/states/slot/map_id)
    metadata: MedalClipMetadata
    video_bytes: bytes | None  # the whole recording, shared by reference across windows
    latents: torch.Tensor | None  # likewise the whole recording's latents
    frame_indices: list[int]


# The threadpool's unit of work: the aligned perspectives of one window (a single-element
# list outside grouped loading), or a ready per-match sample dict needing no decode at all.
_Unit = list[_MemberWindow] | dict


class UnifiedDataset(IterableDataset):
    n_long_stretches = 0  # per instance once counted; see __init__

    def __init__(
        self,
        index_path: Path | str,
        modalities: Sequence[str],
        num_frames: int,
        target_fps: int,
        action_target_fps: int | None = None,
        valid_keys: Sequence[str] | None = None,
        exclude_physical_states: Sequence[str] = (),
        omit_replays: bool = False,
        transform_video: Callable | None = None,
        maps: Sequence[str] = (),
        n_players: int = 1,
        clips_per_recording: int | None = None,
        shuffle: bool = True,
        seed: int = 2025,
        max_concurrent_threads: int = 16,
        shuffle_buffer_size: int = 100,
        infinite: bool = False,
        latents_dir: Path | str | None = None,
        per_match: bool | None = None,
        state_schema: str | None = None,
        nominal_fps: float | None = None,
    ):
        # nominal_fps: the frame rate the recordings are TAKEN to have, whatever their real one
        # (frames / duration): strides and the actions' source rate follow it. For a game whose
        # models run on its own frame clock under an integer fps, e.g. ViZDoom's 17.5 fps read
        # as 20 (target_fps 20 takes every frame, 10 every other one). None = the real rate.
        self.nominal_fps = nominal_fps
        self.modalities = frozenset(modalities)
        unknown = self.modalities - set(MODALITIES)
        if unknown or not self.modalities:
            raise ValueError(
                f"modalities must be a non-empty subset of {MODALITIES}, got {modalities}"
            )
        if "latents" in self.modalities and latents_dir is None:
            raise ValueError("the 'latents' modality requires latents_dir")
        self.latents_dir = None if latents_dir is None else Path(latents_dir)
        self.latents_downsampling = 1
        if self.latents_dir is not None:
            manifest = json.loads((self.latents_dir / "manifest.json").read_text())
            self.latents_downsampling = manifest["temporal_downsampling"]
            if num_frames % self.latents_downsampling:
                raise ValueError(
                    f"num_frames={num_frames} must hold whole groups of "
                    f"{self.latents_downsampling} frames, the store's temporal downsampling"
                )
        # None follows the modalities: per-match iff there is no video. False forces
        # per-recording windows without video: one perspective's states, ego slot and own
        # actions, which is what a state-only seat of the dual-stream model's mixed-modality
        # loader needs.
        pixels = bool(self.modalities & {"video", "latents"})
        if per_match is None:
            per_match = not pixels
        if per_match and pixels:
            raise ValueError("per-match loading cannot carry video or latents")
        self.per_match = per_match
        if self.per_match and "states" not in self.modalities:
            raise ValueError("per-match loading (no video) requires the 'states' modality")
        if "actions" in self.modalities and not valid_keys:
            raise ValueError("the 'actions' modality requires valid_keys")
        if omit_replays and "states" not in self.modalities:
            raise ValueError("omit_replays cuts on the states' replay markers: request 'states'")

        self.index_path = Path(index_path)
        self.root = self.index_path.parent
        with open(self.index_path) as f:
            self.index = json.load(f)

        self.num_frames = num_frames
        self.target_fps = target_fps
        self.action_target_fps = action_target_fps or target_fps
        # Actions below the video rate: one step per group of `frames_per_action_step` frames.
        # The ratio is the two target rates', whatever the recording's native fps.
        self.frames_per_action_step = 1
        if self.action_target_fps < target_fps:
            if target_fps % self.action_target_fps:
                raise ValueError(
                    f"action_target_fps={self.action_target_fps} must divide target_fps="
                    f"{target_fps} when it runs below it"
                )
            self.frames_per_action_step = target_fps // self.action_target_fps
            if num_frames % self.frames_per_action_step:
                raise ValueError(
                    f"num_frames={num_frames} must hold whole groups of "
                    f"{self.frames_per_action_step} frames, the frames one action step covers"
                )
        self.valid_keys = list(valid_keys) if valid_keys is not None else None
        self.spec = PhysicalStateSpec(tuple(exclude_physical_states), schema=state_schema)
        if self.per_match and self.spec.schema.is_rocket_league:
            assert "cars.is_local" in self.spec.exclude, (
                "is_local varies per recording of the same match; exclude cars.is_local so "
                "per-match states are perspective-free"
            )
        self.omit_replays = omit_replays
        self.transform_video = transform_video
        self.n_players = n_players
        self.clips_per_recording = clips_per_recording
        self.shuffle = shuffle
        self.seed = seed
        self.max_concurrent_threads = max_concurrent_threads
        self.shuffle_buffer_size = shuffle_buffer_size
        self.video_extensions = (".mp4", ".mov", ".mkv")
        self.infinite = infinite
        # Installed per worker by __iter__ when shuffling; drives the random window offsets
        self._clip_offset_rng: random.Random | None = None
        self.n_units = 0  # recordings (or matches) flushed
        self.n_skipped = 0  # units with no valid window
        self.n_frames_seen = 0  # replay-cut bookkeeping
        self.n_frames_dropped = 0
        # Valid stretches long enough to hold a window at some offset: a pass that saw none
        # cannot yield anything on any later pass either (see __iter__).
        self.n_long_stretches = 0

        entries = self.index["entries"]
        self.index_entry_lookup = {e["key"]: e for e in entries}

        if "states" in self.modalities:
            # Entries without physics would be dropped silently - or leave an empty dataset
            # that hangs forever.
            missing = [e["key"] for e in entries if not e.get("has_physics")]
            if missing:
                raise ValueError(
                    f"{len(missing)}/{len(entries)} entries in {self.index_path} have no "
                    f"physics, e.g. {missing[:3]}"
                )

        self._check_fps_strides(entries)

        self.maps = tuple(maps)
        # An unknown arena is a config error, not a per-clip skip: fail at construction.
        self.map_id_by_key = {}
        if self.maps:
            for entry in entries:
                arena = entry["gi_metadata"]["arena"]
                if arena not in self.maps:
                    raise ValueError(f"arena {arena!r} not in the configured maps {self.maps}")
                self.map_id_by_key[entry["key"]] = self.maps.index(arena)

        # match_id -> {key: entry}, complete matches only; used by per-match and grouped loading
        self.entries_by_match: dict[str, dict[str, dict]] = {}
        if self.per_match or self.n_players > 1:
            by_match: dict[str, dict[str, dict]] = defaultdict(dict)
            for entry in entries:
                match_id = entry.get("gi_metadata", {}).get("match_id")
                if match_id is not None:
                    by_match[match_id][entry["key"]] = entry
            incomplete = {m for m, es in by_match.items() if len(es) != self.n_players}
            if incomplete:
                logger.warning(
                    f"{len(incomplete)} matches without {self.n_players} recordings skipped"
                )
            self.entries_by_match = {m: es for m, es in by_match.items() if m not in incomplete}
            self.match_of = {
                key: match_id for match_id, es in self.entries_by_match.items() for key in es
            }

        # Resolve shard paths
        self.available_shards = []
        if self.per_match:
            expected_shards = {
                e["shard"] for es in self.entries_by_match.values() for e in es.values()
            }
        else:
            expected_shards = {e["shard"] for e in entries}
        for shard_name in expected_shards:
            p = self.root / shard_name
            if p.exists():
                self.available_shards.append(p)
            else:
                logger.warning(f"Shard missing: {p}")
        if not self.available_shards:
            raise RuntimeError("No shards found next to index")
        self.available_shards.sort()

        self._total_clips = self._compute_total_clips()

    def __len__(self):
        # Approximate with world_size > 1: ranks split the shards, not the clips
        dist = get_distributed_settings()
        return self._total_clips // dist.world_size

    # --- windowing ---------------------------------------------------------------------------

    def _stride(self, fps: float) -> int:
        if self.nominal_fps is not None:
            fps = self.nominal_fps
        stride = max(1, int(round(fps / self.target_fps)))
        # Leave some slack here because the FPS is slightly off sometimes, like 29.96814392930435
        if abs(self.target_fps * stride - fps) > 0.5:
            raise ValueError(f"Source fps {fps} not divisible by target fps {self.target_fps}")
        return stride

    def _check_fps_strides(self, entries: list[dict]) -> None:
        """Recordings whose native fps does not stride to target_fps are skipped at flush time
        without a word (_stride's test). Say so
        up front: a warning when some are, an error when all are - that dataset is empty, and
        an infinite loader over it would walk its shards forever."""
        rates: dict[float, int] = defaultdict(int)
        for entry in entries:
            if entry.get("duration", 0) > 0:
                rates[round(entry["frames"] / entry["duration"], 1)] += 1
        bad: dict[float, int] = {}
        for rate, count_ in rates.items():
            try:
                self._stride(rate)
            except ValueError:
                bad[rate] = count_
        if not bad:
            return
        n_bad, n_rated = sum(bad.values()), sum(rates.values())
        message = (
            f"{n_bad}/{n_rated} recordings in {self.index_path} are at fps "
            f"{sorted(bad)} that do not stride to target_fps={self.target_fps}"
        )
        if n_bad == n_rated:
            raise ValueError(f"{message}: every recording would be skipped, the dataset is empty")
        logger.warning(f"{message}; they are skipped")

    def _clip_start_index(self) -> int:
        """Random window offset within one valid stretch; 0 outside shuffled iteration.

        Uses the per-worker rng installed by `__iter__`, so evaluation loaders - which build a
        fresh iterator from a fixed seed every time - still see identical clips each eval.
        """
        if self._clip_offset_rng is None:
            return 0
        return self._clip_offset_rng.randrange(self.num_frames)

    def _window_starts(
        self, valid: torch.Tensor, indices: list[int] | None = None, action_group: int = 1
    ) -> list[int]:
        """Non-overlapping `num_frames` windows inside each contiguous True stretch of
        `valid`, each stretch with its own random per-pass offset; capped at
        `clips_per_recording` windows (a random subsample), None = unlimited.

        With a temporally downsampling latent store, a window must begin on one of the frame
        groups the encoder fused, and with actions below the video rate on one of the native
        frame groups (`action_group`) one action step covers. Each start therefore moves
        forward to the next boundary of both in `indices`, the native frame index of each
        position (the identity outside the replay cut). A cut inside the window can still
        split a group; those windows are dropped when their rows are gathered."""
        starts: list[int] = []
        i, n = 0, len(valid)
        flags = valid.tolist()
        while i < n:
            if not flags[i]:
                i += 1
                continue
            j = i
            while j < n and flags[j]:
                j += 1
            self.n_long_stretches += j - i >= self.num_frames
            start = i + self._clip_start_index()
            if start < n:
                native = start if indices is None else indices[start]
                start += -native % math.lcm(self.latents_downsampling, action_group)
            while start + self.num_frames <= j:
                starts.append(start)
                start += self.num_frames
            i = j
        if self.clips_per_recording is not None and len(starts) > self.clips_per_recording:
            if self._clip_offset_rng is not None:
                starts = sorted(self._clip_offset_rng.sample(starts, self.clips_per_recording))
            else:
                starts = starts[: self.clips_per_recording]
        return starts

    # --- per-modality ingestion and validity ---------------------------------------------------

    def _parse_actions(self, f_obj, source_fps: float) -> ActionTensors:
        """Parse a .jsonl action stream (a tar file object) into ActionTensors: keys OR-pooled
        and raw mouse deltas summed over each downsampling window, a trailing partial window
        dropped."""
        at = ActionTensors(
            ActionConfig(
                source_fps=round(self.nominal_fps if self.nominal_fps is not None else source_fps),
                target_fps=self.action_target_fps,
                valid_keys=self.valid_keys or [],
            )
        )
        factor = at.config.downsampling_factor
        key_index = {key: i for i, key in enumerate(at.config.valid_keys)}
        lines = f_obj.read().splitlines()
        n_steps = len(lines) // factor

        rows: list[int] = []
        cols: list[int] = []
        deltas: list[tuple[int, int]] = []
        for t, line in enumerate(lines[: n_steps * factor]):
            event = orjson.loads(line)
            for key in event["keys"]:
                i = key_index.get(key)
                if i is not None:
                    rows.append(t)
                    cols.append(i)
            deltas.append((event.get("raw_delta_x", 0), event.get("raw_delta_y", 0)))

        key_presses = torch.zeros((n_steps * factor, len(key_index)), dtype=torch.int32)
        key_presses[rows, cols] = 1
        mouse = torch.tensor(deltas, dtype=torch.float32).reshape(n_steps * factor, 2)
        at.key_presses = key_presses.view(n_steps, factor, -1).amax(dim=1)[None]
        at.mouse_movements = mouse.view(n_steps, factor, 2).sum(dim=1)[None]
        return at

    def _action_geometry(self, actions: ActionTensors, stride: int) -> tuple[int, int, int]:
        """(pool, apf, fpa): `pool` native frames were OR-pooled into one action step at parse.
        Each strided output frame spans `apf` consecutive steps, or, when the actions run below
        the video rate, `fpa` frames share one step. One of the two is always 1."""
        pool = actions.config.downsampling_factor
        fpa = self.frames_per_action_step
        if fpa > 1:
            if pool != stride * fpa:
                raise ValueError(
                    f"action_target_fps={self.action_target_fps} pools {pool} native frames per "
                    f"step, not the {stride * fpa} that a group of {fpa} output frames covers"
                )
            return pool, 1, fpa
        if stride % pool != 0:
            raise ValueError(
                f"action_target_fps={self.action_target_fps} does not tile the video stride "
                f"{stride} (pool={pool})"
            )
        return pool, stride // pool, 1

    def _native_action_group(self, action_streams: list[ActionTensors], stride: int) -> int:
        """The native frames one action step covers, 1 unless the actions run below the video
        rate; window starts align to it."""
        groups = {self._action_geometry(a, stride)[0] for a in action_streams}
        return math.lcm(*groups) if groups and self.frames_per_action_step > 1 else 1

    def _action_steps(
        self, frame_indices: list[int], pool: int, fpa: int, stride: int
    ) -> list[int] | None:
        """One step index per group of `fpa` frames, or None when the replay cut split a group
        across two steps."""
        steps = []
        for i in range(0, len(frame_indices), fpa):
            group = frame_indices[i : i + fpa]
            if group[0] % pool or group != list(range(group[0], group[0] + fpa * stride, stride)):
                return None
            steps.append(group[0] // pool)
        return steps

    def _splits_action_step(
        self, action_streams: list[ActionTensors], frame_indices: list[int], stride: int
    ) -> bool:
        """Whether the replay cut split a frame group one action step covers."""
        return any(
            self._action_steps(frame_indices, pool, fpa, stride) is None
            for pool, _, fpa in (self._action_geometry(a, stride) for a in action_streams)
            if fpa > 1
        )

    def _action_valid(
        self, actions: ActionTensors, indices: list[int], stride: int
    ) -> torch.Tensor:
        """Whether each native frame index has all its action steps present."""
        pool, apf, _ = self._action_geometry(actions, stride)
        idx = torch.tensor(indices, dtype=torch.long)
        return idx // pool + apf <= actions.n_steps

    def _gather_actions(
        self, actions: ActionTensors, frame_indices: list[int], stride: int
    ) -> ActionTensors:
        """The window's action steps: `apf` consecutive steps per (possibly stitched) frame,
        or one step per group of `fpa` frames when the actions run below the video rate."""
        pool, apf, fpa = self._action_geometry(actions, stride)
        if fpa > 1:
            rows = self._action_steps(frame_indices, pool, fpa, stride)
            assert rows is not None, "window kept without whole action frame groups"
            return actions.gather_time(torch.tensor(rows, dtype=torch.long))
        steps = torch.tensor(
            [idx // pool + k for idx in frame_indices for k in range(apf)], dtype=torch.long
        )
        return actions.gather_time(steps)

    def _cut_and_validate(
        self,
        entry_frames: int,
        fps: float,
        states: torch.Tensor | None,
        replay: torch.Tensor | None,
        action_streams: list[ActionTensors],
    ) -> tuple[list[int], torch.Tensor, int]:
        """The strided, replay-compacted native frame indices, their combined validity for
        every requested modality, and the stride."""
        stride = self._stride(fps)
        n_frames = entry_frames
        if states is not None:
            n_frames = min(n_frames, states.shape[0])

        if self.omit_replays:
            assert replay is not None
            live = (~replay[:n_frames]).nonzero().flatten()
            self.n_frames_seen += n_frames
            self.n_frames_dropped += n_frames - int(live.shape[0])
            indices = live[::stride].tolist()
        else:
            indices = list(range(0, n_frames, stride))

        valid = torch.ones(len(indices), dtype=torch.bool)
        if states is not None:
            valid &= ~states[indices].isnan().any(dim=-1)
        for actions in action_streams:
            valid &= self._action_valid(actions, indices, stride)
        return indices, valid, stride

    # --- decode ---------------------------------------------------------------------------------

    def _decode_frames(self, video_bytes: bytes, frame_indices: list[int]) -> torch.Tensor:
        """Decode the given frames of a recording and apply the video transform."""
        video = VideoDecoder(video_bytes, device="cpu").get_frames_at(frame_indices).data
        if self.transform_video:
            video = self.transform_video(video)
        return video

    def _latent_rows(self, frame_indices: list[int]) -> list[int] | None:
        """The rows of the stored latents a window covers, or None when it does not lie on
        the frame groups the encoder fused (the replay cut can split one)."""
        td = self.latents_downsampling
        if td == 1:
            return frame_indices
        rows = []
        for i in range(0, len(frame_indices), td):
            group = frame_indices[i : i + td]
            if group[0] % td or group != list(range(group[0], group[0] + td)):
                return None
            rows.append(group[0] // td)
        return rows

    def _decode_member(self, member: _MemberWindow) -> dict:
        item = dict(member.sample)
        if "latents" in self.modalities:
            assert member.latents is not None
            rows = self._latent_rows(member.frame_indices)
            assert rows is not None, "window kept without whole latent frame groups"
            item["latents"] = member.latents[rows]
        if "video" in self.modalities:
            assert member.video_bytes is not None
            video = self._decode_frames(member.video_bytes, member.frame_indices)
            if video.shape[0] != self.num_frames:
                raise ValueError(
                    f"Decoded clip has {video.shape[0]} frames, expected {self.num_frames}"
                )
            item["video"] = video
        item["metadata"] = member.metadata
        return item

    def _decode_unit(self, unit: _Unit) -> list[dict | Exception]:
        """Decode one unit of work into sample dicts; exceptions are returned, not raised
        (the pool mangles raised ones), and the driver skips or re-raises them."""
        if isinstance(unit, dict):
            return [unit]  # per-match samples need no decoding
        try:
            return [self._decode_member(member) for member in unit]
        except Exception as e:
            # One failed perspective drops the whole group: grouped batches must stay
            # n_players-aligned.
            return [e]

    # --- per-recording (and grouped) flushing ---------------------------------------------------

    def _wanted_extensions(self) -> tuple[str, ...]:
        """Member extensions to consume; everything else is skipped without buffering (a
        member arriving after its recording flushed would re-open a dangling buffer)."""
        wanted = ()
        if "video" in self.modalities:
            wanted += self.video_extensions
        if "latents" in self.modalities:
            wanted += (LATENTS_EXTENSION,)
        if "actions" in self.modalities:
            wanted += (".jsonl",)
        if "states" in self.modalities:
            wanted += (".physics.jsonl",)
        return wanted

    def _ingest_member(self, uncut: _UncutRecording, key: str, ext: str, f_obj) -> None:
        if ext in self.video_extensions:
            uncut.video_bytes = f_obj.read()
        elif ext == LATENTS_EXTENSION:
            uncut.latents = safetensors.torch.load(f_obj.read())["z"]
        elif ext == ".jsonl":
            entry = self.index_entry_lookup[key]
            uncut.actions = self._parse_actions(f_obj, entry["frames"] / entry["duration"])
        elif ext == ".physics.jsonl":
            uncut.physics_lines = f_obj.read().decode().splitlines()

    def _is_complete(self, uncut: _UncutRecording) -> bool:
        return (
            ("video" not in self.modalities or uncut.video_bytes is not None)
            and ("latents" not in self.modalities or uncut.latents is not None)
            and ("actions" not in self.modalities or uncut.actions is not None)
            and ("states" not in self.modalities or uncut.physics_lines is not None)
        )

    def _flush_recording(
        self, entry: dict, uncut: _UncutRecording, native_starts: Sequence[int] | None = None
    ) -> list[_Unit]:
        """Cut one fully-read recording into window units: its drawn windows, or with
        `native_starts` the windows beginning on those native frames, each checked valid."""
        key = entry["key"]
        frames = uncut.n_frames(entry["frames"], self.latents_downsampling)
        if frames < self.num_frames or entry["duration"] <= 0:
            return []
        fps = entry["frames"] / entry["duration"]

        states = replay = slot = None
        if "states" in self.modalities:
            assert uncut.physics_lines is not None
            slot = self.spec.ego_slot(uncut.physics_lines)
            if slot is None:
                return []
            states, replay = self.spec.parse_with_replay(uncut.physics_lines)

        action_streams = [uncut.actions] if uncut.actions is not None else []
        try:
            indices, valid, stride = self._cut_and_validate(
                frames, fps, states, replay, action_streams
            )
        except ValueError:
            return []  # source fps not divisible by target fps
        if native_starts is not None:
            starts = [indices.index(s) for s in native_starts]
            assert all(valid[s : s + self.num_frames].all() for s in starts), (
                f"{key}: a window at {native_starts} is not valid under these modalities"
            )
        else:
            starts = self._window_starts(
                valid, indices, self._native_action_group(action_streams, stride)
            )
            self._log_progress(bool(starts))
        map_id = self.map_id_by_key.get(key, -1)

        units: list[_Unit] = []
        for start in starts:
            frame_indices = list(indices[start : start + self.num_frames])
            if "latents" in self.modalities and self._latent_rows(frame_indices) is None:
                continue  # the replay cut split one of the stored frame groups
            if self._splits_action_step(action_streams, frame_indices, stride):
                continue  # the replay cut split one of the frame groups an action step covers
            sample: dict = {}
            if states is not None:
                sample["physical_states"] = states[frame_indices]
                sample["slot"] = slot
                sample["map_id"] = map_id
            if uncut.actions is not None:
                sample["actions"] = self._gather_actions(uncut.actions, frame_indices, stride)
            units.append(
                [
                    _MemberWindow(
                        sample=sample,
                        metadata=MedalClipMetadata(key=key, frame_indices=frame_indices),
                        video_bytes=uncut.video_bytes,
                        latents=uncut.latents,
                        frame_indices=frame_indices,
                    )
                ]
            )
        return units

    def load_window(self, key: str, native_start: int) -> dict:
        """The sample of recording `key` whose window begins on native frame `native_start`:
        its members pulled out of the shard by name, then cut, validated and decoded exactly as
        the walk would (`ClipListDataset`)."""
        assert self.latents_dir is None and not self.per_match and self.n_players == 1
        entry = self.index_entry_lookup[key]
        uncut, wanted = _UncutRecording(), self._wanted_extensions()
        with tarfile.open(self.root / entry["shard"]) as tar:
            for member in tar.getmembers():
                member_key, ext = split_member_name(os.path.basename(member.name))
                if member_key == key and member.isfile() and ext.lower() in wanted:
                    self._ingest_member(uncut, key, ext.lower(), open_member(tar, member))
        assert self._is_complete(uncut), f"{key}: members missing from {entry['shard']}"
        [[member]] = self._flush_recording(entry, uncut, native_starts=[native_start])
        return self._decode_member(member)

    def _flush_match_group(self, match_id: str, members: dict[str, _UncutRecording]) -> list[_Unit]:
        """Grouped video: one complete match's recordings into aligned window units."""
        entries = sorted(
            (self.index_entry_lookup[key] for key in members),
            key=lambda e: e["gi_metadata"]["player_id"],
        )
        frames = min(
            members[e["key"]].n_frames(e["frames"], self.latents_downsampling) for e in entries
        )
        if frames < self.num_frames or any(e["duration"] <= 0 for e in entries):
            return []
        fps = entries[0]["frames"] / entries[0]["duration"]

        states = replay = None
        slots: dict[str, int] = {}
        if "states" in self.modalities:
            # Every recording carries the same merged stream; the first buffered one stands
            # in for all, and each perspective's ego slot comes from its player_id.
            lines = next(u.physics_lines for u in members.values() if u.physics_lines is not None)
            by_player = slots_by_player(lines)
            if by_player is None:
                return []
            try:
                slots = {e["key"]: by_player[e["gi_metadata"]["player_id"]] for e in entries}
            except KeyError:
                logger.warning(f"match {match_id}: index player_ids not in the stream, skipping")
                return []
            states, replay = self.spec.parse_with_replay(lines)

        action_streams = [
            members[e["key"]].actions for e in entries if members[e["key"]].actions is not None
        ]
        try:
            indices, valid, stride = self._cut_and_validate(
                frames, fps, states, replay, action_streams
            )
        except ValueError:
            return []
        starts = self._window_starts(
            valid, indices, self._native_action_group(action_streams, stride)
        )
        self._log_progress(bool(starts))

        units: list[_Unit] = []
        for start in starts:
            frame_indices = list(indices[start : start + self.num_frames])
            if "latents" in self.modalities and self._latent_rows(frame_indices) is None:
                continue  # the replay cut split one of the stored frame groups
            if self._splits_action_step(action_streams, frame_indices, stride):
                continue  # the replay cut split one of the frame groups an action step covers
            group: list[_MemberWindow] = []
            for perspective, entry in enumerate(entries):
                key = entry["key"]
                sample: dict = {}
                if states is not None:
                    sample["physical_states"] = states[frame_indices]
                    sample["slot"] = slots[key]
                    sample["map_id"] = self.map_id_by_key.get(key, -1)
                actions = members[key].actions
                if actions is not None:
                    sample["actions"] = self._gather_actions(actions, frame_indices, stride)
                group.append(
                    _MemberWindow(
                        sample=sample,
                        metadata=MedalClipMetadata(
                            key=key,
                            frame_indices=frame_indices,
                            match_id=match_id,
                            perspective=perspective,
                        ),  # fmt: skip
                        video_bytes=members[key].video_bytes,
                        latents=members[key].latents,
                        frame_indices=frame_indices,
                    )
                )
            units.append(group)
        return units

    def _log_progress(self, had_windows: bool) -> None:
        self.n_units += 1
        self.n_skipped += not had_windows
        if self.omit_replays and self.n_units % 100 == 1:
            logger.info(
                f"omit_replays: dropped {self.n_frames_dropped}/{self.n_frames_seen} frames "
                f"({self.n_frames_dropped / max(self.n_frames_seen, 1):.1%}) "
                f"over {self.n_units} units ({self.n_skipped} without a valid window)"
            )

    # --- shard walks ------------------------------------------------------------------------

    def _walk_recordings(self, shard_path: Path) -> Iterator[list[_Unit]]:
        """Streaming walk: buffer members by key, flush each recording once complete."""
        uncut: dict[str, _UncutRecording] = {}
        buffer_order: deque[str] = deque()
        BUFFER_SIZE = 5

        def flush(key: str) -> list[_Unit]:
            u = uncut.pop(key, None)
            if u is None:
                return []
            if not self._is_complete(u):
                logger.warning(f"Incomplete data for key {key}, skipping.")
                return []
            return self._flush_recording(self.index_entry_lookup[key], u)

        for key, ext, f_obj in self._iter_members(shard_path):
            if key not in self.index_entry_lookup:
                logger.warning(f"File {key}{ext} not in index, skipping")
                continue
            if key not in uncut:
                uncut[key] = _UncutRecording()
                buffer_order.append(key)
            self._ingest_member(uncut[key], key, ext, f_obj)

            if self._is_complete(uncut[key]):
                buffer_order.remove(key)
                yield flush(key)
            if len(buffer_order) > BUFFER_SIZE:
                oldest = buffer_order.popleft()
                logger.warning(f"Buffer exceeded for key {oldest}")
                yield flush(oldest)
        if buffer_order:
            logger.warning(f"Buffer not fully flushed for keys: {list(buffer_order)}")

    def _walk_match_groups(self, shard_path: Path) -> Iterator[list[_Unit]]:
        """Streaming walk buffering whole matches (recordings of a match are adjacent)."""
        buffer: dict[str, dict[str, _UncutRecording]] = defaultdict(dict)

        def group_complete(members: dict[str, _UncutRecording]) -> bool:
            if len(members) < self.n_players:
                return False
            per_member = all(
                ("video" not in self.modalities or u.video_bytes is not None)
                and ("latents" not in self.modalities or u.latents is not None)
                and ("actions" not in self.modalities or u.actions is not None)
                for u in members.values()
            )
            has_states = "states" not in self.modalities or any(
                u.physics_lines is not None for u in members.values()
            )
            return per_member and has_states

        for key, ext, f_obj in self._iter_members(shard_path):
            match_id = self.match_of.get(key)
            if match_id is None:
                continue
            members = buffer[match_id]
            if key not in members:
                members[key] = _UncutRecording()
            # One parsed physics stream per match is enough - they are identical up to
            # is_local, which the per-perspective slots replace.
            if ext == ".physics.jsonl" and any(
                u.physics_lines is not None for u in members.values()
            ):
                continue
            self._ingest_member(members[key], key, ext, f_obj)

            if group_complete(members):
                del buffer[match_id]
                yield self._flush_match_group(match_id, members)
        if buffer:
            logger.warning(
                f"{len(buffer)} incomplete matches left over in {shard_path.name} "
                f"(expected {self.n_players} perspectives each): {list(buffer)[:5]}"
            )

    def _iter_members(self, shard_path: Path) -> Iterator[tuple[str, str, IO[bytes]]]:
        """(key, extension, file object) of the wanted members of a shard, in tar order.

        Streaming (the shard is read front to back once). With latents, the stream is the
        sidecar latent shard, and each recording's physics/action members are pulled out of
        the video shard by name instead - a seekable open whose header walk is the only
        thing read besides those members."""
        wanted = self._wanted_extensions()

        def stream(path: Path) -> Iterator[tuple[str, str, IO[bytes]]]:
            with tarfile.open(path, "r|*") as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    key, ext = split_member_name(os.path.basename(member.name))
                    if ext.lower() not in wanted:
                        continue
                    yield key, ext.lower(), open_member(tar, member)

        if self.latents_dir is None:
            yield from stream(shard_path)
            return

        sidecar_exts = tuple(ext for ext in wanted if ext != LATENTS_EXTENSION)
        with tarfile.open(shard_path) as video_tar:
            by_name = {
                "".join(split_member_name(os.path.basename(m.name))): m
                for m in video_tar.getmembers()
                if m.isfile()
            }
            for key, ext, f_obj in stream(self.latents_dir / shard_path.name):
                yield key, ext, f_obj
                for side_ext in sidecar_exts:
                    member = by_name.get(f"{key}{side_ext}")
                    if member is None:
                        continue  # the walk reports the incomplete recording
                    yield key, side_ext, open_member(video_tar, member)

    def _walk_matches(self, shard_path: Path) -> Iterator[list[_Unit]]:
        """Seekable per-match walk: extract one physics member and the action members per
        match; every other payload (the mp4s, the duplicate physics streams) is seeked over."""
        matches_here = {
            match_id: es
            for match_id, es in self.entries_by_match.items()
            if next(iter(es.values()))["shard"] == shard_path.name
        }
        need_actions = "actions" in self.modalities
        # match_id -> {"physics": lines | None, "actions": {key: ActionTensors}}
        buffered: dict[str, dict] = {}

        def match_complete(buf: dict) -> bool:
            return buf["physics"] is not None and (
                not need_actions or len(buf["actions"]) == self.n_players
            )

        with tarfile.open(shard_path) as tar:
            for member in tar:
                name = os.path.basename(member.name)
                key, ext = split_member_name(name)
                match_id = self.match_of.get(key)
                if match_id is None or match_id not in matches_here:
                    continue
                buf = buffered.setdefault(match_id, {"physics": None, "actions": {}})
                if ext == ".physics.jsonl" and buf["physics"] is None:
                    buf["physics"] = open_member(tar, member).read().decode().splitlines()
                elif ext == ".jsonl" and need_actions:
                    entry = self.index_entry_lookup[key]
                    buf["actions"][key] = self._parse_actions(
                        open_member(tar, member), entry["frames"] / entry["duration"]
                    )
                else:
                    continue
                if match_complete(buf):
                    del buffered[match_id]
                    yield self._flush_match(match_id, buf)
        if buffered:
            logger.warning(f"{len(buffered)} matches missing members in {shard_path.name}")

    def _flush_match(self, match_id: str, buf: dict) -> list[_Unit]:
        """One match's members into ready per-match sample dicts (no decode needed)."""
        entries = sorted(
            self.entries_by_match[match_id].values(), key=lambda e: e["gi_metadata"]["player_id"]
        )
        frames = min(e["frames"] for e in entries)
        fps = entries[0]["frames"] / entries[0]["duration"]
        states, replay = self.spec.parse_with_replay(buf["physics"])
        action_streams = [buf["actions"][e["key"]] for e in entries] if buf["actions"] else []

        try:
            indices, valid, stride = self._cut_and_validate(
                frames, fps, states, replay, action_streams
            )
        except ValueError:
            return []
        starts = self._window_starts(
            valid, indices, self._native_action_group(action_streams, stride)
        )
        self._log_progress(bool(starts))
        map_id = self.map_id_by_key.get(entries[0]["key"], -1)

        units: list[_Unit] = []
        for start in starts:
            frame_indices = list(indices[start : start + self.num_frames])
            if self._splits_action_step(action_streams, frame_indices, stride):
                continue  # the replay cut split one of the frame groups an action step covers
            sample: dict = {
                "physical_states": states[frame_indices],
                "metadata": MedalClipMetadata(
                    key=match_id, frame_indices=frame_indices, match_id=match_id
                ),
            }
            if self.maps:
                sample["map_id"] = map_id
            if action_streams:
                sample["actions"] = stack_action_tensors(
                    [self._gather_actions(a, frame_indices, stride) for a in action_streams]
                )
            units.append(sample)
        return units

    # --- iteration --------------------------------------------------------------------------

    def _compute_total_clips(self) -> int:
        """Upper bound on yielded samples: validity failures and decode errors are not
        detectable from the index alone."""

        def entry_windows(frames: int, duration: float) -> int:
            if duration <= 0 or frames < self.num_frames:
                return 0
            try:
                stride = self._stride(frames / duration)
            except ValueError:
                return 0
            return (frames // stride) // self.num_frames

        if self.per_match or self.n_players > 1:
            total = 0
            for es in self.entries_by_match.values():
                frames = min(e["frames"] for e in es.values())
                duration = min(e["duration"] for e in es.values())
                per_match = entry_windows(frames, duration)
                if self.clips_per_recording is not None:
                    per_match = min(per_match, self.clips_per_recording)
                total += per_match if self.per_match else per_match * self.n_players
            return total

        total = 0
        for entry in self.index["entries"]:
            n = entry_windows(entry["frames"], entry["duration"])
            if self.clips_per_recording is not None:
                n = min(n, self.clips_per_recording)
            total += n
        return total

    def _process_shard_sequentially(self, shard_path: Path) -> Iterator[list[_Unit]]:
        if self.per_match:
            yield from self._walk_matches(shard_path)
        elif self.n_players > 1:
            yield from self._walk_match_groups(shard_path)
        else:
            yield from self._walk_recordings(shard_path)

    def __iter__(self) -> Iterator[dict]:
        """Yield sample dicts, no batching. Units (a window's aligned perspectives, or a
        ready per-match sample) are pooled, shuffled and decoded by a thread pool."""
        worker_info = get_worker_info()
        dist = get_distributed_settings()
        rank, world_size = dist.rank, dist.world_size
        if worker_info:
            worker_id, num_workers = worker_info.id, worker_info.num_workers
            rng = random.Random(self.seed + rank * num_workers + worker_id)
        else:
            worker_id, num_workers = 0, 1
            rng = random.Random(self.seed + rank)

        my_shards = self.available_shards[rank::world_size]
        my_shards = my_shards[worker_id::num_workers]
        if self.shuffle:
            rng.shuffle(my_shards)
            self._clip_offset_rng = rng

        def get_unit_lists():
            # A worker with no shards (small test set/many workers) must finish cleanly
            # instead of blocking the loader forever.
            if not my_shards:
                return
            for _epoch in count() if self.infinite else range(1):
                produced, long_stretches = False, self.n_long_stretches
                for shard_path in my_shards:
                    for units in self._process_shard_sequentially(shard_path):
                        produced = produced or bool(units)
                        yield units
                if self.infinite and not produced and self.n_long_stretches == long_stretches:
                    # No stretch could hold a window at any offset, so every later pass is the
                    # same empty walk: a silent hang, with the DataLoader blocked on this
                    # worker. Fail instead. (A pass that did see one may just have drawn
                    # unlucky random offsets; the next can still yield.)
                    raise RuntimeError(
                        f"rank {rank} worker {worker_id}: a full pass over its "
                        f"{len(my_shards)} shard(s) of {self.index_path} produced no window "
                        f"({self.n_units} recordings/matches flushed, {self.n_skipped} without a "
                        f"valid window); with infinite=True it would loop forever. Check "
                        f"num_frames={self.num_frames}, target_fps={self.target_fps}, the "
                        "modalities' validity and omit_replays against this data."
                    )
                if self.shuffle:
                    rng.shuffle(my_shards)

        unit_lists = get_unit_lists()
        unit_queue: deque[_Unit] = deque()

        def refill_queue():
            """Pull units until we have enough to shuffle well, or the source is exhausted."""
            temp_pool = []
            while len(temp_pool) < self.shuffle_buffer_size:
                try:
                    new_units = next(unit_lists)
                    if new_units:
                        temp_pool.extend(new_units)
                except StopIteration:
                    break
            if not temp_pool:
                return False
            if self.shuffle:
                rng.shuffle(temp_pool)
            unit_queue.extend(temp_pool)
            return True

        refill_queue()

        if self.per_match:
            # Per-match units are ready sample dicts: no decode work, so no thread pool -
            # its completion order would also break the fixed-seed determinism evals rely on.
            while unit_queue or refill_queue():
                yield unit_queue.popleft()
            return

        with ThreadPoolExecutor(max_workers=self.max_concurrent_threads) as pool:
            futures = set()

            def submit_next():
                while len(futures) < self.max_concurrent_threads:
                    if not unit_queue:
                        if not refill_queue():
                            return False  # no more work
                    futures.add(pool.submit(self._decode_unit, unit_queue.popleft()))
                return True

            submit_next()
            while futures:
                done, futures = wait(futures, return_when=FIRST_COMPLETED)
                for fut in done:
                    for result in fut.result():  # list[dict | Exception]
                        if isinstance(result, Exception):
                            raise result
                        yield result
                submit_next()


def rank_batches(n_clips: int, batch_size: int, rank: int, world_size: int) -> list[int]:
    """The global batches of a clip list a rank scores, in order: the list cut into batches of
    `batch_size` in list order (batch b is clips[b * batch_size : (b + 1) * batch_size]) and
    dealt round-robin, rank r taking batches r, r + world_size, ... The batches themselves (which
    clips share one) are the same at any world size that divides their number."""
    n_batches, remainder = divmod(n_clips, batch_size)
    assert remainder == 0 and n_batches % world_size == 0, (
        f"{n_clips} clips do not cut into batches of {batch_size} dealt evenly to "
        f"{world_size} ranks"
    )
    return list(range(rank, n_batches, world_size))


class ClipListDataset(IterableDataset):
    """A fixed list of windows, (recording key, first native frame), so the clips scored and how
    they are batched do not depend on the world size or the worker count: rank r loads the
    global batches `rank_batches` gives it, in order. Worker w of n loads the rank's batches
    w, w + n, ..., which the DataLoader's round-robin over workers puts back in order. The rank
    is read at construction, in the process that owns the process group."""

    def __init__(self, dataset: UnifiedDataset, clips: Sequence[tuple[str, int]], batch_size: int):
        self.dataset = dataset
        self.clips = [(str(key), int(start)) for key, start in clips]
        self.batch_size = batch_size
        self.dist = get_distributed_settings()
        self.batches = rank_batches(
            len(self.clips), batch_size, self.dist.rank, self.dist.world_size
        )

    def __iter__(self) -> Iterator[dict]:
        worker = get_worker_info()
        worker_id, num_workers = (worker.id, worker.num_workers) if worker else (0, 1)
        for i, b in enumerate(self.batches):
            if i % num_workers == worker_id:
                for key, start in self.clips[b * self.batch_size : (b + 1) * self.batch_size]:
                    yield self.dataset.load_window(key, start)


def resize_frames(frames: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """CPU bilinear+antialias resize of (T, C, H, W) uint8 frames, in chunks of 32."""
    chunks = []
    for i in range(0, frames.shape[0], 32):
        chunk = torch.nn.functional.interpolate(
            frames[i : i + 32].float(), (height, width), mode="bilinear", antialias=True
        )
        chunks.append(chunk.round_().clamp_(0, 255).to(torch.uint8))
    return torch.cat(chunks)


def collate_unified(items: list[dict]) -> tuple[Batch, list[MedalClipMetadata]]:
    metadata = [item.pop("metadata") for item in items]
    first = items[0]
    fields: dict = {}
    if "video" in first:
        fields["video"] = torch.stack([item["video"] for item in items])
    if "latents" in first:
        fields["latents"] = torch.stack([item["latents"] for item in items])
    if "actions" in first:
        fields["actions"] = stack_action_tensors([item["actions"] for item in items])
    if "physical_states" in first:
        fields["physical_states"] = torch.stack([item["physical_states"] for item in items])
    if "slot" in first:
        fields["slot"] = torch.tensor([item["slot"] for item in items], dtype=torch.long)
    if "map_id" in first:
        fields["map_id"] = torch.tensor([item["map_id"] for item in items], dtype=torch.long)
    return Batch(**fields), metadata


def create_unified_dataloader(
    index_path: Path | str,
    modalities: Sequence[str],
    num_frames: int,
    target_fps: int,
    action_target_fps: int | None = None,
    valid_keys: Sequence[str] | None = None,
    exclude_physical_states: Sequence[str] = (),
    omit_replays: bool = False,
    transform: Callable | None = None,
    maps: Sequence[str] = (),
    n_players: int = 1,
    clips_per_recording: int | None = None,
    batch_size: int = 4,
    shuffle: bool = True,
    seed: int = 2025,
    num_workers: int = 8,
    prefetch_factor: int = 2,
    max_concurrent_threads: int = 16,
    shuffle_buffer_size: int = 100,
    infinite: bool = False,
    latents_dir: Path | str | None = None,
    per_match: bool | None = None,
    clips: Sequence[tuple[str, int]] | None = None,
    state_schema: str | None = None,
    nominal_fps: float | None = None,
) -> DataLoader[tuple[Batch, list[MedalClipMetadata]]]:
    """`clips` (recording key, first native frame) loads exactly those windows instead of
    drawing them, dealt to the ranks and batched in list order (`ClipListDataset`)."""
    dataset = UnifiedDataset(
        index_path=Path(index_path),
        modalities=modalities,
        num_frames=num_frames,
        target_fps=target_fps,
        action_target_fps=action_target_fps,
        valid_keys=valid_keys,
        exclude_physical_states=exclude_physical_states,
        omit_replays=omit_replays,
        transform_video=transform,
        maps=maps,
        n_players=n_players,
        clips_per_recording=clips_per_recording,
        shuffle=shuffle,
        seed=seed,
        max_concurrent_threads=max_concurrent_threads,
        shuffle_buffer_size=shuffle_buffer_size,
        infinite=infinite,
        latents_dir=latents_dir,
        per_match=per_match,
        state_schema=state_schema,
        nominal_fps=nominal_fps,
    )

    # Grouped video batches hold the n_players aligned perspectives of `batch_size` matches
    # concatenated along the batch dim; the model chunks them back apart. Per-match samples
    # already stack the perspectives inside their ActionTensors.
    samples_per_batch = batch_size * (n_players if not dataset.per_match else 1)
    return DataLoader(
        dataset if clips is None else ClipListDataset(dataset, clips, batch_size),
        batch_size=samples_per_batch,
        num_workers=num_workers,
        # prefetch_factor is only valid with worker subprocesses
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_unified,
        worker_init_fn=_worker_logging,
    )


def _worker_logging(_: int) -> None:
    """A worker is forked with the trainer's log handlers, Rich console and wandb capture
    included, and a lock one of the trainer's threads held at fork time never opens in the
    child: the worker then blocks on its first log line for good. Log through fresh handlers
    on the raw stderr fd."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handler = logging.StreamHandler(open(2, "w", buffering=1, closefd=False))
    handler.setFormatter(logging.Formatter("%(message)s"))
    root.addHandler(handler)


def dataset_kwargs(dataset_cfg) -> dict:
    """The loader kwargs a dataset config adds beyond the Rocket League defaults: its state
    schema and the frame clock (`dataset.state_schema`, `dataset.nominal_fps`). Empty for
    every RL dataset config, so their loaders are built exactly as before."""
    out: dict = {}
    if dataset_cfg is None:
        return out
    schema = dataset_cfg.get("state_schema")
    if schema not in (None, "rocket_league"):
        out["state_schema"] = str(schema)
    if dataset_cfg.get("nominal_fps") is not None:
        out["nominal_fps"] = float(dataset_cfg.nominal_fps)
    return out


def render_size(dataset_cfg) -> tuple[int, int]:
    """(height, width) the dataset's frames are resized to for the codec: `dataset.render_height`
    / `render_width`, by default the Rocket League codec's 288 x 512."""
    if dataset_cfg is None:
        return 288, 512
    return int(dataset_cfg.get("render_height", 288)), int(dataset_cfg.get("render_width", 512))
