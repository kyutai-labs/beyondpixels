"""Clip loader for the dual-stream model: video, per-frame physical states, the ego slot, and
the ego actions when a model asks for them.

A thin layer over `data.unified_dataset`, which owns the tar walk, the frame-rate stride, the
replay cut and the per-frame validity. The one convention added here: the states are a
prediction target, so each clip's quaternion tracks are sign-canonicalized along time and
pinned to the hemisphere of the clip's first frame (see `data.physical_states`).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from data.actions import stack_action_tensors
from data.batch import Batch
from data.physical_states import (
    PhysicalStateSpec,
    canonicalize_quaternions,
    pin_quaternion_hemisphere,
)
from data.unified_dataset import create_unified_dataloader

logger = logging.getLogger(__name__)

DEFAULT_EXCLUDE = ("cars.player_id", "cars.is_local")
#: What a mixed-modality *source* carries. "paired" is the recorded corpus, the only data with
#: both streams; "state_only" is rlsynth, which has no camera; "video_only" is a recording
#: exported without physics.
MIX_MODALITIES = ("paired", "state_only", "video_only")


def canonical_states(states: torch.Tensor, quat_groups: list[list[int]]) -> torch.Tensor:
    """(B, T, D) states with every quaternion track sign-consistent along time and w >= 0 on
    the first frame, so q and -q do not both appear as targets for the same rotation."""
    return pin_quaternion_hemisphere(canonicalize_quaternions(states, quat_groups), quat_groups)


class ClipLoader:
    """Iterates a unified dataloader as `Batch`es whose states are canonical."""

    def __init__(self, dataloader: DataLoader, quat_groups: list[list[int]]):
        self.dataloader = dataloader
        self.quat_groups = quat_groups

    def __iter__(self) -> Iterator[Batch]:
        for batch, _metadata in self.dataloader:
            # Only a video-only source arrives without states (see `MixedClipLoader`).
            if batch.physical_states is not None:
                batch.physical_states = canonical_states(batch.physical_states, self.quat_groups)
            yield batch

    def __len__(self) -> int:
        return len(self.dataloader)


def create_clip_dataloader(
    index_path: Path | str,
    batch_size: int,
    seed: int,
    clip_length: int = 80,
    clips_per_recording: int = 8,
    exclude_physical_states: Sequence[str] = DEFAULT_EXCLUDE,
    omit_replays: bool = False,
    action_keys: Sequence[str] | None = None,
    target_fps: int = 20,
    shuffle: bool = True,
    shuffle_buffer_size: int = 64,
    max_concurrent_threads: int = 2,
    num_workers: int = 4,
    prefetch_factor: int = 2,
    infinite: bool = False,
    maps: Sequence[str] = (),
    latents_dir: Path | str | None = None,
    modality: str = "paired",
    state_schema: str | None = None,
    nominal_fps: float | None = None,
) -> ClipLoader:
    """Clips of `clip_length` frames at `target_fps` with their states; the ego actions too
    iff `action_keys` is given, since parsing them costs ~0.75 s per recording.

    Video comes at the recording's resolution; `DualStreamModel.preprocess_batch` resizes it on
    the GPU, where a batch costs milliseconds against seconds of worker CPU. With `latents_dir`
    (see `scripts/precompute_renderer_latents.py`) the clips carry the codec's precomputed
    latents instead of video, so no frame is decoded or encoded at all.

    `modality` drops a stream for one source of a mixed-modality mix (`MixedClipLoader`):
    "state_only" reads one perspective's states and own actions with no video, "video_only"
    the video with no states (and so no ego slot or arena).
    """
    assert modality in MIX_MODALITIES, f"unknown modality {modality!r}, expected {MIX_MODALITIES}"
    if modality == "state_only":
        latents_dir = None  # nothing to read it for, and a store would redirect the shard walk
    pixels = ["video"] if latents_dir is None else ["latents"]
    streams = {
        "paired": [*pixels, "states"],
        "state_only": ["states"],
        # A video-only part of a recorded corpus still reads its states, only to cut the goal
        # replays (the replay markers live in the states); the mix drops them afterwards. A
        # source with no states (human captures) has no replays to cut: omit_replays=False.
        "video_only": [*pixels, "states"] if omit_replays else pixels,
    }[modality]
    dataloader = create_unified_dataloader(
        index_path=index_path,
        modalities=streams + (["actions"] if action_keys is not None else []),
        num_frames=clip_length,
        target_fps=target_fps,
        valid_keys=action_keys,
        exclude_physical_states=exclude_physical_states,
        omit_replays=omit_replays,
        latents_dir=latents_dir,
        maps=maps,
        clips_per_recording=clips_per_recording,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        max_concurrent_threads=max_concurrent_threads,
        shuffle_buffer_size=shuffle_buffer_size,
        infinite=infinite,
        # A state-only seat is still one perspective: its ego slot and its own keys.
        per_match=False,
        **({"state_schema": state_schema} if state_schema is not None else {}),
        **({"nominal_fps": nominal_fps} if nominal_fps is not None else {}),
    )
    spec = PhysicalStateSpec(tuple(exclude_physical_states), schema=state_schema)
    return ClipLoader(dataloader, spec.quaternion_index_groups())


# --- mixed modality: paired, state-only and video-only sources in one training stream ---------


def largest_remainder(total: int, weights: Sequence[float]) -> list[int]:
    """Apportion `total` whole seats in proportion to `weights`."""
    assert total >= 0
    pool = float(sum(weights))
    assert pool > 0, "weights must not be all zero"
    exact = [total * w / pool for w in weights]
    seats = [int(x) for x in exact]
    order = sorted(range(len(weights)), key=lambda i: exact[i] - int(exact[i]), reverse=True)
    for i in order[: total - sum(seats)]:
        seats[i] += 1
    return seats


def mix_schedule(
    batch_size: int, weights: Sequence[float], paired: Sequence[int], cycle: int = 64
) -> tuple[int, list[int]]:
    """How a mixed batch is composed: paired seats per batch, then a rotation for the rest.

    *Every batch needs a paired clip*: paired clips are the only ones carrying both streams, so
    without one a step can leave a head with no gradient at all, which DDP raises on. *Every
    source needs to appear*: at the recipe's per-GPU batch of 3, four sources cannot all sit in
    one batch, and a fixed per-batch composition would starve one forever.

    So the paired seats are fixed per batch (at least one) and the remaining seats cycle through
    a deterministic schedule over the other sources, apportioned by largest remainder over
    `cycle` seats and spread evenly, so any prefix of it (a short run, one worker's slice) is
    already near the requested ratio. The paired seat is therefore a *floor*: a ratio asking for
    less paired data than one seat per batch does not get it (`MixedClipLoader.realized_share`).

    Returns `(paired_seats_per_batch, schedule)`, the schedule being source indices to cycle.
    """
    assert batch_size >= 1, "a mix needs at least one clip per batch"
    assert paired, "a mix needs a paired source: it is the only one that trains both streams"
    pool = float(sum(weights))
    assert pool > 0, "mix weights must not be all zero"
    paired_weight = sum(weights[i] for i in paired)
    assert paired_weight > 0, (
        "the paired sources have zero weight between them; a step could then leave one of the "
        "two heads without a gradient, which DDP raises on"
    )
    n_paired = max(1, round(batch_size * paired_weight / pool))
    rest = [i for i in range(len(weights)) if i not in set(paired) and weights[i] > 0]
    if n_paired >= batch_size or not rest:
        return batch_size, []
    seats = largest_remainder(cycle, [weights[i] for i in rest])
    slots = sorted(((k + 0.5) / n, i) for i, n in zip(rest, seats) if n for k in range(n))
    assert slots, "no seats left for the unpaired sources; raise `cycle` or lower the ratio"
    return n_paired, [i for _, i in slots]


def free_schedule(weights: Sequence[float], cycle: int = 64) -> list[int]:
    """A rotation over *every* source, paired included, with no per-batch floor: seats are
    apportioned by largest remainder over `cycle` and spread evenly, and batches are cut from
    the rotation in order. Used when a sweep needs a paired share below one seat per batch, or
    none at all (`MixedClipLoader(paired_floor=False)`). A batch can then hold no paired clip;
    the loss masks a missing stream by multiplication, so both heads still get a (possibly
    zero) gradient every step and DDP has nothing to complain about.
    """
    seats = largest_remainder(cycle, list(weights))
    slots = sorted(((k + 0.5) / n, i) for i, n in enumerate(seats) if n for k in range(n))
    assert slots, "no source has a seat; raise `cycle`"
    return [i for _, i in slots]


class MixedClipLoader:
    """Several single-source `ClipLoader`s of different modalities, one batch at a time.

    Each child is opened with batch size 1 and
    `infinite=True` and shards itself across ranks and workers exactly as it does alone; this
    only decides which child fills the next seat, then fills each sample's missing stream with a
    zero placeholder of the paired shape and flags it in `Batch.has_video` / `has_state`, which
    the model reads as "neither score nor trust this". A video-only sample also gets slot 0: no
    roster names an ego car there.

    The sources differ in raw volume by more than an order of magnitude, so a finite child
    would run dry and quietly shift the mixture away from the ratio the run reports: a child
    that ends ends the mix, with a warning.

    `map_overrides` (one per source, None to keep the clip's own) is the map index for sources
    whose arena is not a real one: rlsynth writes `CHN_Stadium_P` as a label but renders
    nothing, and a video-only export may carry no arena at all.
    """

    def __init__(
        self,
        loaders: Sequence[ClipLoader],
        modalities: Sequence[str],
        weights: Sequence[float],
        batch_size: int,
        map_overrides: Sequence[int | None] | None = None,
        paired_floor: bool = True,
    ):
        assert len(loaders) == len(modalities) == len(weights), "one modality and weight each"
        self.loaders = list(loaders)
        self.modalities = list(modalities)
        self.weights = [float(w) for w in weights]
        self.batch_size = batch_size
        self.map_overrides = list(map_overrides or [None] * len(self.loaders))
        self.paired = [i for i, m in enumerate(self.modalities) if m == "paired"]
        self.paired_floor = paired_floor
        if paired_floor:
            self.n_paired, self.schedule = mix_schedule(batch_size, self.weights, self.paired)
        else:
            self.n_paired, self.schedule = 0, free_schedule(self.weights)
        # Shapes of a placeholder for a stream no sample of a batch carries (set by `_prime`).
        self._like: dict[str, torch.Tensor] = {}
        logger.info(
            "Mixed-modality stream: %d clips/batch, %d paired; realized share per source %s",
            batch_size,
            self.n_paired,
            [f"{m}={s:.1%}" for m, s in zip(self.modalities, self.realized_share())],
        )

    def realized_share(self) -> list[float]:
        """The fraction of clips each source actually contributes, as scheduled."""
        per_batch = [0.0] * len(self.loaders)
        if self.n_paired:
            paired_weights = [self.weights[i] for i in self.paired]
            for i, n in zip(self.paired, largest_remainder(self.n_paired, paired_weights)):
                per_batch[i] += n
        fill = self.batch_size - self.n_paired
        for i in self.schedule:
            per_batch[i] += fill / len(self.schedule)
        return [x / self.batch_size for x in per_batch]

    def __len__(self) -> int:
        return min(len(loader) for loader in self.loaders)

    def __iter__(self) -> Iterator[Batch]:
        iters = [iter(loader) for loader in self.loaders]
        pending: list[list[Batch]] = [[] for _ in self.loaders]
        self._prime(iters, pending)
        paired_seats = (
            largest_remainder(self.n_paired, [self.weights[i] for i in self.paired])
            if self.n_paired
            else []
        )
        cursor = 0
        while True:
            seats = [i for i, n in zip(self.paired, paired_seats) for _ in range(n)]
            for _ in range(self.batch_size - self.n_paired):
                seats.append(self.schedule[cursor % len(self.schedule)])
                cursor += 1
            samples = []
            for i in seats:
                try:
                    samples.append((i, pending[i].pop(0) if pending[i] else next(iters[i])))
                except StopIteration:
                    logger.warning(
                        "Mixed-modality source %d (%s) exhausted; ending the mix. Open the "
                        "children infinite=True to train past a single pass.",
                        i,
                        self.modalities[i],
                    )
                    return
            yield self._merge(samples)

    def _prime(self, iters: list, pending: list[list[Batch]]) -> None:
        """Draw one clip from a pixel-carrying and one from a state-carrying source (kept for
        their own seats later) to learn the placeholder shapes, so a batch with no paired clip,
        or with no clip of one stream at all, can still be collated."""
        for need, ok in (("pix", ("paired", "video_only")), ("state", ("paired", "state_only"))):
            for i, m in enumerate(self.modalities):
                if m in ok:
                    b = next(iters[i])
                    pending[i].append(b)
                    if need == "pix":
                        key = "latents" if b.latents is not None else "video"
                        self._like["pixels_key"] = key
                        self._like["pix"] = torch.zeros_like(getattr(b, key))
                    else:
                        self._like["state"] = torch.zeros_like(b.physical_states)
                        self._like["slot"] = torch.zeros_like(b.slot)
                    break
        assert "pix" in self._like and "state" in self._like, (
            "a mix needs at least one source with pixels and one with states (give the missing "
            "one a tiny weight: it is then opened for shapes but scheduled no seats)"
        )

    def _merge(self, samples: list[tuple[int, Batch]]) -> Batch:
        """One batch from single-clip batches of different modalities; any stream a sample
        lacks is a zero placeholder of the primed shape."""
        assert self._like, "_prime() must run before _merge()"
        pixels = self._like["pixels_key"]
        template = SimpleNamespace(
            physical_states=self._like["state"],
            slot=self._like["slot"],
            **{pixels: self._like["pix"]},
        )
        rows: dict[str, list[torch.Tensor]] = {
            k: [] for k in (pixels, "physical_states", "slot", "map_id")
        }
        actions, has_video, has_state = [], [], []
        for i, b in samples:
            modality = self.modalities[i]
            has_video.append(modality != "state_only")
            has_state.append(modality != "video_only")
            pix = getattr(b, pixels)
            if modality == "state_only":
                pix = torch.zeros_like(getattr(template, pixels))
            assert pix is not None, f"source {i} ({modality}) carries no {pixels}"
            rows[pixels].append(pix)
            if modality == "video_only":
                rows["physical_states"].append(torch.zeros_like(template.physical_states))
                rows["slot"].append(torch.zeros_like(template.slot))
                map_id = torch.full_like(template.slot, -1)
            else:
                rows["physical_states"].append(b.physical_states)
                rows["slot"].append(b.slot)
                map_id = b.map_id if b.map_id is not None else torch.full_like(b.slot, -1)
            if self.map_overrides[i] is not None:
                map_id = torch.full_like(template.slot, self.map_overrides[i])
            rows["map_id"].append(map_id)
            if b.actions is not None:
                actions.append(b.actions)
        assert len(actions) in (0, len(samples)), "some sources carry actions and some do not"
        return Batch(
            **{k: torch.cat(v) for k, v in rows.items()},
            actions=stack_action_tensors(actions) if actions else None,
            has_video=torch.tensor(has_video),
            has_state=torch.tensor(has_state),
        )


def create_mixed_clip_dataloader(
    sources: Sequence[dict],
    weights: Sequence[float],
    batch_size: int,
    seed: int,
    maps: Sequence[str] = (),
    paired_floor: bool = True,
    **shared,
) -> MixedClipLoader:
    """A `MixedClipLoader` over `sources`, one dict each: `index_path`, `modality`, and any
    per-source override of the shared `create_clip_dataloader` arguments (`omit_replays` for
    the corpus, `latents_dir`), plus an optional `map_override` naming the source's arena
    bucket in `maps`. Each child gets its own seed, or they would draw window offsets in
    lockstep.

    A zero-weight source is not opened at all: its workers would otherwise walk shards forever
    for clips nobody draws.
    """
    loaders, modalities, overrides, kept = [], [], [], []
    for i, source in enumerate(sources):
        if weights[i] <= 0:
            continue
        kept.append(weights[i])
        source = dict(source)
        override = source.pop("map_override", None)
        modality = source.get("modality", "paired")
        if override is not None:
            assert override in maps, f"map_override {override!r} not in maps {list(maps)}"
        # The arena check of a source whose arena is overridden (or absent) would only fail.
        child_maps = () if override is not None or modality == "video_only" else maps
        loaders.append(
            create_clip_dataloader(
                batch_size=1,
                seed=seed + 1000 * i,
                infinite=True,
                maps=child_maps,
                **{**shared, **source},
            )
        )
        modalities.append(modality)
        overrides.append(None if override is None else list(maps).index(override))
    return MixedClipLoader(loaders, modalities, kept, batch_size, overrides, paired_floor)
