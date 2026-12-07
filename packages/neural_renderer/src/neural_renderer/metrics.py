"""The video-rollout eval shared by the renderer's and the video world model's training
loops and the physical world model's downstream evals: one clip loader (seed 38, single
decode thread, every modality any of them reads), one streamed rollout protocol, one
gFID/gFDD/gPSNR/drift computation and one rollout panel - so a renderer scored during its own
training, a renderer driven by a WM's predicted states and a video world model driven by the
clip's actions are measured by the same code on the same clips (`ScoredRollout` is what a
model plugs in; `predict_states` swaps the renderer's conditioning, nothing else)."""

from __future__ import annotations

import functools
import json
import logging
import math
import os
import random
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import tqdm
import wandb
from cdfvd.fvd import load_i3d_model
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf, open_dict
from PIL import Image, ImageDraw, ImageFont
from pytorch_fid.inception import InceptionV3

from data.batch import Batch
from data.unified_dataset import (
    create_unified_dataloader,
    dataset_kwargs,
    rank_batches,
    render_size,
    resize_frames,
)
from neural_renderer.video_model import VideoNeuralRenderer
from physical_world_model.viz import (
    FIELD_X,
    FIELD_Y,
    FieldIndices,
    PositionIndices,
    field_indices_for,
    position_radar,
    radar,
    vector_to_frame_state,
)
from training.checkpoints import resolve_checkpoint
from training.distributed_utils import get_distributed_settings
from training.validation.distributed_metric import DistributedMetric
from training.validation.frechet import SlicedFrechetMetric
from training.validation.image_metrics import DinoForMetrics, PSNRMetric, dino_cos_distance

logger = logging.getLogger(__name__)

INCEPTION_FID_DIM = 2048
I3D_FVD_DIM = 400  # Kinetics logits, the FVD feature
FVD_CLIP_FRAMES = 16  # FVD scores fixed-length clips; a rollout is cut into these
I3D_RESOLUTION = (224, 224)
I3D_WEIGHTS = "i3d_pretrained_400.pt"  # cdfvd's, looked up in <torch hub dir>/checkpoints
RENDER_HEIGHT, RENDER_WIDTH = 288, 512  # the codec's training resolution
DINO_CHUNK_SIZE = 128
I3D_CHUNK_SIZE = 32

_metric_models: tuple[InceptionV3, DinoForMetrics, torch.nn.Module] | None = None

#: Diagnostics: when set, every RolloutImageMetrics.update also saves the batch's per-frame
#: features (Inception, pooled DINO, I3D) and paired scores here, for offline analysis.
DUMP_DIR = (
    Path(os.environ["GEN_METRICS_DUMP_DIR"]) if os.environ.get("GEN_METRICS_DUMP_DIR") else None
)


def amp_context():
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def get_metric_models(
    device: torch.device | int | str,
) -> tuple[InceptionV3, DinoForMetrics, torch.nn.Module]:
    """Inception (gFID), DINO (gFDD, drift) and I3D (gFVD), loaded once. Rank 0 loads first:
    the weights download into a shared cache on first use."""
    global _metric_models
    if _metric_models is None:
        first = not dist.is_initialized() or dist.get_rank() == 0
        if not first:
            dist.barrier()
        inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[INCEPTION_FID_DIM]]).to(device)
        inception.requires_grad_(False)
        inception.eval()
        dino = DinoForMetrics(model_size="base").to(device)
        # cdfvd keeps the I3D weights in its own package dir and fetches them from GitHub when
        # missing, so every fresh venv would download them: read the hub cache's copy instead.
        i3d_path = Path(torch.hub.get_dir()) / "checkpoints" / I3D_WEIGHTS
        i3d = load_i3d_model(
            torch.device(device), str(i3d_path) if i3d_path.is_file() else None
        ).requires_grad_(False)
        if first and dist.is_initialized():
            dist.barrier()
        _metric_models = (inception, dino, i3d)
    return _metric_models


def fvd_clips(frames: torch.Tensor) -> torch.Tensor:
    """(b, t, 3, H, W) video in [0, 1] as I3D input: the non-overlapping `FVD_CLIP_FRAMES`
    windows of every video (a trailing partial window dropped), resized to I3D's resolution
    and scaled to [-1, 1], (b * windows, 3, FVD_CLIP_FRAMES, h, w)."""
    b, t = frames.shape[:2]
    n_windows = t // FVD_CLIP_FRAMES
    clips = frames[:, : n_windows * FVD_CLIP_FRAMES].flatten(0, 1)
    clips = F.interpolate(clips, size=I3D_RESOLUTION, mode="bilinear", align_corners=False)
    clips = clips.unflatten(0, (b * n_windows, FVD_CLIP_FRAMES)).transpose(1, 2)
    return clips * 2 - 1


def latents_kwargs(cfg: DictConfig, latents_dir: str | None) -> dict:
    """Dataloader kwargs reading precomputed latents from `latents_dir` in place of video,
    after checking they come from the renderer's codec at the renderer's resolution."""
    if latents_dir is None:
        return {}
    manifest = json.loads((Path(latents_dir) / "manifest.json").read_text())
    codec = str(resolve_checkpoint(cfg.model.architecture.config.codec_checkpoint))
    assert str(resolve_checkpoint(manifest["codec_checkpoint"])) == codec, (
        f"{latents_dir} holds latents of {manifest['codec_checkpoint']}, the renderer uses {codec}"
    )
    assert (manifest["height"], manifest["width"]) == render_size(cfg.dataset), manifest
    return {"modalities": ["latents", "states"], "transform": None, "latents_dir": latents_dir}


CONFIG_DIR = Path(__file__).resolve().parents[3] / "training" / "config"
#: The fixed clip lists the evals score (scripts/build_eval_clips.py): `test` is the paper's 240
#: test windows, `val` 240 windows of the test matches none of them comes from.
EVAL_CLIPS_DIR = Path(__file__).resolve().parent / "eval_clips"
#: How an eval seeds its sampling: per global batch (`batch_seed`), so a clip's noise does not
#: depend on the world size. `eval_config` records it and `check_protocol` requires it.
SEEDING = "per_batch"


def batch_seed(seed: int, batch: int) -> int:
    """The torch seed global batch `batch` of an eval at sampling seed `seed` is rolled out
    under: distinct across batches and across the seeds an eval is scored at."""
    return seed * 100_003 + batch


def eval_config(clips: str | None = "test", overrides: Sequence[str] = ()) -> DictConfig:
    """The data and protocol every eval of a video model scores under, from one place: the
    release renderer config's `dataset` and `metrics` sections (test index, maps, omit_replays,
    the state layout, the loader's clips_per_recording and shuffle buffer, rollout_context /
    rollout_generate, decoder_context, batch_size, n_frames), `overrides` on top, and the clip
    list `metrics.clips` (None draws the clips at random, which ties them to the geometry) and
    the seeding rule `metrics.seeding` (`SEEDING`)."""
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(config_name="train_video_neural_renderer", overrides=list(overrides))
    with open_dict(cfg):
        cfg.metrics.clips = clips
        cfg.metrics.seeding = SEEDING
    return cfg


def check_protocol(cfg: DictConfig, model_cfg: DictConfig) -> None:
    """A scored model's saved config agrees with the protocol `cfg` on what picks its clips and
    lays out its states, so a drifted run config cannot silently score other data; and `cfg`
    itself seeds per batch (`SEEDING`), so its numbers do not depend on the world size."""
    seeding = cfg.metrics.get("seeding")
    assert seeding == SEEDING, f"metrics.seeding: protocol {seeding}, required {SEEDING}"
    for key in ("test_webdataset_index", "omit_replays"):
        mine, theirs = cfg.dataset.get(key), model_cfg.dataset.get(key)
        assert str(mine) == str(theirs), f"dataset.{key}: protocol {mine}, model {theirs}"
    # The arena vocabulary: the protocol's arenas must be the model's first ones, in order, so a
    # test clip's map index means the same arena to both. A model may append tokens of its own
    # after them (the mixed-modality DSWM's `rlsynth` and `unknown`), which no test clip uses.
    mine, theirs = list(cfg.dataset.get("maps") or []), list(model_cfg.dataset.get("maps") or [])
    assert theirs[: len(mine)] == mine, f"dataset.maps: protocol {mine}, model {theirs}"
    architecture = OmegaConf.select(model_cfg, "model.architecture.config", default={})
    for key in ("exclude_physical_states", "fps"):
        if architecture.get(key) is not None:
            mine = cfg.model.architecture.config[key]
            assert str(mine) == str(architecture[key]), (
                f"{key}: protocol {mine}, model {architecture[key]}"
            )


@functools.cache
def load_clips(name: str) -> dict:
    """A clip list: `name` under eval_clips/ or a path to its JSON (index, num_frames, clips)."""
    path = Path(name) if name.endswith(".json") else EVAL_CLIPS_DIR / f"{name}.json"
    return json.loads(path.read_text())


def metrics_batches(cfg: DictConfig, world_size: int) -> int:
    """Batches per rank in one metrics pass: the whole clip list, or with drawn clips enough
    batches for `metrics.n_frames` generated frames."""
    per_step = int(cfg.metrics.batch_size) * world_size
    if cfg.metrics.get("clips"):
        n_clips = len(load_clips(cfg.metrics.clips)["clips"])
        return len(rank_batches(n_clips, int(cfg.metrics.batch_size), 0, world_size))
    return math.ceil(int(cfg.metrics.n_frames) / (per_step * int(cfg.metrics.rollout_generate)))


class RecordedClips:
    """A metrics loader's iterator that seeds each batch's sampling and remembers which clips,
    (recording key, first native frame), each batch held.

    The rank's k-th batch is global batch b = rank + k * world_size (the deal of
    `data.unified_dataset.rank_batches`), and it is rolled out under
    `torch.manual_seed(batch_seed(seed, b))`, set as the batch is handed out: under a clip list,
    the same clips share a batch and get the same noise at any world size."""

    def __init__(self, dataloader, seed: int):
        self.iterator = iter(dataloader)
        self.seed = int(seed)
        settings = get_distributed_settings()
        self.rank, self.world_size = settings.rank, settings.world_size
        self.local: list[list[tuple[str, int]]] = []

    def __iter__(self):
        return self

    def __next__(self) -> tuple[Batch, list]:
        batch, metadata = next(self.iterator)
        torch.manual_seed(batch_seed(self.seed, self.rank + len(self.local) * self.world_size))
        self.local.append([(m.key, m.frame_indices[0]) for m in metadata])
        return batch, metadata

    def gathered(self) -> list[list]:
        """Every rank's clips in global batch order: under a list, the list itself."""
        per_rank = [self.local]
        if dist.is_initialized():
            per_rank = [None] * dist.get_world_size()
            dist.all_gather_object(per_rank, self.local)
        assert len({len(batches) for batches in per_rank}) == 1, "ranks scored unequal batches"
        return [
            list(clip)
            for k in range(len(per_rank[0]))
            for batches in per_rank
            for clip in batches[k]
        ]


def _resize(cfg: DictConfig):
    """The loader transform resizing frames to the dataset's codec resolution (RENDER_HEIGHT x
    RENDER_WIDTH for Rocket League)."""
    height, width = render_size(cfg.dataset)
    return partial(resize_frames, height=height, width=width)


def create_dataloaders(cfg: DictConfig):
    common_kwargs = {
        "modalities": ["video", "states"],
        "target_fps": int(cfg.model.architecture.config.fps),
        "transform": _resize(cfg),
        "exclude_physical_states": list(cfg.model.architecture.config.exclude_physical_states),
        "omit_replays": cfg.dataset.get("omit_replays", False),
        "maps": list(cfg.dataset.maps),
        "infinite": True,
        **dataset_kwargs(cfg.dataset),
    }

    train_dataloader = create_unified_dataloader(
        index_path=Path(cfg.dataset.train_webdataset_index),
        batch_size=cfg.run.batch_size,
        seed=cfg.run.seed,
        **(common_kwargs | latents_kwargs(cfg, cfg.dataset.get("train_latents_dir"))),
        **cfg.dataloader,
    )
    eval_kwargs = common_kwargs | dict(
        index_path=Path(cfg.dataset.test_webdataset_index),
        num_frames=cfg.dataloader.num_frames,
        clips_per_recording=cfg.metrics.clips_per_recording,
        shuffle_buffer_size=cfg.metrics.shuffle_buffer_size,
        **EVAL_LOADER_KWARGS,
    )
    # Validation is the training loss, so it reads latents too; the rollout metrics below
    # score pixels against real video and keep decoding it.
    val_dataloader = create_unified_dataloader(
        batch_size=cfg.validation.batch_size or cfg.run.batch_size,
        seed=37,
        **(eval_kwargs | latents_kwargs(cfg, cfg.dataset.get("test_latents_dir"))),
    )
    renderer = cfg.model.architecture.config
    metrics_dataloader = create_metrics_dataloader(
        cfg, renderer.fps, renderer.exclude_physical_states, cfg.dataset.actions.valid_keys
    )
    return train_dataloader, val_dataloader, metrics_dataloader


# A single decode thread emits clips in submission order, so the fixed seeds make every eval
# score the exact same clips, within a run and across runs.
EVAL_LOADER_KWARGS = {"num_workers": 2, "max_concurrent_threads": 1, "prefetch_factor": 1}


def create_metrics_dataloader(
    cfg: DictConfig,
    fps: int,
    exclude_physical_states: Sequence[str],
    valid_keys: Sequence[str],
):
    """The rollout-metrics clip loader: video, states and actions, whichever the scored model
    reads. Every model gets the same modalities because a window is only yielded where all
    of them are valid: this is what makes the clips identical from one model to the next.
    `cfg` supplies the `dataset` and `metrics` sections (every training config has them).
    With `metrics.clips` the loader reads that fixed list, whatever the geometry; without, it
    draws clips per rank and worker, so which clips depends on both."""
    num_frames = int(cfg.metrics.rollout_context) + int(cfg.metrics.rollout_generate)
    clips = None
    if cfg.metrics.get("clips"):
        listed = load_clips(cfg.metrics.clips)
        # the list names its index relative to the data root
        assert str(cfg.dataset.test_webdataset_index).endswith(listed["index"]), listed["index"]
        assert listed["num_frames"] == num_frames, (
            f"clip list {cfg.metrics.clips} holds {listed['num_frames']}-frame windows, "
            f"the rollout needs {num_frames}"
        )
        clips = listed["clips"]
    return create_unified_dataloader(
        index_path=Path(cfg.dataset.test_webdataset_index),
        modalities=["video", "states", "actions"],
        valid_keys=list(valid_keys),
        batch_size=cfg.metrics.batch_size,
        seed=38,
        num_frames=num_frames,
        target_fps=int(fps),
        transform=_resize(cfg),
        clips_per_recording=cfg.metrics.clips_per_recording,
        exclude_physical_states=list(exclude_physical_states),
        omit_replays=cfg.dataset.get("omit_replays", False),
        maps=list(cfg.dataset.maps),
        shuffle_buffer_size=cfg.metrics.shuffle_buffer_size,
        infinite=True,
        clips=clips,
        **EVAL_LOADER_KWARGS,
        **dataset_kwargs(cfg.dataset),
    )


def compile_rollout(model: VideoNeuralRenderer) -> None:
    """Compile the rollout's static-shape hot loop: thousands of single-frame backbone
    forwards and windowed decodes per metrics batch, launch-bound when eager."""
    model.backbone.forward_streaming = torch.compile(
        model.backbone.forward_streaming, dynamic=False
    )
    model.codec.decode = torch.compile(model.codec.decode, dynamic=False)
    model.codec.decode_streaming = torch.compile(model.codec.decode_streaming, dynamic=False)


def load_frozen_renderer(
    checkpoint: str | Path, device: int | torch.device, compile: bool = True
) -> VideoNeuralRenderer:
    """A pretrained renderer for scoring only: no grads, eval mode, rollout loop compiled."""
    device = torch.device("cuda", device) if isinstance(device, int) else device
    renderer = VideoNeuralRenderer.load_from_checkpoint(
        resolve_checkpoint(checkpoint), device=device
    )
    renderer.eval().requires_grad_(False)
    if compile:
        compile_rollout(renderer)
    return renderer


@dataclass(frozen=True)
class ScoredRollout:
    """What the generation metrics need of a model: its streamed rollout of a clip - the
    `metrics.rollout_context` prompt frames continued to the clip's length, (b, t, 3, H, W)
    in [0, 1] with the prompt's codec reconstruction first - the video rate, and the state
    layout of the clips for the radar panels. The model is in eval mode by the caller."""

    rollout: Callable[[Batch, torch.Tensor], torch.Tensor]  # (batch, its states) -> video
    fps: int
    field_names: list[str]
    n_players: int
    schema: object = None  # the clips' data.physical_states.StateSchema; None = Rocket League


def renderer_rollout(model: VideoNeuralRenderer, cfg: DictConfig) -> ScoredRollout:
    """The renderer's serving loop, conditioned on the states it is handed."""

    def rollout(batch: Batch, states: torch.Tensor) -> torch.Tensor:
        return model.sample_rollout_streaming(
            batch.video[:, : int(cfg.metrics.rollout_context)],
            states,
            batch.slot,
            decoder_context=int(cfg.metrics.decoder_context),
            cfg_scale=1.0,
            map_id=batch.map_id,
            decoder_kv_cache=bool(cfg.metrics.get("decoder_kv_cache", False)),
        )

    return ScoredRollout(
        rollout,
        int(model.config.fps),
        model.backbone.spec.field_names,
        model.config.n_players,
        model.backbone.spec.schema,
    )


class RolloutImageMetrics:
    """The image metrics of a rollout pass, off one shared set of features: gFID / gFDD are
    distribution distances between generated and real frames, gFVD between 16-frame clips of
    them; gPSNR and the DINO cos / L2 drifts are paired per frame, so unlike gFDD they also
    penalise a render that looks plausible while ignoring what it was conditioned on. Every
    video model's eval scores through this one class.

    `slice_frames` also scores gFID / gFDD per window of that many generated frames (of
    `n_generate`), keyed `gfid_at_<end>`: the curve of quality against horizon."""

    def __init__(
        self,
        device: torch.device | int | str,
        slice_frames: int | None = None,
        n_generate: int | None = None,
    ):
        self.inception, self.dino, self.i3d = get_metric_models(device)
        self.fid = SlicedFrechetMetric(INCEPTION_FID_DIM, num_slices=1).to(device)
        self.fdd = SlicedFrechetMetric(self.dino.dino_dim, num_slices=1).to(device)
        self.fvd = SlicedFrechetMetric(I3D_FVD_DIM, num_slices=1).to(device)
        self.psnr = PSNRMetric(device=device)
        self.cos_tracker = DistributedMetric(device=device)
        self.l2_tracker = DistributedMetric(device=device)
        self.slice_frames = int(slice_frames) if slice_frames else None
        self._n_dumped = 0
        self.sliced = None
        if self.slice_frames:
            n_slices, remainder = divmod(int(n_generate), self.slice_frames)
            assert remainder == 0, f"rollout_generate is not a multiple of {slice_frames}"
            self.sliced = (
                SlicedFrechetMetric(INCEPTION_FID_DIM, num_slices=n_slices).to(device),
                SlicedFrechetMetric(self.dino.dino_dim, num_slices=n_slices).to(device),
            )

    @torch.no_grad()
    def update(self, gen: torch.Tensor, real: torch.Tensor) -> None:
        """One batch of generated and real frames, both (b, t, 3, H, W) in [0, 1]."""
        self.psnr.update(gen, real)
        frames = torch.cat([gen, real])
        features = torch.cat(
            [
                self.inception(chunk)[0].squeeze(-1).squeeze(-1)
                for chunk in frames.flatten(0, 1).split(DINO_CHUNK_SIZE)
            ]
        )
        gen_features, real_features = features.chunk(2)
        self.fid.update(0, real_features, gen_features)
        dino_features = self.dino.dino_forward(frames, max_chunk_size=DINO_CHUNK_SIZE)
        gen_dino, real_dino = dino_features.chunk(2)
        # Both (b, t) after averaging over the patch grid, as in world_model_metrics.
        l2_drift = F.mse_loss(gen_dino, real_dino, reduction="none").mean(dim=-1)
        self.cos_tracker.update(dino_cos_distance(gen_dino, real_dino))
        self.l2_tracker.update(l2_drift.mean(dim=(2, 3)))
        pooled_dino = dino_features.mean(dim=(-1, -2)).flatten(0, 1)
        gen_pooled, real_pooled = pooled_dino.chunk(2)
        self.fdd.update(0, real_pooled, gen_pooled)
        if self.sliced is not None:
            for metric, real_f, gen_f in (
                (self.sliced[0], real_features, gen_features),
                (self.sliced[1], real_pooled, gen_pooled),
            ):
                update_slices(metric, real_f, gen_f, len(gen), self.slice_frames)
        i3d_features = torch.cat(
            [self.i3d(chunk) for chunk in fvd_clips(frames).split(I3D_CHUNK_SIZE)]
        )
        gen_i3d, real_i3d = i3d_features.chunk(2)
        self.fvd.update(0, real_i3d, gen_i3d)
        if DUMP_DIR is not None:
            self._dump(
                gen,
                real,
                gen_features,
                real_features,
                gen_pooled,
                real_pooled,
                gen_i3d,
                real_i3d,
                gen_dino,
                real_dino,
            )

    def _dump(
        self, gen, real, gen_f, real_f, gen_p, real_p, gen_i3d, real_i3d, gen_dino, real_dino
    ):
        """Per-frame features of this batch to `GEN_METRICS_DUMP_DIR`, one file per rank and
        batch: every metric above can then be recomputed offline on any subset of frames."""
        b = gen.shape[0]
        rank = dist.get_rank() if dist.is_initialized() else 0
        mse = F.mse_loss(gen, real, reduction="none").mean(dim=(2, 3, 4))

        def half(x):
            return x.reshape(b, -1, x.shape[-1]).half().cpu()

        payload = {
            "inception_gen": half(gen_f),
            "inception_real": half(real_f),
            "dino_gen": half(gen_p),
            "dino_real": half(real_p),
            "i3d_gen": half(gen_i3d),
            "i3d_real": half(real_i3d),
            "psnr": (-10 * torch.log10(mse)).float().cpu(),
            "dino_cos": dino_cos_distance(gen_dino, real_dino).float().cpu(),
        }
        DUMP_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(payload, DUMP_DIR / f"rank{rank:02d}_batch{self._n_dumped:03d}.pt")
        self._n_dumped += 1

    def compute(self) -> dict[str, float]:
        gfid, _ = self.fid.compute()
        gfdd, _ = self.fdd.compute()
        gfvd, _ = self.fvd.compute()
        metrics = {
            "gfid": gfid,
            "gfdd": gfdd,
            "gfvd": gfvd,
            "gpsnr": self.psnr.compute_and_reset().item(),
            "dino_cos_drift": self.cos_tracker.compute_and_reset().item(),
            "dino_l2_drift": self.l2_tracker.compute_and_reset().item(),
        }
        if self.sliced is not None:
            # Keyed by the generated frame each window ends at (gfid_at_60 = the 3rd second
            # at 20 fps); every window holds the same number of frames, so they compare.
            for name, metric in zip(("gfid", "gfdd"), self.sliced):
                _, curve = metric.compute()
                for i, value in enumerate(curve):
                    metrics[f"{name}_at_{(i + 1) * self.slice_frames}"] = value
        return metrics


def run_generation_metrics(
    cfg: DictConfig,
    device: torch.device | int | str,
    scored: ScoredRollout,
    iter_dataloader: Iterator[tuple[Batch, list]],
    iter_num: int,
    predict_states: Callable[[Batch], torch.Tensor] | None = None,
    log_step: bool = True,
) -> dict[str, float]:
    """Score `metrics.n_frames` of cfg-free streamed rollouts against ground truth:
    gFID/gFDD/gPSNR per generated frame, plus the DINO cos/L2 drifts from the same features.
    The main process also logs `metrics.viz_n_samples` of its rollouts, drawn at random
    (seeded by step, so two runs display the same clips), as [generated | real | radar]
    panels under a single key whose slider steps through the samples.

    `predict_states` substitutes the states handed to the rollout and the radar panel;
    scoring stays against the ground-truth video."""
    t1 = time.time()
    distributed_settings = get_distributed_settings()
    world_size = dist.get_world_size()
    # Opt-in gFID / gFDD per horizon (`metrics.gfid_slice_frames`): the curve of quality against
    # rollout length, kept apart from the pooled metrics.
    image_metrics = RolloutImageMetrics(
        device, cfg.metrics.get("gfid_slice_frames"), int(cfg.metrics.rollout_generate)
    )

    n_context = int(cfg.metrics.rollout_context)
    n_generate = int(cfg.metrics.rollout_generate)
    batch_size = int(cfg.metrics.batch_size)
    n_batches = metrics_batches(cfg, world_size)

    viz_indices: set[int] = set()
    if distributed_settings.is_main_process:
        n_viz = min(int(cfg.metrics.viz_n_samples), n_batches * batch_size)
        viz_indices = set(random.Random(iter_num).sample(range(n_batches * batch_size), n_viz))
        field_indices = field_indices_for(scored.field_names, scored.n_players, scored.schema)
    videos: list[wandb.Video] = []

    for batch_idx in tqdm.trange(
        n_batches,
        disable=not distributed_settings.is_main_process,
        desc="Generation metrics",
    ):
        batch, _ = next(iter_dataloader)
        batch = batch.to(device)

        with torch.no_grad():
            states = predict_states(batch) if predict_states is not None else batch.physical_states
            with amp_context():
                generated = scored.rollout(batch, states)
            for i in range(generated.shape[0]):
                if batch_idx * batch_size + i not in viz_indices:
                    continue
                gen_clip = generated[i].float().cpu()
                real_clip = batch.video[i].float().cpu() / 255.0
                panel = rollout_panel(
                    gen_clip,
                    real_clip,
                    states[i].float().cpu().numpy(),
                    field_indices,
                    ego_slot=int(batch.slot[i].item()),
                    n_context=n_context,
                )
                videos.append(
                    wandb.Video(
                        (panel * 255).to(torch.uint8).numpy(),
                        fps=scored.fps,
                        format="mp4",
                        caption=f"slot={batch.slot[i].item()}",
                    )
                )
            image_metrics.update(
                generated[:, n_context:].float(), batch.video[:, n_context:].float() / 255.0
            )

    metrics = image_metrics.compute() | {
        "n_frames": n_batches * batch_size * n_generate * world_size,
        "time_min": (time.time() - t1) / 60,
    }
    if image_metrics.slice_frames:
        metrics["n_frames_per_slice"] = (
            metrics["n_frames"] * image_metrics.slice_frames // n_generate
        )

    if distributed_settings.is_main_process:
        logger.info(
            f"Generation metrics at step {iter_num}: "
            + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        )
        # One key per video: a LIST under one key serializes as a batched "videos" object
        # that the wandb UI cannot build media panels from (Media/Video grayed out).
        payload = {f"metrics_video/{k}": v for k, v in metrics.items()} | {
            f"rollouts/video_{i}": video for i, video in enumerate(videos)
        }
        if log_step:
            wandb.log(payload, step=iter_num)
        else:
            # Downstream eval jobs resume the training run, which cannot log into its past:
            # append at the current counter with the training step as its own key.
            wandb.log(payload | {"metrics_video/step": iter_num})

    torch.cuda.empty_cache()
    torch.distributed.barrier()
    return metrics


def update_slices(
    metric: SlicedFrechetMetric,
    real: torch.Tensor,
    gen: torch.Tensor,
    batch_size: int,
    slice_frames: int,
) -> None:
    """Feed (b * t, F) per-frame features, batch-major, into `metric` window by window."""
    real, gen = real.unflatten(0, (batch_size, -1)), gen.unflatten(0, (batch_size, -1))
    for i in range(real.shape[1] // slice_frames):
        window = slice(i * slice_frames, (i + 1) * slice_frames)
        metric.update(i, real[:, window].flatten(0, 1), gen[:, window].flatten(0, 1))


def draw_generated_rectangle(video: torch.Tensor, n_context: int, thickness: int = 4) -> None:
    """Draw a red border on the generated frames (all but the first n_context) of an
    in-place (T, 3, H, W) [0,1] video."""
    red = torch.tensor([1.0, 0.0, 0.0], device=video.device).view(3, 1, 1)
    video[n_context:, :, :thickness, :] = red
    video[n_context:, :, -thickness:, :] = red
    video[n_context:, :, :, :thickness] = red
    video[n_context:, :, :, -thickness:] = red


def anaglyph(gen: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """Grayscale anaglyph diff of two (T, 3, H, W) clips: real in red, prediction in cyan."""
    luma = torch.tensor([0.299, 0.587, 0.114]).view(3, 1, 1)
    gray_real = (real * luma).sum(dim=1)
    gray_gen = (gen * luma).sum(dim=1)
    return torch.stack([gray_real, gray_gen, gray_gen], dim=1)


def draw_anaglyph_legend(frame: torch.Tensor) -> None:
    """In-place: 'red = real / cyan = prediction' in the top-left of one (3, H, W) frame."""
    img = Image.fromarray((frame.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=14)
    draw.text((6, 4), "red = real", fill=(255, 70, 70), font=font)
    draw.text((6, 20), "cyan = prediction", fill=(80, 235, 235), font=font)
    frame.copy_(torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0)


def render_map_track(
    states: np.ndarray,
    field_indices: FieldIndices,
    height: int,
    width: int,
    ego_slot: int | None = None,
    trail_frames: int = 5,
) -> torch.Tensor:
    """Sideways per-frame radar (goals left/right, blue on the left) cropped tight to the
    field, filling the cell height and black-padded to (T, 3, height, width). Under another
    state schema (`PositionIndices`) a plain top-down of the player slots."""
    if isinstance(field_indices, PositionIndices):
        size = min(height, width)
        track = position_radar(states, field_indices, size, ego_slot)
        padded = np.zeros((track.shape[0], height, width, 3), dtype=track.dtype)
        y0, x0 = (height - size) // 2, (width - size) // 2
        padded[:, y0 : y0 + size, x0 : x0 + size] = track
        return torch.from_numpy(padded).permute(0, 3, 1, 2).float() / 255.0
    size = min(height, math.floor(width * FIELD_X / FIELD_Y))
    frames = [vector_to_frame_state(states[t], field_indices) for t in range(states.shape[0])]
    valid = [not np.isnan(states[t]).any() for t in range(states.shape[0])]
    track = np.stack(
        [
            radar(
                frames[t],
                [frames[k] for k in range(max(0, t - trail_frames), t) if valid[k]],
                size=size,
                ego_slot=ego_slot,
                pad=2,
                sideways=True,
            )
            for t in range(states.shape[0])
        ]
    )
    padded = np.zeros((track.shape[0], height, width, 3), dtype=track.dtype)
    y0, x0 = (height - track.shape[1]) // 2, (width - track.shape[2]) // 2
    padded[:, y0 : y0 + track.shape[1], x0 : x0 + track.shape[2]] = track
    return torch.from_numpy(padded).permute(0, 3, 1, 2).float() / 255.0


def rollout_panel(
    gen_clip: torch.Tensor,
    real_clip: torch.Tensor,
    states: np.ndarray,
    field_indices: FieldIndices,
    ego_slot: int,
    n_context: int,
) -> torch.Tensor:
    """2x2 grid over the clip: [prediction | ground truth / anaglyph diff | sideways map]."""
    diff_clip = anaglyph(gen_clip, real_clip)
    draw_anaglyph_legend(diff_clip[0])
    gen_clip = gen_clip.clone()
    draw_generated_rectangle(gen_clip, n_context)
    height, width = gen_clip.shape[-2:]
    map_track = render_map_track(states, field_indices, height, width, ego_slot=ego_slot)
    top = torch.cat([gen_clip, real_clip], dim=-1)
    bottom = torch.cat([diff_clip, map_track], dim=-1)
    return torch.cat([top, bottom], dim=-2).clamp(0, 1)
