import contextlib
import random
import time
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import _train
import hydra
import numpy as np
import torch
import torch.distributed as dist
import tqdm
import wandb
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image, ImageDraw, ImageFont
from torch.nn.parallel import DistributedDataParallel
from wandb.plot import CustomChart

from data.batch import Batch
from data.unified_dataset import dataset_kwargs, render_size
from dual_stream.data import create_clip_dataloader, create_mixed_clip_dataloader
from dual_stream.model import MODES, DualStreamModel
from neural_renderer.metrics import (
    RolloutImageMetrics,
    anaglyph,
    draw_anaglyph_legend,
    draw_generated_rectangle,
    metrics_batches,
    render_map_track,
)
from physical_world_model.viz import FIELD_X, FIELD_Y, FieldIndices, field_indices_for
from training.distributed_utils import get_distributed_settings
from training.lr_schedule import WarmupConstantCosineDecayLR
from training.timing import display_execution_time
from training.training_tracker import periodic_event
from training.validation.distributed_metric import DistributedMetric
from training.validation.state_metrics import StateErrorMetrics

logger = _train.logger


def amp_context(cfg: DictConfig):
    if cfg.run.precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    assert cfg.run.precision == "fp32", f"Unknown precision {cfg.run.precision}"
    return contextlib.nullcontext()


@hydra.main(
    version_base=None,
    config_path="../packages/training/config",
    config_name="train_dual_stream",
)
def train(cfg: DictConfig):
    settings = _train.start(cfg)
    is_main_process, device = settings.is_main_process, settings.device
    output_dir = _train.init_run(
        cfg, _train.default_root("dual_stream"), DualStreamModel.CONFIG_FILENAME
    )

    raw_model: DualStreamModel = instantiate(cfg.model.architecture)
    raw_model.train()
    raw_model.to(device)
    _train.finetune(cfg, raw_model)
    _train.self_forcing(cfg, raw_model)

    if cfg.run.get("compile"):
        raw_model.backbone.forward = torch.compile(raw_model.backbone.forward)
        raw_model.codec.encode = torch.compile(raw_model.codec.encode)
        # The rollouts denoise one 144-token frame per call, which is launch-bound in eager
        # mode. Dynamic shapes, because the kv-cache grows until the window is full.
        raw_model.backbone.forward_streaming = torch.compile(
            raw_model.backbone.forward_streaming, dynamic=True
        )

    ddp_model = DistributedDataParallel(raw_model, device_ids=[device])

    if is_main_process:
        _train.log_param_count(raw_model, "dual-stream world model")

    train_dataloader, val_dataloader, metrics_dataloader, viz_dataloader = create_dataloaders(cfg)

    optimizer = torch.optim.AdamW(
        ddp_model.parameters(),
        **{**cfg.optim.optimizer, "lr": torch.tensor(cfg.optim.optimizer.lr)},
    )
    lr_scheduler = WarmupConstantCosineDecayLR(optimizer, **cfg.optim.scheduler)

    @torch.compile(disable=not cfg.run.get("compile"))
    def optimizer_step():
        optimizer.step()
        lr_scheduler.step()

    iter_train_dataloader = iter(train_dataloader)
    with display_execution_time("Warming up dataloader", print_output=is_main_process):
        next(iter_train_dataloader)

    # Lives across validation passes: its chart panel shows every pass it has kept, which only
    # works because the passes accumulate here rather than in W&B. Not checkpointed, so a
    # resumed run's panel starts from the resume step.
    tau_curves = TauCurves(
        n_bins=int(cfg.validation.tau_bins), max_curves=int(cfg.validation.tau_max_curves)
    )

    training_tracker, checkpoint_manager = _train.tracker_and_checkpoints(
        cfg, raw_model, output_dir, device, optimizer=optimizer, lr_scheduler=lr_scheduler
    )
    start_step = _train.resume(checkpoint_manager, cfg, output_dir) or 0

    for iter_num in range(start_step, int(cfg.run.steps)):
        t_wait = time.perf_counter()
        batch = next(iter_train_dataloader)
        training_tracker.on_data_wait(time.perf_counter() - t_wait)
        batch = raw_model.preprocess_batch(batch.to(device))

        optimizer.zero_grad(set_to_none=True)
        with amp_context(cfg), _train.first_step_timer(cfg, iter_num):
            losses = ddp_model(batch)

        losses["loss_total"].backward()
        optimizer_step()
        checkpoint_manager.model_ema.step()

        training_tracker.on_batch_processed(batch, losses)

        _train.log_step(cfg, iter_num, training_tracker, optimizer, losses)

        if periodic_event(
            iter_num, cfg.validation.val_every, cfg.run.steps, include_0=cfg.validation.val_first
        ):
            with checkpoint_manager.model_ema.average_parameters():
                run_validation(
                    cfg=cfg,
                    device=device,
                    model=raw_model,
                    iter_dataloader=iter(val_dataloader),
                    iter_num=iter_num,
                    tau_curves=tau_curves,
                )

        if periodic_event(
            iter_num, cfg.metrics.metrics_every, cfg.run.steps, include_0=cfg.metrics.metrics_first
        ):
            with checkpoint_manager.model_ema.average_parameters():
                for mode in trained_modes(cfg, cfg.metrics.rollout_modes):
                    if mode == "predict_video":
                        run_generation_metrics(
                            cfg=cfg,
                            device=device,
                            model=raw_model,
                            iter_dataloader=iter(metrics_dataloader),
                            iter_num=iter_num,
                        )
                        continue
                    run_rollout_metrics(
                        cfg=cfg,
                        device=device,
                        model=raw_model,
                        iter_dataloader=iter(metrics_dataloader),
                        iter_num=iter_num,
                        mode=mode,
                    )
                if trained_modes(cfg, ["predict_state"]):
                    run_state_metrics(
                        cfg=cfg,
                        device=device,
                        model=raw_model,
                        iter_dataloader=iter(metrics_dataloader),
                        iter_num=iter_num,
                    )
                run_rollout_viz(
                    cfg=cfg,
                    device=device,
                    model=raw_model,
                    dataloader=viz_dataloader,
                    iter_num=iter_num,
                )

        _train.save_checkpoint(checkpoint_manager, iter_num, losses)

    _train.save_checkpoint(checkpoint_manager, iter_num, losses, final=True)
    logger.info("Done training")
    torch.distributed.destroy_process_group()


def trained_modes(cfg: DictConfig, wanted) -> list[str]:
    """The wanted evaluation modes that this run's `mode_weights` actually train.

    An arm that zeroes a mode out -- `(1, 0, 0)` is the state-conditioned renderer baseline --
    would otherwise spend rollout compute scoring a mode it never learned.
    """
    weights = dict(zip(MODES, cfg.model.architecture.config.mode_weights))
    return [mode for mode in wanted if weights.get(mode, 0.0) > 0.0]


def _decoder_context(cfg: DictConfig) -> int | None:
    """Latents re-decoded per generated frame, or None to decode the rollout in one call."""
    value = cfg.metrics.decoder_context
    return None if value is None else int(value)


def checked_latents_dir(cfg: DictConfig, latents_dir: str | None) -> str | None:
    """`latents_dir` after checking its store holds this model's codec at the clip resolution."""
    if latents_dir is not None:
        _train.check_latents(
            latents_dir, cfg.model.architecture.config.codec_checkpoint, *render_size(cfg.dataset)
        )
    return latents_dir


def create_dataloaders(cfg: DictConfig):
    exclude = list(cfg.model.architecture.config.exclude_physical_states)
    maps = list(cfg.dataset.maps)

    omit_replays = cfg.dataset.get("omit_replays", False)
    # Only an action-conditioned model pays for parsing the action stream.
    architecture = cfg.model.architecture.config
    action_keys = (
        list(architecture.actions.valid_keys)
        if architecture.get("action_conditioning", "none") != "none"
        else None
    )

    # The model's frame rate is the data's: the clips are subsampled to it and the action stream
    # follows, one step per frame the model sees.
    target_fps = int(architecture.fps)

    # The loss only needs latents, so training and validation read precomputed ones when the
    # dataset config points at a store; the rollout passes need pixels either way.
    train_latents = checked_latents_dir(cfg, cfg.dataset.get("train_latents_dir"))
    test_latents = checked_latents_dir(cfg, cfg.dataset.get("test_latents_dir"))

    train_kwargs = dict(
        batch_size=cfg.run.batch_size,
        seed=cfg.run.seed,
        exclude_physical_states=exclude,
        omit_replays=omit_replays,
        action_keys=action_keys,
        target_fps=target_fps,
        maps=maps,
        latents_dir=train_latents,
        **cfg.dataloader,
        **dataset_kwargs(cfg.dataset),
    )
    mix_sources = cfg.dataset.get("mix_sources")
    if mix_sources:
        # Mixed modality (Appendix H.3): paired, state-only and video-only sources interleaved
        # per batch; validation and the rollout metrics stay on the paired test split.
        train_dataloader = create_mixed_clip_dataloader(
            sources=[dict(s) for s in OmegaConf.to_container(mix_sources, resolve=True)],
            weights=list(cfg.dataset.mix_weights),
            paired_floor=bool(cfg.dataset.get("mix_paired_floor", True)),
            **train_kwargs,
        )
    else:
        train_dataloader = create_clip_dataloader(
            index_path=Path(cfg.dataset.train_webdataset_index), infinite=True, **train_kwargs
        )
    eval_kwargs = {
        "index_path": Path(cfg.dataset.test_webdataset_index),
        "exclude_physical_states": exclude,
        "omit_replays": omit_replays,
        "action_keys": action_keys,
        "target_fps": target_fps,
        "maps": maps,
        "clip_length": cfg.dataloader.clip_length,
        "clips_per_recording": cfg.metrics.clips_per_recording,
        "shuffle_buffer_size": cfg.metrics.shuffle_buffer_size,
        "num_workers": 2,
        # A single decode thread emits clips in submission order, so the fixed seeds make
        # every eval score the exact same clips, within a run and across runs.
        "max_concurrent_threads": 1,
        "prefetch_factor": 1,
        "infinite": True,
        **dataset_kwargs(cfg.dataset),
    }
    val_dataloader = create_clip_dataloader(
        batch_size=cfg.validation.batch_size or cfg.run.batch_size,
        seed=37,
        latents_dir=test_latents,
        **eval_kwargs,
    )
    rollout_length = int(cfg.metrics.rollout_context) + int(cfg.metrics.rollout_generate)
    metrics_dataloader = create_clip_dataloader(
        batch_size=cfg.metrics.batch_size,
        seed=38,
        **{**eval_kwargs, "clip_length": rollout_length},
    )
    # Feeds the viz panels for the modes `run_generation_metrics` does not show. Smaller batches,
    # because that pass runs on the main process alone.
    viz_dataloader = create_clip_dataloader(
        batch_size=cfg.metrics.viz_batch_size,
        seed=39,
        **{
            **eval_kwargs,
            "clip_length": rollout_length,
            "clips_per_recording": 2,
            "shuffle_buffer_size": 2,
        },
    )
    return train_dataloader, val_dataloader, metrics_dataloader, viz_dataloader


def all_gather_flat(x: torch.Tensor) -> torch.Tensor:
    """Concatenate one same-shaped tensor per rank.

    The shapes match without padding because every rank walks the same number of validation
    batches at the same batch size and clip length.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return x
    gathered = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, x.contiguous())
    return torch.cat(gathered)


class TauCurves:
    """Binned error-vs-tau curves from past validation passes, so one panel shows them all.

    A custom-chart panel queries the run *summary*, which keeps only the newest value for its
    key, and W&B offers no step slider for it the way it does for media. Logging one chart per
    pass would therefore only ever display the latest. Accumulating the passes inside a single
    table sidesteps that: each log rewrites the summary with the full set, and `lineKey` --
    the step a curve came from -- is what separates them in the panel.

    Only the first pass and the most recent `max_curves - 1` are kept. The first is the useful
    baseline to read a later curve against; keeping every pass would put a hundred
    indistinguishable lines in one legend.
    """

    def __init__(self, n_bins: int, max_curves: int):
        self.n_bins = n_bins
        self.max_curves = max_curves
        self.curves: dict[str, dict[int, tuple[list[float], list[float]]]] = defaultdict(dict)

    def add(self, stream: str, points: torch.Tensor, step: int) -> None:
        """Bin one pass. `points` is (n, 3) of (tau, error, scored).

        Frames the stream was teacher-forced at are dropped, as they are from the loss, so a
        run whose `mode_weights` pin this stream to tau = 1 throughout contributes nothing.
        """
        kept = points[points[:, 2] > 0].cpu()
        if kept.shape[0] == 0:
            return
        tau, err = kept[:, 0], kept[:, 1]
        index = (tau * self.n_bins).long().clamp(max=self.n_bins - 1)
        totals = torch.zeros(self.n_bins).scatter_add_(0, index, err)
        counts = torch.zeros(self.n_bins).scatter_add_(0, index, torch.ones_like(err))
        # Bins no sample landed in are dropped rather than plotted as zero; line_series takes
        # its x values per series, so the curves need not share a grid.
        filled = counts > 0
        centers = (torch.arange(self.n_bins) + 0.5) / self.n_bins
        curves = self.curves[stream]
        curves[step] = (centers[filled].tolist(), (totals[filled] / counts[filled]).tolist())
        # Drop from the middle: the oldest curve is the baseline and the newest are the ones
        # being read. Counted from the front rather than sliced from the back, so max_curves=1
        # (baseline only) does not turn into a no-op negative index.
        for stale in sorted(curves)[1 : len(curves) - (self.max_curves - 1)]:
            del curves[stale]

    def charts(self) -> dict[str, CustomChart]:
        """One chart per stream, keyed as it will be logged."""
        charts = {}
        for stream, curves in self.curves.items():
            steps = sorted(curves)
            charts[f"test/tau_curve_{stream}"] = wandb.plot.line_series(
                xs=[curves[s][0] for s in steps],
                ys=[curves[s][1] for s in steps],
                keys=[f"step {s}" for s in steps],
                title=f"{stream} error vs tau",
                xname="tau",
            )
        return charts


def state_family_bars(metrics: dict[str, float]) -> dict[str, CustomChart]:
    """One bar per state family, from the per-family flow-matching losses.

    These are the only per-quantity errors that are comparable to each other: they live in the
    whitened flow space and are meaned per column, so `location` and `boost` are on one scale
    even though their raw units are unrelated. The scale is whatever `normalization` the run
    picked, which makes the bars readable within a run but not across runs.
    """
    prefix = "loss_state_"
    rows = sorted((k.removeprefix(prefix), v) for k, v in metrics.items() if k.startswith(prefix))
    if not rows:
        return {}
    table = wandb.Table(data=[[name, value] for name, value in rows], columns=["family", "loss"])
    return {
        "test/loss_state_by_family": wandb.plot.bar(
            table, "family", "loss", title="state loss by family"
        )
    }


def run_validation(
    cfg: DictConfig,
    device: torch.device | int | str,
    model: DualStreamModel,
    iter_dataloader: Iterator[Batch],
    iter_num: int,
    tau_curves: TauCurves,
):
    t1 = time.time()
    distributed_settings = get_distributed_settings()
    model.eval()

    metric_trackers = defaultdict(lambda: DistributedMetric(device=device))
    per_frame_points: dict[str, list[torch.Tensor]] = defaultdict(list)
    for _ in tqdm.trange(
        int(cfg.validation.val_n_batches),
        disable=not distributed_settings.is_main_process,
        desc="Running validation",
    ):
        batch = model.preprocess_batch(next(iter_dataloader).to(device))

        with torch.no_grad(), amp_context(cfg):
            val_losses, per_frame = model.losses_with_per_frame(batch)
            for k, v in val_losses.items():
                metric_trackers[k].update(v)
            for stream, columns in per_frame.streams().items():
                # (b, t) x 3 -> (b * t, 3), kept on device until the pass is done. `scored` is
                # a bool, so every column is cast before stacking.
                stacked = torch.stack([c.float() for c in columns], dim=-1)
                per_frame_points[stream].append(stacked.flatten(0, 1))

    metrics = {k: tracker.compute_and_reset().item() for k, tracker in metric_trackers.items()}
    # Ordered iteration, because all_gather is collective: every rank must reach the same
    # streams in the same order.
    gathered = {
        stream: all_gather_flat(torch.cat(per_frame_points[stream]))
        for stream in sorted(per_frame_points)
    }

    if distributed_settings.is_main_process:
        logger.info(f"Validation took {time.time() - t1:.2f}s")
        logger.info(
            f"Validation results at step {iter_num}: "
            + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        )
        for stream, points in gathered.items():
            tau_curves.add(stream, points, iter_num)
        wandb.log(
            {f"test/{k}": v for k, v in metrics.items()}
            | tau_curves.charts()
            | state_family_bars(metrics),
            step=iter_num,
        )

    model.train()
    torch.cuda.empty_cache()
    torch.distributed.barrier()


def run_generation_metrics(
    cfg: DictConfig,
    device: torch.device | int | str,
    model: DualStreamModel,
    iter_dataloader: Iterator[Batch],
    iter_num: int,
):
    """Score `metrics.n_frames` of cfg-free streamed rollouts against ground truth:
    gFID/gFDD/gPSNR per generated frame, plus the DINO cos/L2 drifts from the same features.
    The main process also logs `metrics.viz_n_samples` of its rollouts, drawn at random
    (seeded by step, so two runs display the same clips), as `rollout_panel` grids under a
    single key whose slider steps through the samples. That is the predict_video panel
    `run_rollout_viz` would otherwise pay a second rollout pass for, which is why it lives
    here and shares that function's `videos/rollout_<mode>` key."""
    t1 = time.time()
    distributed_settings = get_distributed_settings()
    world_size = dist.get_world_size()
    model.eval()

    image_metrics = RolloutImageMetrics(device)

    n_context = int(cfg.metrics.rollout_context)
    n_generate = int(cfg.metrics.rollout_generate)
    batch_size = int(cfg.metrics.batch_size)
    n_batches = metrics_batches(cfg, world_size)

    viz_indices: set[int] = set()
    if distributed_settings.is_main_process:
        n_viz = min(int(cfg.metrics.viz_n_samples), n_batches * batch_size)
        viz_indices = set(random.Random(iter_num).sample(range(n_batches * batch_size), n_viz))
        field_indices = field_indices_for(
            model.backbone.spec.field_names, model.config.n_players, model.backbone.spec.schema
        )
    videos: list[wandb.Video] = []

    for batch_idx in tqdm.trange(
        n_batches,
        disable=not distributed_settings.is_main_process,
        desc="Generation metrics",
    ):
        batch = model.preprocess_batch(next(iter_dataloader).to(device))

        with torch.no_grad():
            with amp_context(cfg):
                # Teacher-forced states, i.e. mode="predict_video" -- the renderer's own job,
                # and the only mode whose numbers compare to the state-conditioned baseline.
                # The states
                # come back too, but under teacher forcing they are the input.
                generated, _ = model.sample_rollout_streaming(
                    batch.video[:, :n_context],
                    batch.physical_states,
                    batch.slot,
                    decoder_context=_decoder_context(cfg),
                    cfg_scale=1.0,
                    map_id=batch.map_id,
                    actions=batch.actions,
                )
            for i in range(generated.shape[0]):
                if batch_idx * batch_size + i not in viz_indices:
                    continue
                gen_clip = generated[i].float().cpu()
                real_clip = batch.video[i].float().cpu() / 255.0
                panel = rollout_panel(
                    gen_clip,
                    real_clip,
                    batch.physical_states[i].float().cpu().numpy(),
                    field_indices,
                    ego_slot=int(batch.slot[i].item()),
                    n_context=n_context,
                )
                videos.append(
                    wandb.Video(
                        (panel * 255).to(torch.uint8).numpy(),
                        fps=model.config.fps,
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

    if distributed_settings.is_main_process:
        logger.info(
            f"Generation metrics at step {iter_num}: "
            + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        )
        wandb.log(
            {f"metrics_predict_video/{k}": v for k, v in metrics.items()}
            | {"videos/rollout_predict_video": videos},
            step=iter_num,
        )

    model.train()
    torch.cuda.empty_cache()
    torch.distributed.barrier()


def draw_caption(video: torch.Tensor, text: str, color: tuple[int, int, int]) -> None:
    """In-place: `text` in the top-left of every frame of a (T, 3, H, W) [0,1] clip."""
    font = ImageFont.load_default(size=14)
    for frame in video:
        img = Image.fromarray((frame.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8))
        ImageDraw.Draw(img).text((6, 4), text, fill=color, font=font)
        frame.copy_(torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0)


def captioned_map_track(
    states: np.ndarray,
    field_indices: FieldIndices,
    height: int,
    width: int,
    ego_slot: int,
    caption: str,
) -> torch.Tensor:
    """The renderer's map track with `caption` written on every frame."""
    out = render_map_track(states, field_indices, height, width, ego_slot=ego_slot)
    draw_caption(out, caption, (235, 235, 80))
    return out


def rollout_panel(
    gen_clip: torch.Tensor,
    real_clip: torch.Tensor,
    true_states: np.ndarray,
    field_indices: FieldIndices,
    ego_slot: int,
    n_context: int,
    mode: str = "predict_video",
    pred_states: np.ndarray | None = None,
) -> torch.Tensor:
    """Grid over the clip, laid out by which stream `mode` teacher-forces.

    A teacher-forced stream is the input, so its two read-outs are the same picture and one of
    them is dropped:

        predict_video: [prediction | ground truth / anaglyph diff | map]
        predict_joint: [prediction | ground truth / map(predicted) | map(ground truth)]
        predict_state: the video spans one row over [map(predicted) | map(ground truth)]
    """
    height, width = gen_clip.shape[-2:]

    def maps(h: int, w: int) -> list[torch.Tensor]:
        return [
            captioned_map_track(states, field_indices, h, w, ego_slot, caption)
            for states, caption in ((pred_states, "predicted"), (true_states, "ground truth"))
        ]

    if mode == "predict_state":
        # The video is the input, so gen_clip is real_clip. Show it once and give the row below
        # to the state read-outs, sized so the two maps span the video's width without padding.
        map_height = round(width / 2 * FIELD_X / FIELD_Y)
        bottom = torch.cat(maps(map_height, width // 2), dim=-1)
        return torch.cat([real_clip, bottom], dim=-2).clamp(0, 1)

    diff_clip = anaglyph(gen_clip, real_clip)
    draw_anaglyph_legend(diff_clip[0])
    gen_clip = gen_clip.clone()
    draw_generated_rectangle(gen_clip, n_context)
    top = torch.cat([gen_clip, real_clip], dim=-1)
    if mode == "predict_video":
        # The states are the input, so the freed cell goes to the video diff instead.
        map_track = render_map_track(true_states, field_indices, height, width, ego_slot=ego_slot)
        bottom = torch.cat([diff_clip, map_track], dim=-1)
    else:
        bottom = torch.cat(maps(height, width), dim=-1)
    return torch.cat([top, bottom], dim=-2).clamp(0, 1)


def run_rollout_metrics(
    cfg: DictConfig,
    device: torch.device | int | str,
    model: DualStreamModel,
    iter_dataloader,
    iter_num: int,
    mode: str = "predict_joint",
):
    """`rollout_metrics`, logged to W&B under `metrics_<mode>/`."""
    model.eval()
    metrics = rollout_metrics(cfg, device, model, iter_dataloader, mode)
    if get_distributed_settings().is_main_process:
        logger.info(
            f"Rollout metrics ({mode}) at step {iter_num}: "
            + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        )
        wandb.log({f"metrics_{mode}/{k}": v for k, v in metrics.items()}, step=iter_num)
    model.train()
    torch.distributed.barrier()


def rollout_metrics(
    cfg: DictConfig,
    device: torch.device | int | str,
    model: DualStreamModel,
    iter_dataloader,
    mode: str,
) -> dict[str, float]:
    """Image and state metrics of streamed rollouts vs ground truth, for a mode
    `run_generation_metrics` does not cover.

    Unrolls with `sample_rollout_streaming` (sliding kv-cache + windowed per-frame decode, the
    serving path) and reports the same image set `run_generation_metrics` does, by the same
    definitions and over the same `metrics.n_frames` -- so running this on `predict_video`
    would only re-measure that pass -- plus the raw-unit state errors of `run_state_metrics`,
    in the modes where the states are predicted rather than given.

    `mode="predict_joint"` scores an unconditional rollout, where the states are invented too:
    it is expected to leave the ground truth quickly, so gfid/gfdd (which do not pair a
    generated frame with its ground truth) say whether the video stays plausible, while the
    drifts and the state errors say how fast it walks away.
    """
    t1 = time.time()
    distributed_settings = get_distributed_settings()
    world_size = distributed_settings.world_size
    image_metrics = RolloutImageMetrics(device)
    state_errors = StateErrorMetrics(device, model.backbone.state_flow, model.config.n_players)

    n_context = int(cfg.metrics.rollout_context)
    n_generate = int(cfg.metrics.rollout_generate)
    batch_size = int(cfg.metrics.batch_size)
    n_batches = metrics_batches(cfg, world_size)

    for _ in tqdm.trange(
        n_batches,
        disable=not distributed_settings.is_main_process,
        desc=f"{mode} noise={model.config.noise_level} state={model.config.state_noise_level}",
    ):
        batch = model.preprocess_batch(next(iter_dataloader).to(device))
        with torch.no_grad(), amp_context(cfg):
            generated, states = model.sample_rollout_streaming(
                batch.video[:, :n_context],
                batch.physical_states,
                batch.slot,
                mode=mode,
                decoder_context=_decoder_context(cfg),
                map_id=batch.map_id,
                actions=batch.actions,
            )
        image_metrics.update(
            generated[:, n_context:].float(),
            (batch.video[:, n_context:].float() / 255.0).to(device),
        )
        update_state_errors(state_errors, model, states, batch, n_context)

    metrics = (
        image_metrics.compute()
        | state_errors.compute()
        | {
            "n_frames": n_batches * batch_size * n_generate * world_size,
            "time_min": (time.time() - t1) / 60,
        }
    )
    torch.cuda.empty_cache()
    return metrics


def update_state_errors(
    state_errors: StateErrorMetrics,
    model: DualStreamModel,
    states: torch.Tensor,
    batch: Batch,
    n_context: int,
) -> None:
    """Score the generated states against the ground truth at the model's own rate.

    A rollout returns one state per latent frame, so the truth is subsampled the same way and
    `n_context`, given in video frames, is converted. Only the generated frames are scored: the
    prompt's states are the ground truth that primed the cache.
    """
    n_context = n_context // model.temporal_downsampling
    truth = model.latent_rate(batch.physical_states)
    state_errors.update(states[:, n_context:], truth[:, n_context:], batch.slot)


def video_rate(model: DualStreamModel, states: torch.Tensor) -> torch.Tensor:
    """Latent-rate states held for the video frames each latent covers, for drawing next to
    the video."""
    return states.repeat_interleave(model.temporal_downsampling, dim=1)


def run_state_metrics(
    cfg: DictConfig,
    device: torch.device | int | str,
    model: DualStreamModel,
    iter_dataloader,
    iter_num: int,
):
    """Inverse graphics: teacher-force the video and score the state the model reads off it.

    This is the mode the dual-stream model adds over a renderer, and the cheapest honest check
    that the two streams are genuinely coupled -- a state stream that ignored the latents could
    not beat its own prior here.
    """
    t1 = time.time()
    distributed_settings = get_distributed_settings()
    world_size = distributed_settings.world_size
    model.eval()

    n_context = int(cfg.metrics.rollout_context)
    n_generate = int(cfg.metrics.rollout_generate)
    batch_size = int(cfg.metrics.batch_size)
    n_batches = metrics_batches(cfg, world_size)
    state_errors = StateErrorMetrics(device, model.backbone.state_flow, model.config.n_players)

    for _ in tqdm.trange(
        n_batches, disable=not distributed_settings.is_main_process, desc="State metrics"
    ):
        batch = model.preprocess_batch(next(iter_dataloader).to(device))
        with torch.no_grad(), amp_context(cfg):
            _, states = model.sample_rollout_streaming(
                batch.video[:, :n_context],
                batch.physical_states,
                batch.slot,
                mode="predict_state",
                video=batch.video,
                decoder_context=_decoder_context(cfg),
                map_id=batch.map_id,
                actions=batch.actions,
                decode_video=False,
            )
        # Only the generated frames: the prompt's states are the ground truth that primed it.
        update_state_errors(state_errors, model, states, batch, n_context)

    metrics = state_errors.compute()
    metrics["n_frames"] = n_batches * batch_size * n_generate * world_size
    metrics["time_min"] = (time.time() - t1) / 60
    if distributed_settings.is_main_process:
        logger.info(
            f"State metrics at step {iter_num}: "
            + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        )
        wandb.log({f"metrics_predict_state/{k}": v for k, v in metrics.items()}, step=iter_num)

    model.train()
    torch.cuda.empty_cache()
    torch.distributed.barrier()


def run_rollout_viz(
    cfg: DictConfig,
    device: torch.device | int | str,
    model: DualStreamModel,
    dataloader,
    iter_num: int,
):
    """Prompt-conditioned rollouts for the modes `run_generation_metrics` cannot show.

    Encodes the context clip, unrolls the rest with the kv-caches, and logs one `rollout_panel`
    per mode. The two maps are the state stream's read-out, and the gap between them *is* the
    state error, visible frame by frame in a way an RMSE is not. Under `predict_video` they would be
    identical by construction, which is why that mode's panel comes free out of the metrics
    pass instead of costing a rollout here. Runs on the main process only.
    """
    t1 = time.time()
    distributed_settings = get_distributed_settings()
    model.eval()

    if distributed_settings.is_main_process:
        n_context = int(cfg.metrics.rollout_context)
        n_samples = int(cfg.metrics.viz_n_samples)
        field_indices = field_indices_for(
            model.backbone.spec.field_names, model.config.n_players, model.backbone.spec.schema
        )
        panels: dict[str, list[wandb.Video]] = defaultdict(list)
        for mode in trained_modes(cfg, cfg.metrics.viz_modes):
            iter_dataloader = iter(dataloader)
            while len(panels[mode]) < n_samples:
                batch = model.preprocess_batch(next(iter_dataloader).to(device))
                with torch.no_grad(), amp_context(cfg):
                    generated, states = model.sample_rollout_streaming(
                        batch.video[:, :n_context],
                        batch.physical_states,
                        batch.slot,
                        mode=mode,
                        video=batch.video if mode == "predict_state" else None,
                        decoder_context=_decoder_context(cfg),
                        map_id=batch.map_id,
                        actions=batch.actions,
                    )
                generated = generated.float().cpu()
                real = (batch.video.float() / 255.0).cpu()
                predicted = video_rate(model, states).float().cpu().numpy()
                truth = batch.physical_states.float().cpu().numpy()
                slots = batch.slot.cpu().tolist()
                for i in range(min(generated.shape[0], n_samples - len(panels[mode]))):
                    panel = rollout_panel(
                        generated[i],
                        real[i],
                        truth[i],
                        field_indices,
                        ego_slot=slots[i],
                        n_context=n_context,
                        mode=mode,
                        pred_states=predicted[i],
                    )
                    panels[mode].append(
                        wandb.Video(
                            (panel * 255).to(torch.uint8).numpy(),
                            fps=model.config.fps,
                            format="mp4",
                            caption=f"{mode} slot={slots[i]}",
                        )
                    )
        # One key per mode, each holding all its samples: W&B shows them under a single panel
        # with a slider.
        wandb.log({f"videos/rollout_{mode}": v for mode, v in panels.items()}, step=iter_num)
        logger.info(f"Rollout viz took {(time.time() - t1) / 60:.2f} min")

    model.train()
    torch.cuda.empty_cache()
    torch.distributed.barrier()


if __name__ == "__main__":
    train()
