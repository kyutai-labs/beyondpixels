"""Train a neural video codec."""

import json
import os
import signal
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

# Read at the first CUDA allocation: lets the allocator grow segments instead of fragmenting,
# which is what pushed a 77 GiB peak over the edge on an 80 GiB card.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import _train
import hydra
import torch
import torch.distributed as dist
import tqdm
import wandb
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel

from codec.video_codec import CodecLoss, VideoCodec, VideoCodecOutputs, visualize_side_by_side
from data.batch import Batch
from data.unified_dataset import MedalClipMetadata, create_unified_dataloader, dataset_kwargs
from data.visualization import (
    VideoForWandb,
    draw_text_on_first_frame,
    embeddings_pca_to_rgb,
    videos_for_wandb,
)
from training.checkpoints import resolve_checkpoint
from training.distributed_utils import get_distributed_settings
from training.lr_schedule import WarmupConstantCosineDecayLR
from training.timing import display_execution_time
from training.training_tracker import periodic_event
from training.validation.distributed_metric import DistributedEMA, DistributedMetric
from training.validation.eval_pipeline import EvalCodecPipeline

logger = _train.logger


@hydra.main(version_base=None, config_path="../packages/training/config", config_name="train_codec")
def train(cfg: DictConfig):
    settings = _train.start(cfg)
    is_main_process, device = settings.is_main_process, settings.device

    if is_main_process:
        # Runs of the same name are told apart by a timestamp
        timestamp = datetime.now().strftime("%y%m%d-%H%M")  # noqa: DTZ005
        cfg.wandb.name = f"{cfg.wandb.name}-{timestamp}"
        if cfg.wandb.group is not None:
            cfg.wandb.group = f"{cfg.wandb.group}-{timestamp}"
        train_run = wandb.init(
            entity=cfg.wandb.entity,
            project=cfg.wandb.project,
            name=f"{cfg.wandb.name}",
            group=f"{cfg.wandb.group}" if cfg.wandb.group is not None else None,
            config=OmegaConf.to_container(cfg, resolve=True),
            dir=cfg.run.output_dir,  # Creates a wandb/ subdir in the output dir
            mode=cfg.wandb.mode,
        )
        # The downstream eval jobs are built from the saved config and log into this run
        cfg.eval.eval_pipeline.wandb_train_entity = cfg.wandb.entity
        cfg.eval.eval_pipeline.wandb_train_project = cfg.wandb.project
        cfg.eval.eval_pipeline.wandb_train_group = cfg.wandb.group
        cfg.eval.eval_pipeline.wandb_train_id = train_run.id
        Path(cfg.run.output_dir).mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, Path(cfg.run.output_dir) / "codec_config.yaml", resolve=True)
        # A resumed W&B run cannot create new metric keys, so the eval jobs' are created here.
        wandb.log(
            {"metrics/step": 0}
            | {k: 0.0 for k in EvalCodecPipeline(instantiate(cfg.eval.eval_pipeline)).metric_names},
            step=0,
        )

    raw_model = instantiate(cfg.model.architecture)
    raw_model.train().to(device)
    if cfg.run.frozen_encoder_from:
        raw_model.load_frozen_encoder(resolve_checkpoint(cfg.run.frozen_encoder_from))
        if is_main_process:
            logger.info(f"Frozen encoder restored from {cfg.run.frozen_encoder_from}")

    ddp_model = DistributedDataParallel(raw_model, device_ids=[device])
    if cfg.run.get("compile"):
        ddp_model.compile(mode=cfg.run.compile_mode)

    if is_main_process:
        logger.info(
            "Initialized codec model with "
            f"{sum(p.numel() for p in raw_model.parameters()) / 1e6:.2f}M parameters"
        )

    loss = CodecLoss(instantiate(cfg.model.loss.weights))
    loss.to(device)
    loss.bind_decoder(raw_model.decoder)
    if loss.weights.loss_dino_latent_consistency > 0:
        loss.bind_encoder_dino(raw_model.encoder.rae_dino)

    train_dataloader, val_dataloader, viz_dataloader = create_all_dataloaders(cfg, model=raw_model)

    optimizer = torch.optim.AdamW(
        ddp_model.parameters(),
        # `lr` needs to be a tensor to compile backward pass
        **{**cfg.optim.optimizer, "lr": torch.tensor(cfg.optim.optimizer.lr)},
    )
    lr_scheduler = WarmupConstantCosineDecayLR(optimizer, **cfg.optim.scheduler)

    @torch.compile(disable=not cfg.run.get("compile"))
    def optimizer_step():
        optimizer.step()
        lr_scheduler.step()

    iter_train_dataloader = iter(train_dataloader)
    iter_val_dataloader = iter(val_dataloader)
    iter_viz_dataloader = iter(viz_dataloader)
    with display_execution_time("Warming up dataloader", print_output=is_main_process):
        # Get one batch to warm up dataloader - first batch takes longer
        next(iter_train_dataloader)

    ema_latent_mean = DistributedEMA(decay=cfg.run.latents_ema_decay, device=device)
    ema_latent_std = DistributedEMA(
        decay=cfg.run.latents_ema_decay, initial_value=1.0, device=device
    )
    training_tracker, checkpoint_manager = _train.tracker_and_checkpoints(
        cfg,
        raw_model,
        cfg.run.output_dir,
        device,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        ema_latent_mean=ema_latent_mean,
        ema_latent_std=ema_latent_std,
    )
    # A requeued fine-tune resumes from its own checkpoints: the warm start happened at step 0.
    start_step = _train.resume(checkpoint_manager, cfg, cfg.run.output_dir)
    if start_step is None and cfg.run.get("finetune_from"):
        # Model weights only; optimizer state is not re-used
        init_extra_data = checkpoint_manager.finetune_from(cfg.run.finetune_from)
        if "latent_mean_std" in init_extra_data:
            init_mean, init_std = init_extra_data["latent_mean_std"]
            ema_latent_mean._ema.fill_(float(init_mean))
            ema_latent_std._ema.fill_(float(init_std))
            logger.info(
                f"Seeded latent EMA from finetune checkpoint: mean={init_mean:.4f}, std={init_std:.4f}"
            )

    # Lossless cancellation: slurm sends SIGTERM (KillWait 30 s before SIGKILL) on scancel and at
    # the time limit; the ranks agree on the flag over a CPU group so the check never stalls the
    # GPU stream, then checkpoint and exit.
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGUSR1, request_stop)
    cpu_group = dist.new_group(backend="gloo")

    for iter_num in range(start_step or 0, int(cfg.run.steps)):
        step_start_time = time.monotonic()

        t_load_start = time.monotonic()
        batch, _ = next(iter_train_dataloader)
        batch = batch.to(device, non_blocking=True)
        t_load_ms = (time.monotonic() - t_load_start) * 1000
        training_tracker.on_data_wait(t_load_ms / 1000)

        optimizer.zero_grad(set_to_none=True)

        # The batch runs as `run.micro_batches` slices with gradients accumulated (DDP syncs on
        # the last one); the losses logged are their mean. CUDA events mark the phase boundaries
        # of each slice on the GPU stream - recording is nearly free, the one synchronize to
        # query them is paid on logging steps only.
        n_micro = cfg.run.micro_batches
        micro_size = len(batch) // n_micro
        losses: dict[str, torch.Tensor] = defaultdict(float)
        phase_events: list[list[torch.cuda.Event]] = []
        for micro in range(n_micro):
            micro_batch = batch.slice_batch(micro * micro_size, (micro + 1) * micro_size)
            events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            phase_events.append(events)
            events[0].record()
            with ExitStack() as stack:
                if micro < n_micro - 1:
                    stack.enter_context(ddp_model.no_sync())

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    model_outputs = ddp_model(micro_batch)
                    events[1].record()

                    # Losses compute Dino embeddings so we want autocast here too
                    micro_losses = loss(model_outputs)
                    events[2].record()

                with torch.no_grad():
                    z = model_outputs.z.float()  # from bfloat16 to float32
                    ema_latent_mean.update(z)
                    ema_latent_std.update(z.std(keepdim=True))

                loss.backward_total(micro_losses, model_outputs, scale=1 / n_micro)
                events[3].record()
            for k, v in micro_losses.items():
                losses[k] += v.detach() / n_micro

        ev_after_opt = torch.cuda.Event(enable_timing=True)
        optimizer_step()
        ev_after_opt.record()
        checkpoint_manager.model_ema.step()

        if iter_num == 0 and is_main_process and cfg.run.get("compile"):
            step_time = time.monotonic() - step_start_time
            logger.info(
                f"First training step (with compilation) took {step_time:.2f}s. "
                "Subsequent steps should be significantly faster. "
                "You can use compile=false to skip compilation but make training a lot slower."
            )

        training_tracker.on_batch_processed(batch, losses)

        should_log = iter_num < _train.EARLY_LOGGING_STEPS or periodic_event(
            iter_num, cfg.run.log_every, cfg.run.steps
        )
        if should_log:
            # All ranks must call get_stats() so the all_reduce inside completes
            stats = training_tracker.get_stats(step=iter_num) | {
                "train/learning_rate": optimizer.param_groups[0]["lr"]
            }
            # All ranks must call compute() so the all_reduce inside completes
            stats |= {
                "train/latent_mean": ema_latent_mean.compute(),
                "train/latent_std": ema_latent_std.compute(),
            }
            if is_main_process:
                # Single synchronize to query all CUDA events at once
                torch.cuda.synchronize()
                phase_ms = [
                    sum(events[i].elapsed_time(events[i + 1]) for events in phase_events)
                    for i in range(3)
                ]
                stats |= {
                    "System/data_load_ms": t_load_ms,
                    "System/codec_fwd_ms": phase_ms[0],
                    "System/loss_ms": phase_ms[1],
                    "System/backward_ms": phase_ms[2],
                    "System/optimizer_ms": phase_events[-1][3].elapsed_time(ev_after_opt),
                    "System/step_ms": (time.monotonic() - step_start_time) * 1000,
                }
                stats |= {f"grad_norm/{k}": v.item() for k, v in loss.backward_metrics.items()}
                logger.info(
                    f"Logging step {iter_num} to wandb, total loss {stats['train/loss_total']:.4f}"
                )
                wandb.log(stats, step=iter_num)

        if periodic_event(
            iter_num, cfg.validation.val_every, cfg.run.steps, include_0=cfg.validation.val_first
        ):
            with checkpoint_manager.model_ema.average_parameters():
                run_validation(
                    cfg=cfg,
                    device=device,
                    model=raw_model,
                    iter_dataloader=iter_val_dataloader,
                    iter_viz_dataloader=iter_viz_dataloader,
                    loss=loss,
                    iter_num=iter_num,
                )

        latent_mean_std = [ema_latent_mean.value, ema_latent_std.value]
        stop = torch.tensor(int(stop_requested))
        dist.all_reduce(stop, op=dist.ReduceOp.MAX, group=cpu_group)
        if stop.item():
            logger.warning(
                f"Termination signal received: checkpointing step {iter_num} and exiting"
            )
            _train.save_checkpoint(
                checkpoint_manager, iter_num, losses, final=True, latent_mean_std=latent_mean_std
            )
            return
        _train.save_checkpoint(
            checkpoint_manager, iter_num, losses, latent_mean_std=latent_mean_std
        )

        if (
            periodic_event(
                iter_num, cfg.validation.downstream_val_every, cfg.run.steps, include_0=False
            )
            and is_main_process
            and checkpoint_manager.latest_checkpoint is not None
        ):
            _train.submit_downstream_eval(checkpoint_manager)

    latent_mean_std = [ema_latent_mean.value, ema_latent_std.value]
    _train.save_checkpoint(
        checkpoint_manager, iter_num, losses, final=True, latent_mean_std=latent_mean_std
    )
    logger.info("Done training")

    if is_main_process:
        final_ckpt_dir = (
            checkpoint_manager.latest_checkpoint.parent
            if checkpoint_manager.latest_checkpoint is not None
            else None
        )
        leftover_dirs = [
            str(ckpt_dir)
            for _, ckpt_dir in checkpoint_manager.recent_checkpoints
            if ckpt_dir != final_ckpt_dir
        ]
        if leftover_dirs:
            logger.warning(
                "The following checkpoints were not deleted (eval jobs still pending). "
                "Please delete them manually once the jobs finish:\n"
                + "\n".join(f"  {d}" for d in leftover_dirs)
            )

    if is_main_process:
        logger.info("Launching eval of final model")
        _train.submit_downstream_eval(checkpoint_manager)
    torch.distributed.destroy_process_group()


def check_latents_encoder(cfg: DictConfig, latents_dir: str) -> None:
    """A latent store is only usable by the codec whose encoder wrote it."""
    manifest = json.loads((Path(latents_dir) / "manifest.json").read_text())
    if not cfg.run.frozen_encoder_from:
        raise ValueError(
            f"{latents_dir} needs run.frozen_encoder_from={manifest['codec_checkpoint']}"
        )
    encoder = resolve_checkpoint(cfg.run.frozen_encoder_from)
    if resolve_checkpoint(manifest["codec_checkpoint"]) != encoder:
        raise ValueError(
            f"{latents_dir} holds latents of {manifest['codec_checkpoint']}, "
            f"this run freezes the encoder of {encoder}"
        )


def create_all_dataloaders(cfg: DictConfig, model: VideoCodec):
    common_dataloader_kwargs = {
        "num_frames": model.config.encoder.video.timesteps,
        "target_fps": model.config.encoder.video.fps,
        "infinite": True,
        **cfg.dataloader,
        # empty for the RL datasets; the ViZDoom data adds its frame clock (nominal_fps)
        **dataset_kwargs(cfg.dataset),
    }
    # Where a split has a store of the frozen encoder's latents, the batch carries them beside
    # the video they were encoded from and the step skips the encoder; a split without one
    # encodes as before.
    train_latents = cfg.dataset.get("train_latents_dir")
    test_latents = cfg.dataset.get("test_latents_dir")
    for latents_dir in (train_latents, test_latents):
        if latents_dir:
            check_latents_encoder(cfg, latents_dir)
    # Goal replays freeze the physical state while replay footage plays; cutting them reads the
    # replay markers off the states, so the batch carries states the codec itself ignores.
    omit_replays = bool(cfg.dataset.get("omit_replays", False))
    common_dataloader_kwargs["omit_replays"] = omit_replays
    modalities = lambda latents_dir: (
        ["video"] + (["latents"] if latents_dir else []) + (["states"] if omit_replays else [])
    )
    train_dataloader = create_unified_dataloader(
        index_path=Path(cfg.dataset.train_webdataset_index),
        batch_size=cfg.run.batch_size,
        seed=cfg.run.seed,
        modalities=modalities(train_latents),
        latents_dir=train_latents,
        **common_dataloader_kwargs,
    )
    val_dataloader = create_unified_dataloader(
        index_path=Path(cfg.dataset.test_webdataset_index),
        batch_size=cfg.validation.batch_size or cfg.run.batch_size,
        seed=37,
        prefetch_factor=1,
        modalities=modalities(test_latents),
        latents_dir=test_latents,
        **common_dataloader_kwargs,
    )
    # Visualization uses a separate persistent iterator so the logged videos vary
    # over training while eval keeps scoring the same fixed subsample.
    viz_dataloader = create_unified_dataloader(
        index_path=Path(cfg.dataset.test_webdataset_index),
        batch_size=cfg.validation.batch_size or cfg.run.batch_size,
        seed=39,
        prefetch_factor=1,
        modalities=modalities(test_latents),
        latents_dir=test_latents,
        **common_dataloader_kwargs,
    )
    return train_dataloader, val_dataloader, viz_dataloader


def run_validation(
    cfg: DictConfig,
    device: torch.device | int | str,
    model: VideoCodec,
    iter_dataloader: Iterator[tuple[Batch, list[MedalClipMetadata]]],
    iter_viz_dataloader: Iterator[tuple[Batch, list[MedalClipMetadata]]],
    loss: CodecLoss,
    iter_num: int,
):
    t1 = time.time()
    distributed_settings = get_distributed_settings()
    model.eval()
    n_batches = cfg.validation.val_n_samples // (
        (cfg.validation.batch_size or cfg.run.batch_size) * dist.get_world_size()
    )
    fps = model.config.encoder.video.fps

    # Visualization uses a separate persistent iterator so the logged videos vary
    # over training while eval keeps scoring the same fixed subsample.
    if distributed_settings.is_main_process:
        visualize_inference(model, iter_viz_dataloader, device, iter_num, fps)
        torch.cuda.empty_cache()
    torch.distributed.barrier()  # Synchronize since visualization is only done by rank 0

    metric_trackers = defaultdict(lambda: DistributedMetric(device=device))
    for _ in tqdm.trange(
        max(1, n_batches),
        disable=not distributed_settings.is_main_process,
        desc="Running validation",
    ):
        batch, _ = next(iter_dataloader)
        batch = batch.to(device)

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            model_outputs: VideoCodecOutputs = model(batch)

            # Losses compute Dino embeddings so we want autocast here too
            val_losses = loss(model_outputs)
            for k, v in val_losses.items():
                metric_trackers[k].update(v)

    # Log final averaged metrics
    metrics = {k: tracker.compute_and_reset().item() for k, tracker in metric_trackers.items()}

    if distributed_settings.is_main_process:
        logger.info(f"Validation took {time.time() - t1:.2f}s")
        logger.info(
            f"Validation results at step {iter_num}: "
            + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        )
        wandb.log({f"test/{k}": v for k, v in metrics.items()}, step=iter_num)

    model.train()
    torch.distributed.barrier()


def visualize_inference(
    model: VideoCodec,
    iter_viz_dataloader: Iterator[tuple[Batch, list[MedalClipMetadata]]],
    device: torch.device | int | str,
    iter_num: int,
    fps: int,
):
    """Run inference on one viz batch and log visualizations to W&B. Rank 0 only."""
    batch, metadata = next(iter_viz_dataloader)
    batch = batch.to(device)

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        model_outputs: VideoCodecOutputs = model(batch)

    clip_ids = [m.clip_id for m in metadata]
    caption = ", ".join(clip_ids)

    viz_video = visualize_side_by_side(model_outputs)["viz_video"]
    _, _, _, video_height, video_width = batch.video.shape
    viz_video = draw_text_on_first_frame(viz_video, clip_ids)

    viz_encoder_pca = embeddings_pca_to_rgb(
        model_outputs.z,
        output_height=video_height,
        output_width=video_width,
        n_fit_frames=None,  # fast to fit all frames since we have a small dimension
    )
    viz_encoder_pca = draw_text_on_first_frame(viz_encoder_pca, clip_ids)

    viz_tensors: dict[str, VideoForWandb] = {
        "videos/reconstruction": VideoForWandb(video=viz_video, caption=caption),
        "videos/viz_encoder_pca": VideoForWandb(video=viz_encoder_pca, caption=caption),
    }

    with videos_for_wandb(viz_tensors, fps=fps) as wandb_videos:
        wandb.log(wandb_videos, step=iter_num)


if __name__ == "__main__":
    train()
