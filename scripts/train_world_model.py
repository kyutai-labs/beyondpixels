"""Train the video world model (Table 1's VWM, the Figure 3 ladder) on the frozen codec's
latents."""

import os
from pathlib import Path

# Read at the first CUDA allocation: lets the allocator grow segments instead of fragmenting,
# which is what the rollout metrics do to the pool a little more on every pass.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import _train
import hydra
import torch
import torch.distributed as dist
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.nn.parallel import DistributedDataParallel

from data.unified_dataset import create_unified_dataloader, dataset_kwargs
from neural_renderer.metrics import (
    RecordedClips,
    create_metrics_dataloader,
    run_generation_metrics,
)
from training.lr_schedule import WarmupConstantCosineDecayLR
from training.timing import display_execution_time
from training.training_tracker import periodic_event
from world_model.latent_world_model import WorldModelInferenceConfig
from world_model.renderer_metrics import world_model_rollout


@hydra.main(
    version_base=None, config_path="../packages/training/config", config_name="train_world_model"
)
def train(cfg: DictConfig):
    settings = _train.start(cfg)
    is_main_process, device = settings.is_main_process, settings.device
    output_dir = _train.init_run(
        cfg,
        f"{os.environ.get('LOG_ROOT', 'runs')}/world_models",
        "world_model_config.yaml",
        eval_pipeline=True,
    )

    raw_model = instantiate(cfg.model.architecture)
    raw_model.train()
    raw_model.to(device)
    _train.finetune(cfg, raw_model)
    inference = cfg.eval.world_model_metrics.inference
    _train.self_forcing(
        cfg,
        raw_model,
        noise_level=inference.get("noise_level"),
        sampler_steps=inference.get("n_diffusion_steps", 10),
        schedule_type=inference.get("schedule_type"),
    )
    ddp_model = DistributedDataParallel(raw_model, device_ids=[device])

    if cfg.run.get("compile"):
        # Compile the codec encoder and the inner diffusion transformer separately:
        # model.forward now contains data-dependent control flow (the PSD branch), so
        # compiling the full model would graph-break every step.
        raw_model.codec.encode = torch.compile(raw_model.codec.encode)
        # Compile the inner diffusion transformer, for inference during validation
        raw_model.world_model.compile()
        # Compile codec decoding, for inference during validation
        raw_model.decode_to_video = torch.compile(raw_model.decode_to_video)

    if is_main_process:
        _train.log_param_count(raw_model, "latent world model")

    train_dataloader, val_dataloader, metrics_dataloader = create_all_dataloaders(
        cfg, model=raw_model
    )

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
    with display_execution_time("Warming up dataloader", print_output=is_main_process):
        # Get one batch to warm up dataloader - first batch takes longer
        next(iter_train_dataloader)

    training_tracker, checkpoint_manager = _train.tracker_and_checkpoints(
        cfg, raw_model, output_dir, device, optimizer=optimizer, lr_scheduler=lr_scheduler
    )
    # A requeued fine-tune resumes from its own checkpoints: the warm start (_train.finetune,
    # above, before the EMA existed) only matters at step 0.
    start_step = _train.resume(checkpoint_manager, cfg, output_dir)

    for iter_num in range(start_step or 0, int(cfg.run.steps)):
        batch = _train.next_batch(iter_train_dataloader, device, training_tracker)
        optimizer.zero_grad(set_to_none=True)
        with _train.amp_context(), _train.first_step_timer(cfg, iter_num):
            losses = ddp_model(batch)

        losses["loss_total"].backward()
        optimizer_step()
        checkpoint_manager.model_ema.step()

        training_tracker.on_batch_processed(batch, losses)

        _train.log_step(cfg, iter_num, training_tracker, optimizer, losses)

        if periodic_event(
            iter_num, cfg.validation.val_every, cfg.run.steps, include_0=cfg.validation.val_first
        ):
            # A fresh iterator each time, so the same fixed subsample is scored every time
            n_batches = cfg.validation.val_n_samples // (
                (cfg.validation.batch_size or cfg.run.batch_size) * dist.get_world_size()
            )
            with checkpoint_manager.model_ema.average_parameters():
                _train.validation_losses(
                    raw_model, iter(val_dataloader), max(1, n_batches), device, iter_num
                )

        _train.save_checkpoint(checkpoint_manager, iter_num, losses)

        if periodic_event(
            iter_num,
            cfg.validation.downstream_val_every,
            cfg.run.steps,
            include_0=cfg.metrics.metrics_first,
        ):
            raw_model.eval()
            with checkpoint_manager.model_ema.average_parameters():
                run_generation_metrics(
                    cfg=cfg,
                    device=device,
                    scored=world_model_rollout(
                        raw_model,
                        cfg.metrics,
                        WorldModelInferenceConfig(**cfg.eval.world_model_metrics.inference),
                        cfg.metrics.exclude_physical_states,
                        state_schema=dataset_kwargs(cfg.dataset).get("state_schema"),
                    ),
                    # Under a clip list (metrics.clips=test), seed each batch like the
                    # standalone eval (eval_physical_wm_renderer.py), so the in-training
                    # number is the Table 1 number at sampling seed metrics.seed.
                    iter_dataloader=(
                        RecordedClips(metrics_dataloader, cfg.metrics.get("seed", 0))
                        if cfg.metrics.get("clips")
                        else iter(metrics_dataloader)
                    ),
                    iter_num=iter_num,
                )
            raw_model.train()

    _train.save_checkpoint(checkpoint_manager, iter_num, losses, final=True)
    _train.logger.info("Done training")
    torch.distributed.destroy_process_group()


def create_all_dataloaders(cfg: DictConfig, model):
    n_players = getattr(model, "n_players", 1)

    dataset_n_players = cfg.dataset.get("n_players", 1)
    if n_players > 1 and dataset_n_players != n_players:
        raise ValueError(
            f"dataset n_players ({dataset_n_players}) != model n_players ({n_players}); the "
            "match-grouped dataset must provide exactly as many perspectives as the model expects."
        )

    omit_replays = bool(cfg.dataset.get("omit_replays", False))
    # The states are read for cutting goal replays out of the data: the loader finds the
    # replays in the states.
    states = ["states"] if omit_replays else []
    common_dataloader_kwargs = {
        "omit_replays": omit_replays,
        "target_fps": model.config.video.fps,
        "action_target_fps": model.config.actions.target_fps,
        "valid_keys": list(model.config.actions.valid_keys),
        "infinite": True,
        "n_players": n_players,
        **cfg.dataloader,
        **dataset_kwargs(cfg.dataset),
    }

    if omit_replays:
        common_dataloader_kwargs.update(maps=list(cfg.dataset.get("maps", [])))

    def latents_or_video(latents_dir: str | None) -> dict:
        """Read the codec's precomputed latents instead of encoding video, when a store is
        configured for the split; the store must be the model's own codec at its resolution."""
        if latents_dir is None:
            return {"modalities": ["video", "actions", *states]}
        video = model.config.video
        _train.check_latents(latents_dir, model.config.codec_checkpoint, video.height, video.width)
        return {"modalities": ["latents", "actions", *states], "latents_dir": latents_dir}

    train_dataloader = create_unified_dataloader(
        index_path=Path(cfg.dataset.train_webdataset_index),
        num_frames=model.config.video.timesteps,
        batch_size=cfg.run.batch_size,
        seed=cfg.run.seed,
        **common_dataloader_kwargs,
        **latents_or_video(cfg.dataset.get("train_latents_dir")),
    )
    # Note that we have 2x as many frames to test inference (half input, half predicted)
    val_dataloader = create_unified_dataloader(
        index_path=Path(cfg.dataset.test_webdataset_index),
        num_frames=model.config.video.timesteps * 2,
        batch_size=cfg.validation.batch_size or cfg.run.batch_size,
        seed=37,
        **{**common_dataloader_kwargs, "prefetch_factor": 1},
        **latents_or_video(cfg.dataset.get("test_latents_dir")),
    )
    # The rollout metrics are the renderer's, on its loader: the same clips for both models.
    metrics_dataloader = create_metrics_dataloader(
        cfg,
        model.config.video.fps,
        cfg.metrics.exclude_physical_states,
        model.config.actions.valid_keys,
    )
    return train_dataloader, val_dataloader, metrics_dataloader


if __name__ == "__main__":
    train()
