"""Train the SCWM's neural renderer (Table 1, Table 2 left): states to frames, on the frozen
codec's latents."""

import _train
import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.nn.parallel import DistributedDataParallel

from neural_renderer.metrics import (
    amp_context,
    compile_rollout,
    create_dataloaders,
    renderer_rollout,
    run_generation_metrics,
)
from neural_renderer.video_model import VideoNeuralRenderer
from training.lr_schedule import WarmupConstantCosineDecayLR
from training.timing import display_execution_time
from training.training_tracker import periodic_event


@hydra.main(
    version_base=None,
    config_path="../packages/training/config",
    config_name="train_video_neural_renderer",
)
def train(cfg: DictConfig):
    settings = _train.start(cfg)
    is_main_process, device = settings.is_main_process, settings.device
    output_dir = _train.init_run(
        cfg, _train.default_root("video_neural_renderer"), VideoNeuralRenderer.CONFIG_FILENAME
    )

    raw_model: VideoNeuralRenderer = instantiate(cfg.model.architecture)
    raw_model.train()
    raw_model.to(device)

    if cfg.run.get("compile"):
        raw_model.backbone.forward = torch.compile(raw_model.backbone.forward)
        raw_model.codec.encode = torch.compile(raw_model.codec.encode)
        compile_rollout(raw_model)

    ddp_model = DistributedDataParallel(raw_model, device_ids=[device])

    if is_main_process:
        _train.log_param_count(raw_model, "video neural renderer")

    train_dataloader, val_dataloader, metrics_dataloader = create_dataloaders(cfg)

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

    training_tracker, checkpoint_manager = _train.tracker_and_checkpoints(
        cfg, raw_model, output_dir, device, optimizer=optimizer, lr_scheduler=lr_scheduler
    )
    start_step = _train.resume(checkpoint_manager, cfg, output_dir) or 0

    for iter_num in range(start_step, int(cfg.run.steps)):
        batch = _train.next_batch(iter_train_dataloader, device, training_tracker)
        optimizer.zero_grad(set_to_none=True)
        with amp_context(), _train.first_step_timer(cfg, iter_num):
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
                _train.validation_losses(
                    raw_model,
                    iter(val_dataloader),
                    int(cfg.validation.val_n_batches),
                    device,
                    iter_num,
                )

        if periodic_event(
            iter_num, cfg.metrics.metrics_every, cfg.run.steps, include_0=cfg.metrics.metrics_first
        ):
            raw_model.eval()
            with checkpoint_manager.model_ema.average_parameters():
                run_generation_metrics(
                    cfg=cfg,
                    device=device,
                    scored=renderer_rollout(raw_model, cfg),
                    iter_dataloader=iter(metrics_dataloader),
                    iter_num=iter_num,
                )
            raw_model.train()

        _train.save_checkpoint(checkpoint_manager, iter_num, losses)

    _train.save_checkpoint(checkpoint_manager, iter_num, losses, final=True)
    _train.logger.info("Done training")
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    train()
