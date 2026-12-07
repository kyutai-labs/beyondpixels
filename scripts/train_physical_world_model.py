"""Train the standalone physical world model (no pixels) on RoLE physical states."""

import math
from pathlib import Path

import _train
import hydra
import torch
import wandb
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel

from data.unified_dataset import create_unified_dataloader, dataset_kwargs
from physical_world_model.augment import MatchAugment
from physical_world_model.model import PhysicalWorldModel
from training.lr_schedule import WarmupConstantCosineDecayLR
from training.muon import Muon, muon_param_groups
from training.timing import display_execution_time
from training.training_tracker import periodic_event
from training.validation.eval_pipeline import EvalCodecPipeline

logger = _train.logger


@hydra.main(
    version_base=None,
    config_path="../packages/training/config",
    config_name="train_physical_world_model",
)
def train(cfg: DictConfig):
    settings = _train.start(cfg)
    is_main_process, device = settings.is_main_process, settings.device
    output_dir = _train.init_run(
        cfg,
        _train.default_root("physical_world_model"),
        PhysicalWorldModel.CONFIG_FILENAME,
        eval_pipeline=True,
    )
    if is_main_process:
        # A resumed W&B run cannot create new metric keys, so the eval jobs' are created here.
        pipeline = EvalCodecPipeline(instantiate(cfg.eval.eval_pipeline))
        wandb.log(
            {"metrics_video/step": 0, "metrics_wm/step": 0}
            | {name: 0.0 for name in pipeline.metric_names},
            step=0,
        )

    raw_model: PhysicalWorldModel = instantiate(cfg.model.architecture)
    raw_model.train()
    raw_model.to(device)

    _train.finetune(cfg, raw_model)

    if cfg.run.get("compile"):
        # Training trunk only. The rollout stays eager (its single-frame KV-cached calls
        # change shape every phase and would recompile constantly), and the heads + loss
        # math stay eager. Static shapes: with a batch ramp-up each phase compiles its own
        # graph (automatic-dynamic SymInts break the DDP graph splitter on the 2nd shape).
        torch._dynamo.config.cache_size_limit = 32
        raw_model.train_trunk = torch.compile(raw_model.train_trunk, dynamic=False)

    ddp_model = DistributedDataParallel(raw_model, device_ids=[device])

    if is_main_process:
        _train.log_param_count(raw_model, "physical world model")

    train_dataloader, val_dataloader = create_dataloaders(cfg, raw_model)
    # The eval jobs score the WM through a frozen renderer (metrics.renderer_checkpoint); a run
    # with no renderer for its data (ViZDoom before one is trained) switches them off.
    downstream_eval = bool(cfg.metrics.get("downstream_eval", True))
    augment = None
    if cfg.run.augment:
        assert raw_model.rocket_league, "run.augment draws Rocket League's pitch symmetries"
        augment = MatchAugment(
            list(raw_model.config.exclude_physical_states),
            list(cfg.dataset.actions.valid_keys),
            schema=raw_model.config.state_schema,
            # true: every symmetry; "half_turn": the half turn alone, canonical slot order kept
            mode=cfg.run.augment if isinstance(cfg.run.augment, str) else "all",
        ).to(device)

    use_muon = cfg.optim.get("name", "adamw") == "muon"
    if use_muon:
        optimizer = Muon(muon_param_groups(raw_model), **cfg.optim.optimizer)
    else:
        optimizer = torch.optim.AdamW(
            ddp_model.parameters(),
            # `lr` needs to be a tensor to compile the backward pass
            **{**cfg.optim.optimizer, "lr": torch.tensor(cfg.optim.optimizer.lr)},
        )
    lr_scheduler = WarmupConstantCosineDecayLR(optimizer, **cfg.optim.scheduler)

    # Muon's step (python loops + bf16 Newton-Schulz) stays eager; only AdamW gains
    # anything from the compiled fused path.
    @torch.compile(disable=not cfg.run.get("compile") or use_muon)
    def optimizer_step():
        optimizer.step()
        lr_scheduler.step()

    # Batch ramp-up (optional): the per-GPU batch doubles from batch_size / 8 to batch_size
    # in four equal phases over run.batch_rampup_steps, with the lr scaled by
    # sqrt(B / B_target) alongside (large-batch sqrt rule) - small batches spend the
    # high-noise early phase on more optimizer steps per frame.
    rampup_steps = int(cfg.run.get("batch_rampup_steps", 0))
    target_batch = int(cfg.run.batch_size)
    phases = [(0, target_batch)]
    if rampup_steps > 0:
        assert target_batch % 8 == 0
        phases = [(i * rampup_steps // 4, target_batch >> (3 - i)) for i in range(4)]
    original_base_lrs = list(lr_scheduler.base_lrs)

    def phase_batch_size(step: int) -> int:
        return max(batch for start, batch in phases if step >= start)

    def enter_phase(step: int):
        batch_size = phase_batch_size(step)
        lr_scheduler.base_lrs = [
            base * math.sqrt(batch_size / target_batch) for base in original_base_lrs
        ]
        phase_cfg = OmegaConf.merge(cfg, {"run": {"batch_size": batch_size}})
        return batch_size, create_dataloaders(phase_cfg, raw_model)[0]

    iter_train_dataloader = iter(train_dataloader)
    with display_execution_time("Warming up dataloader", print_output=is_main_process):
        next(iter_train_dataloader)

    training_tracker, checkpoint_manager = _train.tracker_and_checkpoints(
        cfg, raw_model, output_dir, device, optimizer=optimizer, lr_scheduler=lr_scheduler
    )
    start_step = _train.resume(checkpoint_manager, cfg, output_dir) or 0
    last_eval_checkpoint: Path | None = None

    # Self-forcing (training.self_forcing, off by default): mode `through`, the last `steps`
    # frames of every window a KV-cached rollout of the model's own frames, trained through
    # (forward_unrolled). The older flat `run.unroll_*` keys still work.
    sf = _train.self_forcing(cfg, raw_model)
    unroll_kwargs = {}
    if sf.enabled and sf.mode == "through":
        unroll_kwargs = {
            "unroll_steps": sf.steps,
            "unroll_weight": sf.weight,
            "unroll_grad": sf.grad,
        }
    # Mode `context` runs inside the model's forward (PhysicalWorldModel.self_forced_history).

    current_batch = target_batch
    for iter_num in range(start_step, int(cfg.run.steps)):
        if phase_batch_size(iter_num) != current_batch:
            current_batch, train_dataloader = enter_phase(iter_num)
            iter_train_dataloader = iter(train_dataloader)
        batch = _train.next_batch(iter_train_dataloader, device, training_tracker)
        if augment is not None:
            batch = augment(batch)
        optimizer.zero_grad(set_to_none=True)
        with _train.amp_context(), _train.first_step_timer(cfg, iter_num):
            losses = ddp_model(batch, **unroll_kwargs)

        losses["loss_total"].backward()
        optimizer_step()
        checkpoint_manager.model_ema.step()

        training_tracker.on_batch_processed(batch, losses)

        _train.log_step(cfg, iter_num, training_tracker, optimizer, losses)

        if periodic_event(
            iter_num, cfg.validation.val_every, cfg.run.steps, include_0=cfg.validation.val_first
        ):
            # A fresh iterator each time, so the same fixed subsample is scored every time
            with checkpoint_manager.model_ema.average_parameters():
                _train.validation_losses(
                    raw_model,
                    iter(val_dataloader),
                    int(cfg.validation.val_n_batches),
                    device,
                    iter_num,
                )

        _train.save_checkpoint(checkpoint_manager, iter_num, losses)
        if (
            is_main_process
            and downstream_eval
            and iter_num > 0
            and periodic_event(iter_num, cfg.metrics.metrics_every, cfg.run.steps)
            and checkpoint_manager.latest_checkpoint is not None
        ):
            last_eval_checkpoint = _train.submit_downstream_eval(checkpoint_manager)

    _train.save_checkpoint(checkpoint_manager, iter_num, losses, final=True)
    # The final checkpoint's eval always renders video (eval_physical_wm_video runs only
    # every metrics.video_every otherwise); make sure it is submitted exactly once.
    if (
        is_main_process
        and downstream_eval
        and checkpoint_manager.latest_checkpoint != last_eval_checkpoint
    ):
        _train.submit_downstream_eval(checkpoint_manager)

    logger.info("Done training")
    torch.distributed.destroy_process_group()


def create_dataloaders(cfg: DictConfig, model: PhysicalWorldModel):
    if model.rocket_league:
        assert cfg.dataset.n_players == model.config.n_players
    else:
        # one perspective per recording; its ego is player slot 0 of the model's n_players
        assert cfg.dataset.n_players == 1, cfg.dataset.n_players
    assert len(cfg.dataset.actions.valid_keys) == model.config.action_dim

    common_kwargs = {
        "modalities": ["states", "actions"],
        "num_frames": model.config.clip_length,
        "target_fps": model.config.fps,
        "valid_keys": list(cfg.dataset.actions.valid_keys),
        "exclude_physical_states": list(model.config.exclude_physical_states),
        "n_players": cfg.dataset.n_players,
        "omit_replays": cfg.dataset.get("omit_replays", False),
        "infinite": True,
        **dataset_kwargs(cfg.dataset),
    }

    train_dataloader = create_unified_dataloader(
        index_path=Path(cfg.dataset.train_webdataset_index),
        batch_size=cfg.run.batch_size,
        seed=cfg.run.seed,
        **common_kwargs,
        **cfg.dataloader,
    )
    val_dataloader = create_unified_dataloader(
        index_path=Path(cfg.dataset.test_webdataset_index),
        batch_size=cfg.validation.batch_size or cfg.run.batch_size,
        seed=37,
        num_workers=2,
        prefetch_factor=1,
        **common_kwargs,
    )
    return train_dataloader, val_dataloader


if __name__ == "__main__":
    train()
