"""What the training scripts share: the run's set-up (process group, seed, logging, W&B run and
saved config), its checkpoints (manager, resume, saving), the step log, the validation loss pass
and the downstream eval jobs. Each trainer keeps its own model, data and loop."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import time
from collections import defaultdict
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import torch
import tqdm
import wandb
from omegaconf import DictConfig, OmegaConf
from rich.logging import RichHandler

from training.checkpoint_manager import CheckpointManager
from training.checkpoints import resolve_checkpoint, resume_wandb_run_id
from training.distributed_utils import (
    DistributedSettings,
    get_distributed_settings,
    set_up_distributed,
)
from training.self_forcing import SelfForcingConfig, load_finetune_weights
from training.timing import display_execution_time
from training.training_tracker import TrainingTracker, periodic_event
from training.validation.distributed_metric import DistributedMetric

logging.basicConfig(format="%(message)s", datefmt="[%X]", handlers=[RichHandler()])
logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
EXP_MANAGEMENT = REPO / "packages/training/src/training/exp_management.py"
EARLY_LOGGING_STEPS = 10


def amp_context():
    """bf16 autocast, the only precision the trainers below run at."""
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def start(cfg: DictConfig) -> DistributedSettings:
    """The process group, a per-rank seed, INFO logging on the main process only, and the
    config printed."""
    settings = set_up_distributed()
    torch.manual_seed(cfg.run.seed + settings.rank)
    logging.getLogger().setLevel(logging.INFO if settings.is_main_process else logging.WARNING)
    logger.info("[magenta]" + "=" * 60 + "[/magenta]")
    logger.info("[magenta]Training Configuration:[/magenta]")
    logger.info("[magenta]" + "=" * 60 + "[/magenta]")
    logger.info(OmegaConf.to_yaml(cfg))
    return settings


def init_run(
    cfg: DictConfig, default_root: str, config_filename: str, eval_pipeline: bool = False
) -> str:
    """The run's output dir: `run.output_dir`, else a timestamped one under `default_root`.

    On the main process, also opens the W&B run - re-attached to the original one on resume
    (its id is kept in `wandb_run_id.txt`, or carried by a W&B-URL `continue_from`) so the
    history stays continuous - and saves the config as `config_filename`, the name the model's
    loader looks for. `eval_pipeline` bakes the run's W&B coordinates into the config's eval
    section first: the downstream eval jobs are built from the saved config and log into this
    run."""
    timestamp = datetime.now().strftime("%y%m%d-%H%M")  # noqa: DTZ005
    output_dir = cfg.run.output_dir or f"{default_root}/{timestamp}"
    if not get_distributed_settings().is_main_process:
        return output_dir
    resume_run_id = resume_wandb_run_id(cfg.run.get("continue_from"), output_dir)
    if resume_run_id:
        logger.info(f"Re-attaching to existing W&B run {resume_run_id}")
    run = wandb.init(
        entity=cfg.wandb.entity,
        project=cfg.wandb.project,
        id=resume_run_id,
        resume="allow" if resume_run_id else None,
        name=None if resume_run_id else f"{cfg.wandb.name}-{timestamp}",
        config=OmegaConf.to_container(cfg, resolve=True),
        dir=output_dir,
        mode=cfg.wandb.mode,
    )
    if eval_pipeline:
        cfg.eval.eval_pipeline.wandb_train_entity = cfg.wandb.entity
        cfg.eval.eval_pipeline.wandb_train_project = cfg.wandb.project
        cfg.eval.eval_pipeline.wandb_train_group = cfg.wandb.group
        cfg.eval.eval_pipeline.wandb_train_id = run.id
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, Path(output_dir) / config_filename, resolve=True)
    if resume_run_id is None and cfg.wandb.mode != "disabled":
        (Path(output_dir) / "wandb_run_id.txt").write_text(run.id)
    return output_dir


def log_param_count(model: torch.nn.Module, name: str) -> None:
    """The model's size, its codec's (when it has one) counted apart."""
    total = sum(p.numel() for p in model.parameters())
    codec = getattr(model, "codec", None)
    if codec is None:
        logger.info(f"Initialized {name} with {total / 1e6:.2f}M parameters.")
        return
    in_codec = sum(p.numel() for p in codec.parameters())
    logger.info(
        f"Initialized {name} with {(total - in_codec) / 1e6:.2f}M parameters "
        f"(+{in_codec / 1e6:.2f}M in codec)."
    )


def tracker_and_checkpoints(
    cfg: DictConfig, model: torch.nn.Module, output_dir: str, device, **components
) -> tuple[TrainingTracker, CheckpointManager]:
    """The step-stats tracker, and the checkpoint manager with `components` (optimizers,
    schedulers, ...) registered next to the model and its EMA."""
    tracker = TrainingTracker(
        world_size=torch.distributed.get_world_size(),
        device=device,
        total_steps=int(cfg.run.steps),
    )
    manager = CheckpointManager(
        model,
        checkpoint_dir=output_dir,
        save_every=cfg.run.checkpoint_every,
        keep_recent=cfg.run.checkpoint_keep_recent,
        keep_permanent_every=cfg.run.checkpoint_keep_permanent_every,
        total_steps=int(cfg.run.steps),
        model_ema_decay=cfg.optim.model_ema_decay,
    )
    manager.register(components)
    return tracker, manager


def resume(manager: CheckpointManager, cfg: DictConfig, output_dir: str) -> int | None:
    """The step to continue from: an explicit `run.continue_from`, else the latest checkpoint
    already in `output_dir` (a requeued job); None for a fresh run. An explicit
    `continue_from` that resolves to nothing raises - a typo or a stale path - rather than
    quietly starting a long run over from step 0."""
    source = cfg.run.get("continue_from")
    if source is None:
        if manager.latest_checkpoint is None:
            return None
        logger.info(f"Auto-resuming from existing checkpoint in {output_dir}")
        source = manager.latest_checkpoint
    return manager.continue_from(source)


def next_batch(iterator: Iterator, device, tracker: TrainingTracker):
    """The next training batch on `device`, its wait recorded."""
    t_wait = time.perf_counter()
    batch, _ = next(iterator)
    batch = batch.to(device, non_blocking=True)
    tracker.on_data_wait(time.perf_counter() - t_wait)
    return batch


def first_step_timer(cfg: DictConfig, iter_num: int) -> display_execution_time:
    """Times the run's first forward pass, the one that compiles."""
    return display_execution_time(
        "First model forward pass with compilation "
        "(use compile=false to skip this but make training a lot slower)",
        print_output=iter_num == 0
        and get_distributed_settings().is_main_process
        and bool(cfg.run.get("compile")),
    )


def log_step(
    cfg: DictConfig,
    iter_num: int,
    tracker: TrainingTracker,
    optimizer: torch.optim.Optimizer,
    losses: dict[str, torch.Tensor],
) -> None:
    """The step's stats to W&B every `run.log_every`, and on each of the first steps. Every
    rank must call it: the stats are all-reduced."""
    if iter_num >= EARLY_LOGGING_STEPS and not periodic_event(
        iter_num, cfg.run.log_every, cfg.run.steps
    ):
        return
    stats = tracker.get_stats(step=iter_num) | {
        "train/learning_rate": optimizer.param_groups[0]["lr"]
    }
    if get_distributed_settings().is_main_process:
        logger.info(f"Logging step {iter_num} to wandb, total loss {losses['loss_total'].item()}")
        wandb.log(stats, step=iter_num)


def save_checkpoint(
    manager: CheckpointManager,
    iter_num: int,
    losses: dict[str, torch.Tensor],
    final: bool = False,
    **extra,
) -> None:
    """Save from the main process when one is due (or `final`), with the step's scalar losses.
    Reading the losses back is a device sync, so nothing is read on the other steps."""
    due = final or (iter_num > 0 and manager.should_save(iter_num))
    if due and get_distributed_settings().is_main_process:
        extra_data = {k: v.item() for k, v in losses.items() if v.numel() == 1}
        manager.maybe_save_checkpoint(
            iter_num, extra_data=extra_data | {"iter_num": iter_num} | extra, final=final
        )
    if final:
        torch.distributed.barrier()


def validation_losses(
    model: torch.nn.Module,
    iter_dataloader: Iterator,
    n_batches: int,
    device: torch.device | int | str,
    iter_num: int,
) -> dict[str, float]:
    """The model's losses averaged over `n_batches` validation batches on every rank, logged
    under `test/`."""
    t1 = time.time()
    is_main = get_distributed_settings().is_main_process
    model.eval()
    trackers = defaultdict(lambda: DistributedMetric(device=device))
    for _ in tqdm.trange(n_batches, disable=not is_main, desc="Running validation"):
        batch, _ = next(iter_dataloader)
        batch = batch.to(device)
        with torch.no_grad(), amp_context():
            for k, v in model(batch).items():
                trackers[k].update(v)
    metrics = {k: tracker.compute_and_reset().item() for k, tracker in trackers.items()}
    if is_main:
        logger.info(f"Validation took {time.time() - t1:.2f}s")
        logger.info(
            f"Validation results at step {iter_num}: "
            + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        )
        wandb.log({f"test/{k}": v for k, v in metrics.items()}, step=iter_num)
    model.train()
    torch.cuda.empty_cache()
    torch.distributed.barrier()
    return metrics


def submit_downstream_eval(manager: CheckpointManager) -> Path | None:
    """Launch the eval jobs of the latest checkpoint (exp_management builds the launcheon grid
    from the eval section of the config saved next to the checkpoints) and register their job
    ids, so checkpoint rotation spares the checkpoint until they finish. Main process only."""
    checkpoint = manager.latest_checkpoint
    assert checkpoint is not None
    logger.info(f"Submitting downstream eval for {checkpoint}")

    def exp_management(command: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            f"uv run --no-sync {EXP_MANAGEMENT} --ckpt {checkpoint} {command}",
            shell=True,
            capture_output=True,
            text=True,
            check=False,
        )

    result = exp_management("submit")
    if result.returncode != 0:
        logger.error(
            f"Downstream eval submission failed (exit {result.returncode}):\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
        return None
    lines = (x.strip() for x in exp_management("jobids").stdout.splitlines())
    job_ids = [x for x in lines if re.match(r"^\d+$", x)]
    if job_ids:
        manager.register_eval_jobs(checkpoint.parent, job_ids)
        logger.info(f"Registered eval jobs {job_ids} for checkpoint protection")
    return checkpoint


def check_latents(latents_dir: str, codec_checkpoint: str, height: int, width: int) -> None:
    """A precomputed latent store (scripts/precompute_renderer_latents.py) is only usable by the
    codec that wrote it, at the resolution it was encoded at."""
    manifest = json.loads((Path(latents_dir) / "manifest.json").read_text())
    codec = str(resolve_checkpoint(codec_checkpoint))
    if str(resolve_checkpoint(manifest["codec_checkpoint"])) != codec:
        raise ValueError(
            f"{latents_dir} holds latents of {manifest['codec_checkpoint']}, not {codec}"
        )
    if (manifest["height"], manifest["width"]) != (height, width):
        raise ValueError(f"{latents_dir} was encoded at {manifest['height']}x{manifest['width']}")


def default_root(name: str) -> str:
    """Where a run without `run.output_dir` goes."""
    return f"{os.environ.get('LOG_ROOT', 'runs')}/{name}"


def finetune(cfg: DictConfig, model: torch.nn.Module) -> None:
    """`run.finetune_from`: warm-start the model's weights only, before the EMA, the optimizer
    and DDP exist. A requeued fine-tune then resumes from its own checkpoints (resume()
    overwrites these weights), so the warm start only matters at step 0."""
    source = cfg.run.get("finetune_from")
    if source is not None:
        load_finetune_weights(model, source)


def self_forcing(cfg: DictConfig, model: torch.nn.Module, **defaults) -> SelfForcingConfig:
    """`run.self_forcing` (training.self_forcing) for this model, unset fields filled from
    `defaults` (the model's serving sampler), set on the model and logged. Off by default."""
    import dataclasses

    sf = SelfForcingConfig.from_run(cfg.run)
    fill = {k: v for k, v in defaults.items() if getattr(sf, k) is None and v is not None}
    sf = dataclasses.replace(sf, **fill)
    model.self_forcing = sf
    if sf.enabled and get_distributed_settings().is_main_process:
        logger.info(f"Self-forcing: {sf}")
    return sf
