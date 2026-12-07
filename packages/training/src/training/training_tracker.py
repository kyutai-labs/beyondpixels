from __future__ import annotations

import datetime
import json
import logging
import os
import subprocess
import threading
import time
from collections import defaultdict

import torch
import wandb

from data.batch import Batch
from training.validation.distributed_metric import DistributedMetric

logger = logging.getLogger(__name__)


class TrainingTracker:
    """Tracks training statistics: throughput, losses, and ETA."""

    def __init__(
        self,
        world_size: int,
        device: str | int | torch.device = "cpu",
        total_steps: int | None = None,
    ):
        self.world_size = world_size
        self.device = device
        self.total_steps = total_steps
        self.training_start_time: float | None = None
        self.current_start_time = time.time()
        self.total_n_frames_processed = 0

        self.cur_n_frames_processed = 0
        self.cur_data_wait_s = 0.0
        self.cur_losses: dict[str, DistributedMetric] = defaultdict(
            lambda: DistributedMetric(device=self.device)
        )

    def on_data_wait(self, seconds: float) -> None:
        """Time the training loop spent blocked on the dataloader for one batch; logged as the
        fraction of wall time (`System/data_wait_frac`), which is the input-starvation signal."""
        self.cur_data_wait_s += seconds

    def on_batch_processed(self, batch: Batch, losses: dict[str, torch.Tensor]) -> None:
        if self.training_start_time is None:
            self.training_start_time = time.time()
        if self.current_start_time is None:
            self.current_start_time = time.time()

        frames = batch.video if batch.video is not None else batch.physical_states
        if frames is None:  # latents-only batch (a VWM on precomputed latents, no states asked for)
            frames = batch.latents
        n_frames_in_batch = frames.shape[0] * frames.shape[1]

        self.total_n_frames_processed += n_frames_in_batch

        self.cur_n_frames_processed += n_frames_in_batch
        for k, v in losses.items():
            self.cur_losses[k].update(v)

    def get_stats(self, step: int) -> dict[str, float]:
        if self.current_start_time is None:
            return {}

        elapsed_time = time.time() - self.current_start_time
        if elapsed_time == 0:
            return {}

        n_frames_processed_per_sec = self.cur_n_frames_processed / elapsed_time
        data_wait_frac = self.cur_data_wait_s / elapsed_time
        losses_to_log = {
            f"train/{k}": metric.compute_and_reset().item() for k, metric in self.cur_losses.items()
        }

        self.current_start_time = time.time()
        self.cur_n_frames_processed = 0
        self.cur_data_wait_s = 0.0

        eta_stats: dict[str, float] = {}
        if self.total_steps is not None and step > 0:
            if self.training_start_time is not None:
                total_elapsed = time.time() - self.training_start_time
                steps_remaining = self.total_steps - step
                time_per_step = total_elapsed / step
                eta_seconds = steps_remaining * time_per_step
                eta_stats["System/eta_hours"] = eta_seconds / 3600

        stats = {
            "System/n_frames_processed": self.total_n_frames_processed * self.world_size,
            "System/throughput_fps_total": n_frames_processed_per_sec * self.world_size,
            "System/throughput_fps_per_gpu": n_frames_processed_per_sec,
            "System/data_wait_frac": data_wait_frac,
            **losses_to_log,
            **eta_stats,
        }

        if torch.cuda.is_available():
            # The high-water mark since the run started, not since the last log: what decides
            # whether a batch size fits is the worst step, and a validation or metrics pass can
            # be the one that sets it.
            stats["System/peak_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
            stats["System/peak_memory_reserved_gb"] = torch.cuda.max_memory_reserved() / 1e9

        self._update_slurm_job_extra(stats)

        peak = stats.get("System/peak_memory_gb")
        logger.info(
            f"Step {step}: {n_frames_processed_per_sec:.1f} frames/s/gpu"
            + ("" if peak is None else f", peak {peak:.1f} GB allocated")
        )

        return stats

    def _update_slurm_job_extra(self, stats: dict) -> None:
        """Update the SLURM job's Extra field with the given stats.

        This is parsed by Podmon 2 and displayed in the dashboard.
        """

        slurm_extra = {}

        if wandb.run is not None:
            slurm_extra["wandb_run_url"] = wandb.run.url

        if stats.get("System/eta_hours") is not None:
            eta_seconds = stats["System/eta_hours"] * 3600
            eta_time = datetime.datetime.now(datetime.UTC) + datetime.timedelta(seconds=eta_seconds)
            slurm_extra["podmon_eta"] = eta_time.strftime("%Y-%m-%dT%H:%M:%SZ")

        def update() -> None:
            try:
                update_slurm_job_extra(slurm_extra)
            except RuntimeError as e:
                # Don't crash the training for this
                logger.warning(f"Failed to update SLURM job extra: {e}")

        # scontrol can take its whole 2 s timeout under load; keep that off the training step.
        threading.Thread(target=update, daemon=True).start()


def periodic_event(
    step: int, interval: int | str, total_steps: int | None = None, include_0: bool = True
) -> bool:
    """Determine if an action should occur at the current step based on interval or percentage."""
    if step == 0:
        return include_0

    if isinstance(interval, int):
        return step % interval == 0
    elif isinstance(interval, str) and interval.endswith("%"):
        percent = float(interval[:-1])
        if percent <= 0 or percent > 100:
            raise ValueError("interval percentage must be between 1 and 100")

        if total_steps is None:
            raise ValueError("total_steps must be provided when using percentage intervals")

        steps_interval = max(1, int(total_steps * (percent / 100)))
        return step % steps_interval == 0
    else:
        raise ValueError(
            f"Invalid interval: {interval}. Must be int or percentage string (e.g. '10%')"
        )


def update_slurm_job_extra(extra: dict, timeout_sec: float = 2.0) -> None:
    """Update the Extra field of the current SLURM job via scontrol.

    Runs: scontrol update JobId=<SLURM_JOB_ID> Extra='{"key": "value"}'

    Raises RuntimeError if not on SLURM, if scontrol exits non-zero, or if the
    command times out. Callers running this during training should catch RuntimeError
    to avoid crashing.
    """
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        raise RuntimeError("Not running on SLURM (SLURM_JOB_ID not set).")

    extra_str = json.dumps(extra)
    cmd = ["scontrol", "update", f"JobId={job_id}", f"Extra={extra_str}"]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"scontrol update timed out after {timeout_sec:.1f}s.")
    except FileNotFoundError:
        raise RuntimeError(
            "scontrol not found on PATH (probably because you're inside a "
            "container that doesn't expose it)."
        )

    if result.returncode != 0:
        raise RuntimeError(
            f"scontrol update failed (exit {result.returncode}): {result.stderr.strip()}"
        )
