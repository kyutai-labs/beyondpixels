"""Every state metric for one physical-world-model checkpoint, from a single ordered pass over
the whole test split: how far the rollout drifts from the truth (metrics_wm), how wrong its
per-frame motion is (delta), how close its state and motion clouds are to the real ones
(Frechet distance, on both tabs), how it answers each key (actions), and the radar videos.

Two rollouts per batch, because the tabs ask different questions of the same clips. metrics_wm
and delta score the serving setting, where only the conditioned car's keys are known; the
per-action buckets need every car's own keys, or three of the four would be answering zeros and
their deltas would say nothing about the key their player held.

No renderer and no pixels - the loader asks for states and actions only, so nothing decodes
video, which is what lets this run at a real batch size. The clips are whole matches: the
model's own convention picks the conditioned car (lowest player_id), and that car is the `ego`
of the per-entity errors.
"""

import logging
import time
from collections import defaultdict

import hydra
import torch
import wandb
from hydra.utils import instantiate
from omegaconf import DictConfig
from rich.logging import RichHandler

from physical_world_model import eval_jobs
from physical_world_model.renderer_eval import (
    ActionDistributionMetrics,
    StateDistributionMetrics,
    state_error_metrics,
)
from physical_world_model.viz import render_frames
from training.validation.distributed_metric import DistributedMetric
from training.validation.eval_pipeline import WmMetricsConfig

logging.basicConfig(format="%(message)s", datefmt="[%X]", handlers=[RichHandler()])
logger = logging.getLogger(__name__)


@hydra.main(
    version_base=None,
    config_path="../packages/training/config/eval/metrics",
    config_name="wm_metrics",
)
def evaluate(cfg: DictConfig):
    config: WmMetricsConfig = instantiate(cfg)
    job = eval_jobs.start(config)
    wm, device = job.wm, job.device
    n_context = int(job.train_cfg.metrics.rollout_context)

    trackers: dict[str, DistributedMetric] = defaultdict(lambda: DistributedMetric(device=device))
    distribution = StateDistributionMetrics(wm, frame_stride=max(1, int(wm.config.fps) // 2))
    per_action = ActionDistributionMetrics(wm, list(job.train_cfg.dataset.actions.valid_keys))
    captured: dict[str, torch.Tensor] = {}

    start, windows = time.perf_counter(), 0
    for batch, _ in job.state_loader(config.batch_size):
        batch = batch.to(device)
        windows += len(batch)
        raw, valid, actions = wm.prepare_batch(batch)
        everyone = torch.ones(len(batch), wm.config.n_players, dtype=torch.bool, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = wm.rollout_states(
                raw, valid, actions, n_context, compile_mode=config.compile_mode
            )
            pred_conditioned = wm.rollout_states(
                raw, valid, actions, n_context, conditioned=everyone,
                compile_mode=config.compile_mode,
            )  # fmt: skip
        span = slice(n_context, None)
        # prepare_batch conditions the lowest-player_id car; that is what `ego` means here.
        ego_slot = (wm.slot_ranks(batch.physical_states.float()) == 0).long().argmax(-1)
        for key, value in state_error_metrics(pred[:, span], raw[:, span], wm, ego_slot).items():
            trackers[key].update(value)
        for key, value in state_error_metrics(
            pred[:, span].diff(dim=1), raw[:, span].diff(dim=1), wm, ego_slot
        ).items():
            trackers[f"delta/{key}"].update(value)
        distribution.update(pred[:, span], raw[:, span])
        per_action.update(pred_conditioned[:, span], raw[:, span], actions[:, span])
        logger.info(f"{windows} windows/rank in {(time.perf_counter() - start) / 60:.1f} min")
        if job.is_main and not captured:
            captured = {
                "gt": raw.float().cpu(),
                "generated": pred.float().cpu(),
                "actions": actions.float().cpu(),
                "slot": ego_slot.cpu(),
            }

    scored = {key: tracker.compute_and_reset().item() for key, tracker in trackers.items()}
    clouds = distribution.compute_and_reset()
    state_metrics = {k: v for k, v in scored.items() if not k.startswith("delta/")}
    state_metrics["frechet_distance"] = clouds["frechet_distance"].item()
    delta_metrics = {
        k.removeprefix("delta/"): v for k, v in scored.items() if k.startswith("delta/")
    }
    delta_metrics["frechet_distance"] = clouds["delta_frechet_distance"].item()
    logger.info(f"per-action frames: {per_action.counts}")
    action_metrics = {k: v.item() for k, v in per_action.compute_and_reset().items()}

    videos = {}
    if job.is_main:
        # One key per video: a LIST under one key serializes as a batched "videos" object
        # that the wandb UI cannot build media panels from (Media/Video grayed out).
        videos = {
            f"rollouts/radar_{i}": wandb.Video(
                render_frames(
                    captured["gt"][i],
                    captured["generated"][i],
                    captured["actions"][i],
                    list(job.train_cfg.dataset.actions.valid_keys),
                    wm.model_spec.field_names,
                    n_context,
                    ego_slot=int(captured["slot"][i]),
                ).transpose(0, 3, 1, 2),
                fps=wm.config.fps,
                format="mp4",
                caption=f"slot={int(captured['slot'][i])}",
            )
            for i in range(min(int(job.train_cfg.metrics.viz_n_samples), len(captured["slot"])))
        }
    job.write_json(
        {
            "windows": windows,
            **{f"metrics_wm/{k}": v for k, v in state_metrics.items()},
            **{f"delta/{k}": v for k, v in delta_metrics.items()},
            **{f"actions/{k}": v for k, v in action_metrics.items()},
        }
    )
    job.log("metrics_wm", state_metrics, videos)
    job.log("delta", delta_metrics)
    job.log("actions", action_metrics)
    job.finish()


if __name__ == "__main__":
    evaluate()
