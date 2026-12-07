"""Video metrics for one physical-world-model checkpoint: its rollout drives the frozen
neural renderer and the result is scored in pixels (gFID / gFDD / gPSNR / DINO drift) by the
same code that scores the renderer during its own training.

This is the expensive pass - it decodes 576p clips and runs a second model - so it is its own
job, and by default it only runs on the checkpoints the training config asks for
(`metrics.video_every`, plus the last one). The state and action metrics live in
eval_physical_wm_metrics.py and need none of this.
"""

import logging

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig
from rich.logging import RichHandler

from neural_renderer.metrics import (
    create_metrics_dataloader,
    load_frozen_renderer,
    renderer_rollout,
    run_generation_metrics,
)
from physical_world_model import eval_jobs
from physical_world_model.renderer_eval import make_predict_states
from training.training_tracker import periodic_event
from training.validation.eval_pipeline import WmVideoMetricsConfig

logging.basicConfig(format="%(message)s", datefmt="[%X]", handlers=[RichHandler()])
logger = logging.getLogger(__name__)


@hydra.main(
    version_base=None,
    config_path="../packages/training/config/eval/metrics",
    config_name="wm_video_metrics",
)
def evaluate(cfg: DictConfig):
    config: WmVideoMetricsConfig = instantiate(cfg)
    job = eval_jobs.start(config)
    total_steps = int(job.train_cfg.run.steps)
    due = config.every_checkpoint or (
        job.train_steps >= total_steps - 1
        or periodic_event(
            job.train_steps, job.train_cfg.metrics.video_every, total_steps, include_0=False
        )
    )
    if not due:
        logger.info(f"Step {job.train_steps} is not a video checkpoint; nothing to render.")
        job.finish()
        return

    job.train_cfg.metrics.n_frames = config.n_frames
    renderer = load_frozen_renderer(
        job.train_cfg.metrics.renderer_checkpoint,
        job.settings.device,
        compile=bool(job.train_cfg.run.get("compile")),
    )
    assert renderer.backbone.spec.field_names == job.wm.model_spec.field_names, (
        "renderer and physical world model disagree on the state columns"
    )
    assert list(job.train_cfg.dataset.maps) == list(renderer.config.maps)
    # The horizons are world-model frames; the renderer's clock may be finer.
    stride = int(renderer.config.fps) // int(job.wm.config.fps)
    assert stride * int(job.wm.config.fps) == int(renderer.config.fps), (
        f"renderer at {renderer.config.fps} fps, world model at {job.wm.config.fps}"
    )
    n_context = int(job.train_cfg.metrics.rollout_context)
    job.train_cfg.metrics.rollout_context = n_context * stride
    job.train_cfg.metrics.rollout_generate = int(job.train_cfg.metrics.rollout_generate) * stride
    loader = create_metrics_dataloader(
        job.train_cfg,
        renderer.config.fps,
        renderer.config.exclude_physical_states,
        job.train_cfg.dataset.actions.valid_keys,
    )
    # run_generation_metrics logs metrics_video and the rollout videos itself.
    run_generation_metrics(
        cfg=job.train_cfg,
        device=job.settings.device,
        scored=renderer_rollout(renderer, job.train_cfg),
        iter_dataloader=iter(loader),
        iter_num=job.train_steps,
        predict_states=make_predict_states(job.wm, "ego", n_context, stride=stride),
        log_step=False,
    )
    job.finish()


if __name__ == "__main__":
    evaluate()
