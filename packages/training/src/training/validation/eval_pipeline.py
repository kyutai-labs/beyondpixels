"""The eval pipeline of a training run: the downstream eval jobs (one config per metric script,
listed in config/eval/*.yaml) its checkpoints are submitted to."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from data.actions import CAR_ACTIONS, NO_ACTION


def wrap_with_env(cmd: str) -> str:
    """Run a `uv run ...` command inside the pixi environment, which provides ffmpeg."""
    return f"pixi run --frozen --locked {cmd}"


def get_eval_cmd() -> str:
    return wrap_with_env(
        "uv run --no-sync --frozen --with 'pytorch-fid,cd-fvd,lpips,torchmetrics[image]' "
        "torchrun --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 "
        "packages/training/src/training/validation/video_metrics.py"
    )


class MetricConfig(BaseModel):
    # Base fields automatically filled by the evaluation pipeline
    checkpoint: str | None = None
    output_dir: str | None = None
    database_path: str | None = None
    # Wandb ID of the OG training run
    # this is used to log eval metrics in the training run itself
    wandb_train_entity: str | None = None
    wandb_train_project: str | None = None
    wandb_train_group: str | None = None
    wandb_train_id: str | None = None
    wandb_train_steps: int = 0
    # Run name and wandb mode for the eval job
    wandb_run_name: str | None = None
    wandb_mode: str = "online"
    # Annoying hack because wandb with `resume` cannot create a new metrics, only add to them, so
    # we need to somehow signal to the training runs which metrics to initialize in adbance
    _logged_metric_names: list[str] = []
    # Command to run this eval
    _cmd: str = ""
    # Cross-evaluation. Both default to None, which is the training-time behaviour: the split
    # comes from the checkpoint's own saved config and the metrics go to wandb only.
    # `test_index` scores a checkpoint on a split it was NOT trained on (Figure 5, right: every
    # model on every data source); `output_json` also writes the scored metrics to a file, so a
    # matrix of runs is assembled without reading them back out of wandb.
    test_index: str | None = None
    output_json: str | None = None


class VideoMetricsConfig(MetricConfig):
    """Config that gather all simple video metrics that requires generating a
    set of videos first."""

    # Webdataset index for the validation set. If None, falls back to the
    # `test_webdataset_index` from the training run's codec_config.yaml.
    index_path: str | None = None
    max_num_samples: int = -1  # limit number of samples if needed
    num_frames_for_fid: int = 3  # number of frames to use per video for FID computation
    # 8 (not 16) so XL-decoder codecs with >= 40 input frames (e.g. tdown) don't OOM on
    # busy nodes; smaller codecs can override upward.
    per_device_batch_size: int = 8
    # resources
    num_nodes: int = 1
    num_gpus: int = 8
    num_cpus_per_gpu: int = 24
    seed: int = 42

    _logged_metric_names: list[str] = [
        "metrics/fid",
        "metrics/fvd",
        "metrics/fdd",
        "metrics/psnr",
        "metrics/lpips",
        "metrics/ssim",
        "metrics/temporal_consistency",
    ]
    # Command to run this eval
    _cmd: str = get_eval_cmd()


# Raw-unit rollout scores (physical_world_model.renderer_eval.state_error_metrics), logged
# once on the states and once on their one-frame steps.
_WM_STATE_METRICS = [
    "rmse_position",
    "rmse_velocity",
    "rmse_orientation",
    "rmse_angular_velocity",
    "rmse_game_clock",
    "rmse_boost",
    "position_error_ball",
    "position_error_ego",
    "position_error_others",
    "accuracy_flags",
    "accuracy_is_overtime",
    "accuracy_team",
    "accuracy_is_on_ground",
    "accuracy_is_supersonic",
    "accuracy_is_demolished",
    "accuracy_has_jumped",
    "accuracy_has_double_jumped",
    "accuracy_has_flip",
    "accuracy_is_dodging",
    "accuracy_is_on_wall",
]


def wm_eval_cmd(script: str) -> str:
    return wrap_with_env(
        "uv run --no-sync --frozen "
        "torchrun --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 "
        f"scripts/eval_physical_wm_{script}.py"
    )


class WmEvalConfig(MetricConfig):
    """What the physical world model's three eval jobs share. Each is its own script and its
    own config because they want different things from a node (see
    physical_world_model.eval_jobs)."""

    seed: int = 42
    # Sampling knobs written onto the loaded model config before the rollout (cfg_scale,
    # inference_noise_level, n_diffusion_steps, tau_schedule, tau_schedule_shift): they cost
    # no training, so a finished checkpoint can be re-scored under each of them.
    inference: dict[str, Any] = {}
    # resources
    num_nodes: int = 1
    num_gpus: int = 8
    num_cpus_per_gpu: int = 24
    partition: str = os.environ.get("PARTITION", "gpu")


class WmMetricsConfig(WmEvalConfig):
    """One ordered pass over the whole test split, scored every way the states allow: drift
    (metrics_wm), per-frame motion (delta), the Frechet distance of both clouds, the per-action
    buckets and the radar videos. Each clip is rolled out twice, once with the ego's actions and
    once with every player's, because the tabs need different conditioning.

    Buckets keep every frame the pass yields, so their counts differ by how often the key is
    pressed - `actions/n_<key>` reports what each one was scored on."""

    # This pass decodes no video, and its rollout is a KV-cached single-frame loop, so the
    # batch costs almost nothing per step until the GPU saturates.
    batch_size: int = 64
    # Opt-in: torch.compile mode for the rollout's steady-state denoise step (e.g.
    # "reduce-overhead" for CUDA graphs); None is eager. Equal up to Inductor's float tolerance.
    compile_mode: str | None = None

    _logged_metric_names: list[str] = [
        *[f"metrics_wm/{name}" for name in _WM_STATE_METRICS],
        "metrics_wm/frechet_distance",
        *[f"delta/{name}" for name in _WM_STATE_METRICS],
        "delta/frechet_distance",
        *[
            f"actions/{metric}_{action}"
            for action in (*CAR_ACTIONS, NO_ACTION)
            for metric in ("frechet_distance", "n")
        ],
    ]
    _cmd: str = wm_eval_cmd("metrics")


class WmVideoMetricsConfig(WmEvalConfig):
    """The rollout driving the frozen renderer, scored in pixels. The expensive one: it
    decodes 576p clips and runs a second model, so by default it renders only on the
    checkpoints metrics.video_every asks for (and the last one)."""

    n_frames: int = 50_000
    every_checkpoint: bool = False  # true = render at every checkpoint, ignoring video_every

    _logged_metric_names: list[str] = [
        "metrics_video/gfid",
        "metrics_video/gfdd",
        "metrics_video/gfvd",
        "metrics_video/gpsnr",
        "metrics_video/dino_cos_drift",
        "metrics_video/dino_l2_drift",
        "metrics_video/n_frames",
        "metrics_video/time_min",
    ]
    _cmd: str = wm_eval_cmd("video")


class EvalCodecConfig(BaseModel):
    # Checkpoint to evaluate
    checkpoint: str | None
    # Each metric will be stored in a different table inside the given database
    database_path: str = "eval_metrics.db"
    # Wandb stuff to propagate to each eval
    wandb_train_entity: str | None = None
    wandb_train_project: str | None = None
    wandb_train_group: str | None = None
    wandb_train_id: str | None = None
    # The rest is configuration for each evaluation metrics
    video_metrics: VideoMetricsConfig | None = None
    wm_metrics: WmMetricsConfig | None = None
    wm_video_metrics: WmVideoMetricsConfig | None = None


class EvalCodecPipeline:
    """Eval pipeline for a single checkpoint"""

    def __init__(self, config: EvalCodecConfig) -> None:
        self.config = config
        self.wandb_train_steps = 0
        if self.config.checkpoint is not None:
            self.update_checkpoint(self.config.checkpoint)

    def update_checkpoint(self, ckpt: str):
        self.config.checkpoint = ckpt
        assert self.config.checkpoint is not None

        self.ckpt_dir = Path(self.config.checkpoint).parent
        for name, subconfig in self.subconfigs:
            assert hasattr(subconfig, "checkpoint"), f"{name} subconfig has no `checkpoint`"
            # Set all the auto-field for the subconfig
            subconfig.checkpoint = self.config.checkpoint
            subconfig.output_dir = str(self.ckpt_dir / "evals" / name)
            subconfig.wandb_train_entity = self.config.wandb_train_entity
            subconfig.wandb_train_project = self.config.wandb_train_project
            subconfig.wandb_train_group = self.config.wandb_train_group
            subconfig.wandb_train_id = self.config.wandb_train_id
            subconfig.wandb_train_steps = self.wandb_train_steps
            subconfig.database_path = str(self.ckpt_dir / self.config.database_path)

    @property
    def metric_names(self) -> list[str]:
        logged_names = []
        for name, subconfig in self.subconfigs:
            assert hasattr(subconfig, "_logged_metric_names"), (
                f"{name} subconfig should have a `_logged_metric_names` entry"
            )
            logged_names.extend(subconfig._logged_metric_names)
        return logged_names

    @property
    def subconfigs(self):
        return [
            (name, subconfig) for name, subconfig in self.config if isinstance(subconfig, BaseModel)
        ]
