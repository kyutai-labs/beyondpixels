"""What the physical world model's eval jobs share: loading the checkpoint next to its training
config, opening the right wandb run, and logging one tab's worth of metrics.

Each job is its own script and its own config (scripts/eval_physical_wm_metrics.py,
scripts/eval_physical_wm_video.py, scripts/eval_rlsynth_as_wm.py), because they want different
things from a node: the state passes decode no video and roll out at a large batch, while the
renderer pass decodes 576p clips and runs a second model.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import wandb
from omegaconf import DictConfig, OmegaConf

from data.unified_dataset import create_unified_dataloader, dataset_kwargs
from physical_world_model.model import PhysicalWorldModel
from training.distributed_utils import set_up_distributed

logger = logging.getLogger(__name__)

TRAIN_CONFIG = "packages/training/config/train_physical_world_model.yaml"


@dataclass
class EvalJob:
    """One eval job's context: the loaded model, its training config, and the wandb run its
    metrics go to (the training run itself when a train id is given, else a fresh run)."""

    config: Any
    train_cfg: DictConfig
    wm: PhysicalWorldModel
    settings: Any
    device: torch.device
    train_steps: int
    # Every tab logged so far, written to <output_dir>/results.json by finish()
    results: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def is_main(self) -> bool:
        return bool(self.settings.is_main_process)

    def log(self, tab: str, metrics: dict[str, float], media: dict[str, Any] | None = None) -> None:
        """Log one tab: `<tab>/step` carries the training step, since a resumed run cannot be
        logged into its own past."""
        if not self.is_main:
            return
        self.results[tab] = {key: float(value) for key, value in metrics.items()}
        logger.info(
            f"{tab} at step {self.train_steps}: "
            + ", ".join(f"{key}={value:.4f}" for key, value in metrics.items())
        )
        wandb.log(
            {f"{tab}/step": self.train_steps}
            | {f"{tab}/{key}": value for key, value in metrics.items()}
            | (media or {})
        )

    def finish(self) -> None:
        if self.is_main:
            if self.config.output_dir is not None and self.results:
                path = Path(self.config.output_dir) / "results.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                summary = {
                    "checkpoint": str(self.config.checkpoint),
                    "train_steps": self.train_steps,
                    "world_size": int(self.settings.world_size),
                } | self.results
                path.write_text(json.dumps(summary, indent=1, sort_keys=True))
                logger.info(f"Wrote {path}")
            wandb.finish()
        dist.destroy_process_group()

    @property
    def test_index(self) -> str:
        """The split scored: the config's `test_index` override (cross-evaluation), else the
        checkpoint's own validation split."""
        return getattr(self.config, "test_index", None) or str(
            self.train_cfg.dataset.test_webdataset_index
        )

    def write_json(self, results: dict[str, Any]) -> None:
        """Write `results` to the config's `output_json`, if any (main process only), with the
        checkpoint and the splits it was trained and scored on beside them."""
        path = getattr(self.config, "output_json", None)
        if not self.is_main or not path:
            return
        payload = {
            "checkpoint": str(self.config.checkpoint),
            "run_name": self.config.wandb_run_name,
            "test_index": self.test_index,
            "train_index": str(self.train_cfg.dataset.train_webdataset_index),
            "train_steps": self.train_steps,
            **results,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, indent=2))
        logger.info(f"wrote {path}")

    def state_loader(self, batch_size: int):
        """Every window of the test split, once, in index order: the same clips in the same
        sequence for every checkpoint, so two runs differ by the model alone.

        Per-MATCH clips carrying states and every perspective's actions, and no video at all -
        the rollout needs neither pixels nor a renderer, and decoding them was most of the cost
        of these passes. `prepare_batch` routes the actions, so this is the LOADED column
        layout (it reads cars.player_id, which the model layout drops)."""
        metrics = self.train_cfg.metrics
        return create_unified_dataloader(
            index_path=Path(self.test_index),
            modalities=["states", "actions"],
            valid_keys=list(self.train_cfg.dataset.actions.valid_keys),
            batch_size=batch_size,
            num_frames=int(metrics.rollout_context) + int(metrics.rollout_generate),
            target_fps=int(self.wm.config.fps),
            action_target_fps=int(self.wm.config.fps),
            n_players=self.wm.config.n_players if self.wm.rocket_league else 1,
            clips_per_recording=None,
            exclude_physical_states=list(self.wm.config.exclude_physical_states),
            omit_replays=self.train_cfg.dataset.get("omit_replays", False),
            shuffle=False,
            infinite=False,
            num_workers=2,
            max_concurrent_threads=1,
            prefetch_factor=1,
            **dataset_kwargs(self.train_cfg.dataset),
        )


def start(config: Any) -> EvalJob:
    """Set up distribution, load the checkpoint with its training config, apply the sampling
    overrides and open the wandb run."""
    settings = set_up_distributed()
    device = torch.device("cuda", settings.device)
    logging.getLogger().setLevel(logging.INFO if settings.is_main_process else logging.WARNING)

    assert config.checkpoint is not None
    train_cfg = OmegaConf.load(
        Path(config.checkpoint).parents[1] / PhysicalWorldModel.CONFIG_FILENAME
    )
    # Checkpoints from before the downstream-eval era saved a metrics section without the
    # renderer/eval knobs; fill the gaps from the current train config's defaults.
    defaults = OmegaConf.load(Path(__file__).resolve().parents[4] / TRAIN_CONFIG)
    train_cfg.metrics = OmegaConf.merge(defaults.metrics, train_cfg.metrics)

    wm = PhysicalWorldModel.load_from_checkpoint(config.checkpoint, device=device)
    wm.eval()
    for key, value in getattr(config, "inference", {}).items():
        assert hasattr(wm.config, key), f"{key} is not a model config field"
        logger.info(f"Inference override: {key} = {value} (was {getattr(wm.config, key)})")
        setattr(wm.config, key, value)
    logger.info(f"Loaded {config.checkpoint} ({settings.world_size} rank(s))")

    if settings.is_main_process:
        # With a train id, log into the training run; without one (re-scoring a checkpoint
        # whose run never declared these metric keys), open a fresh eval run.
        wandb.init(
            entity=config.wandb_train_entity,
            project=config.wandb_train_project,
            id=str(config.wandb_train_id) if config.wandb_train_id is not None else None,
            name=config.wandb_run_name if config.wandb_train_id is None else None,
            group=str(config.wandb_train_group) if config.wandb_train_group is not None else "",
            dir=config.output_dir,
            mode=config.wandb_mode,
            resume="must" if config.wandb_train_id is not None else None,
            # Don't overwrite the training run's own metadata (its launch command and stats).
            settings=wandb.Settings(x_disable_stats=True, x_disable_meta=True),
        )
    return EvalJob(
        config=config,
        train_cfg=train_cfg,
        wm=wm,
        settings=settings,
        device=device,
        train_steps=int(config.wandb_train_steps),
    )
