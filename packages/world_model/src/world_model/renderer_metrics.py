"""The video world model on the renderer's generation metrics (`neural_renderer.metrics`):
the same clips, prompt, streamed decode and scores as the renderer, driven by the clip's
actions where the renderer reads its states."""

from collections.abc import Sequence

import torch
from omegaconf import DictConfig

from data.batch import Batch
from data.physical_states import N_CARS, PhysicalStateSpec
from neural_renderer.metrics import ScoredRollout
from world_model.latent_world_model import LatentWorldModel, WorldModelInferenceConfig


def world_model_rollout(
    model: LatentWorldModel,
    metrics: DictConfig,
    inference: WorldModelInferenceConfig,
    exclude_physical_states: Sequence[str],
    state_schema: str | None = None,
) -> ScoredRollout:
    """`metrics` is a training config's `metrics` section; `exclude_physical_states` the
    state layout of the clips, for the radar panels the world model does not read."""

    def rollout(batch: Batch, states: torch.Tensor) -> torch.Tensor:
        return model.sample_rollout_streaming(
            batch, int(metrics.rollout_context), int(metrics.decoder_context), inference
        )

    spec = PhysicalStateSpec(tuple(exclude_physical_states), schema=state_schema)
    if state_schema is None:
        return ScoredRollout(rollout, int(model.config.video.fps), spec.field_names, N_CARS)
    return ScoredRollout(
        rollout, int(model.config.video.fps), spec.field_names, spec.schema.n_players, spec.schema
    )
