from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, fields
from typing import Any

import torch

from data.actions import ActionTensors


# Note: Using dataclass here instead of Pydantic because Pydantic + torch.compile() has some
#   issues: Pydantic's validation can't be compiled, and using Batch.model_construct() leads to an
#   infinite loop in compilation.
@dataclass
class Batch:
    """The one batch type of the unified dataloader: a field per modality, None when the
    modality was not requested (see data.unified_dataset).

    Any kind of metadata should not live inside this class - only what's actually relevant
    to the models.
    """

    video: torch.Tensor | None = None  # (B, T, C, H, W) uint8
    latents: torch.Tensor | None = None  # (B, T, C, H, W) bf16 raw codec latents, in place of video
    # Per-recording samples: batch row = one perspective, key_presses (B, T, K). Per-match
    # samples: the n_players perspectives are adjacent rows in the leading dim (ascending
    # player_id), key_presses (B * P, T, K) - the same convention grouped video batches use.
    actions: ActionTensors | None = None
    physical_states: torch.Tensor | None = None  # (B, T, D) float32
    slot: torch.Tensor | None = None  # (B,) long: the ego car's canonical slot
    map_id: torch.Tensor | None = None  # (B,) long: index into the dataset's `maps`, -1 if none
    # Which streams each sample actually carries, for the dual-stream model's mixed-modality
    # loader (dual_stream.data): False marks a zero placeholder the model must neither score
    # nor read. None, what every single-source loader yields, means every sample has both.
    has_video: torch.Tensor | None = None  # (B,) bool
    has_state: torch.Tensor | None = None  # (B,) bool

    def _map(self, fn) -> Batch:
        return Batch(**{f.name: fn(getattr(self, f.name)) for f in fields(self)})

    def pin_memory(self) -> Batch:
        """Convenience method that propagates to torch.Tensor.pin_memory().

        This is called by the DataLoader.
        """
        return self._map(lambda v: v.pin_memory() if v is not None else None)

    def to(self, *args: Any, **kwargs: Any) -> Batch:
        """Convenience method that propagates to torch.Tensor.to()."""
        return self._map(lambda v: v.to(*args, **kwargs) if v is not None else None)

    def clone(self) -> Batch:
        """Convenience method that propagates to torch.Tensor.clone()."""
        return self._map(lambda v: v.clone() if v is not None else deepcopy(v))

    def __len__(self) -> int:
        for v in (self.video, self.latents, self.physical_states):
            if v is not None:
                return v.shape[0]
        assert self.actions is not None, "empty Batch"
        return self.actions.batch_size

    def slice_batch(self, start: int, end: int) -> Batch:
        """Slice the batch dimension to [start, end). Does not copy, just slices."""
        return self._map(
            lambda v: (
                v.slice_batch(start, end)
                if isinstance(v, ActionTensors)
                else v[start:end]
                if v is not None
                else None
            )
        )

    def slice_time(self, start: int | None, end: int | None) -> Batch:
        """Slice the batch in time dimension to [start, end). Does not copy, just slices.

        `physical_states` shares the video's frame timeline, so it slices like video; the
        per-sample `slot`/`map_id` have no time dimension and pass through.
        """
        maybe = lambda v, s: s(v) if v is not None else None
        return Batch(
            video=maybe(self.video, lambda v: v[:, start:end]),
            latents=maybe(self.latents, lambda v: v[:, start:end]),
            actions=maybe(self.actions, lambda a: a.slice_time(start, end)),
            physical_states=maybe(self.physical_states, lambda s: s[:, start:end]),
            slot=self.slot,
            map_id=self.map_id,
            has_video=self.has_video,
            has_state=self.has_state,
        )
