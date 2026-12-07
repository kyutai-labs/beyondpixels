from __future__ import annotations

import torch
from pydantic import BaseModel


class ActionConfig(BaseModel):
    valid_keys: list[str]
    source_fps: int = 30
    target_fps: int = 10

    @property
    def downsampling_factor(self) -> int:
        if self.target_fps > self.source_fps:
            raise ValueError(
                f"Upsampling not supported: target_fps ({self.target_fps}) > source_fps ({self.source_fps})"
            )
        if self.source_fps % self.target_fps != 0:
            raise ValueError("Only integer downsampling supported for now.")
        return self.source_fps // self.target_fps


# The keys that move a car, out of the full keybind list (the rest is camera, chat and
# scoreboard); NO_ACTION names the frames where a player holds none of them. These are the
# keys the role_multi_260605 players actually press: the percentages in the keybind config
# come from the older role_260516 export, where boost and jump sat on LButton/RButton, and
# neither is pressed once in this data.
CAR_ACTIONS = ("W", "A", "S", "D", "Q", "E", "Space", "LShiftKey", "LControlKey")
NO_ACTION = "none"


class ActionTensors:
    """A tensor representation of the actions that happened over time in a game, with a batch
    dim. The dataloader parses them from the recordings' JSONL files (UnifiedDataset)."""

    def __init__(self, config: ActionConfig, batch_size: int = 1):
        self.config = config
        self.batch_size = batch_size
        self.key_presses: torch.Tensor = torch.zeros(
            (self.batch_size, 0, len(config.valid_keys)), dtype=torch.int32
        )
        self.mouse_movements: torch.Tensor = torch.zeros(
            (self.batch_size, 0, 2), dtype=torch.float32
        )

        # Filled in externally from metadata
        self.game_mouse_sensitivity: torch.Tensor = torch.full(
            (self.batch_size,), float("nan"), dtype=torch.float32
        )

    def select(self, index: torch.Tensor) -> ActionTensors:
        """The samples `index` (a 1-D long tensor) of the batch, in that order."""
        out = ActionTensors(config=self.config, batch_size=int(index.numel()))
        out.key_presses = self.key_presses[index]
        out.mouse_movements = self.mouse_movements[index]
        out.game_mouse_sensitivity = self.game_mouse_sensitivity[
            index.to(self.game_mouse_sensitivity.device)
        ]
        return out

    def slice_time(self, start: int | None, end: int | None) -> ActionTensors:
        sliced = ActionTensors(config=self.config, batch_size=self.batch_size)
        sliced.key_presses = self.key_presses[:, start:end, :]
        sliced.mouse_movements = self.mouse_movements[:, start:end, :]
        sliced.game_mouse_sensitivity = self.game_mouse_sensitivity  # No time dimension
        return sliced

    def hold_time(self, hold: int) -> ActionTensors:
        """The last step of each group of `hold` consecutive steps repeated over the group:
        the stream as a controller running at 1/`hold` the rate would have given it."""
        if hold == 1:
            return self
        groups = torch.arange(self.n_steps, device=self.key_presses.device) // hold
        return self.gather_time(groups * hold + hold - 1)

    def gather_time(self, step_indices: torch.Tensor) -> ActionTensors:
        """Like slice_time, but at arbitrary (possibly non-contiguous) step indices - e.g. a
        clip window stitched across a replay cut."""
        gathered = ActionTensors(config=self.config, batch_size=self.batch_size)
        gathered.key_presses = self.key_presses[:, step_indices, :]
        gathered.mouse_movements = self.mouse_movements[:, step_indices, :]
        gathered.game_mouse_sensitivity = self.game_mouse_sensitivity  # No time dimension
        return gathered

    def slice_batch(self, start: int, end: int) -> ActionTensors:
        sliced = ActionTensors(config=self.config, batch_size=end - start)
        sliced.key_presses = self.key_presses[start:end, :, :]
        sliced.mouse_movements = self.mouse_movements[start:end, :, :]
        sliced.game_mouse_sensitivity = self.game_mouse_sensitivity[start:end]
        return sliced

    def pin_memory(self) -> ActionTensors:
        """Convenience method that propagates to torch.Tensor.pin_memory()."""
        pinned = ActionTensors(config=self.config, batch_size=self.batch_size)
        pinned.key_presses = self.key_presses.pin_memory()
        pinned.mouse_movements = self.mouse_movements.pin_memory()
        pinned.game_mouse_sensitivity = self.game_mouse_sensitivity.pin_memory()
        return pinned

    def to(self, *args, **kwargs) -> ActionTensors:
        """Convenience method that propagates to torch.Tensor.to()."""
        moved = ActionTensors(config=self.config, batch_size=self.batch_size)
        moved.key_presses = self.key_presses.to(*args, **kwargs)
        moved.mouse_movements = self.mouse_movements.to(*args, **kwargs)
        moved.game_mouse_sensitivity = self.game_mouse_sensitivity.to(*args, **kwargs)
        return moved

    def clone(self) -> ActionTensors:
        """Create a deep copy of this ActionTensors."""
        cloned = ActionTensors(config=self.config.model_copy(deep=True), batch_size=self.batch_size)
        cloned.key_presses = self.key_presses.clone()
        cloned.mouse_movements = self.mouse_movements.clone()
        cloned.game_mouse_sensitivity = self.game_mouse_sensitivity.clone()
        return cloned

    @property
    def n_steps(self) -> int:
        assert self.key_presses.shape[1] == self.mouse_movements.shape[1]
        return self.key_presses.shape[1]


def stack_action_tensors(action_tensors_list: list[ActionTensors]) -> ActionTensors:
    assert len(action_tensors_list) > 0

    # What has to match is what survives into the stacked tensors: the key vocabulary and
    # `target_fps`, the timebase they were all resampled to. `source_fps` is a property of the
    # file, already spent in `parse_key_presses`; requiring it to match made a mix of sources
    # recorded at different rates uncollatable. The stacked config keeps the first clip's.
    config = action_tensors_list[0].config
    for at in action_tensors_list:
        assert (at.config.valid_keys, at.config.target_fps) == (
            config.valid_keys,
            config.target_fps,
        ), (
            "All ActionTensors must share a key vocabulary and a target_fps to be stacked, "
            f"got {at.config=} and {config=}"
        )

    batch_size = sum(at.batch_size for at in action_tensors_list)
    stacked = ActionTensors(config=config, batch_size=batch_size)
    stacked.key_presses = torch.cat([at.key_presses for at in action_tensors_list], dim=0)
    stacked.mouse_movements = torch.cat([at.mouse_movements for at in action_tensors_list], dim=0)
    stacked.game_mouse_sensitivity = torch.cat(
        [at.game_mouse_sensitivity for at in action_tensors_list], dim=0
    )

    return stacked
