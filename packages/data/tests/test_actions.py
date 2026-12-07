import pytest
import torch

from data.actions import ActionConfig, ActionTensors, stack_action_tensors


def make_actions(keys: list[list[int]], mouse_x: list[float], sensitivity: float = 1.0):
    """One-recording ActionTensors with the given per-step key presses and mouse x deltas."""
    at = ActionTensors(ActionConfig(valid_keys=["W", "A"], source_fps=10, target_fps=10))
    at.key_presses = torch.tensor([keys], dtype=torch.int32)
    at.mouse_movements = torch.tensor([[[x, 0.0] for x in mouse_x]])
    at.game_mouse_sensitivity = torch.tensor([sensitivity])
    return at


def test_slice_and_stack():
    at = make_actions([[1, 0], [0, 1], [1, 1], [0, 0]], [10.0, 20.0, 30.0, 40.0], 2.5)
    sliced = at.slice_time(1, 3)
    assert sliced.key_presses.tolist() == [[[0, 1], [1, 1]]]
    assert sliced.mouse_movements[0, :, 0].tolist() == [20.0, 30.0]
    assert sliced.game_mouse_sensitivity.tolist() == [2.5]  # no time dimension

    stacked = stack_action_tensors([at, make_actions([[0, 0]] * 4, [0.0] * 4, 1.0), at])
    assert stacked.batch_size == 3
    rows = stacked.slice_batch(1, 3)
    assert rows.key_presses[:, 0].tolist() == [[0, 0], [1, 0]]
    assert rows.game_mouse_sensitivity.tolist() == [1.0, 2.5]


def test_upsampling_raises_error():
    config = ActionConfig(valid_keys=[], source_fps=10, target_fps=30)
    with pytest.raises(ValueError, match="Upsampling not supported"):
        _ = config.downsampling_factor


def test_clone_is_deep():
    at = make_actions([[1, 0], [0, 1]], [10.0, 20.0], 1.5)
    cloned = at.clone()
    assert set(vars(cloned)) == set(vars(at)), "clone() misses an attribute"
    for name, value in vars(at).items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, getattr(cloned, name))
            getattr(cloned, name).fill_(999)
            assert not torch.equal(value, getattr(cloned, name)), f"{name} is shared"
    assert cloned.config == at.config and cloned.config is not at.config


def test_hold_time_repeats_the_last_step_of_each_group():
    at = make_actions([[1, 0], [0, 1], [1, 1], [0, 0]], [1.0, 2.0, 3.0, 4.0])
    held = at.hold_time(2)
    assert held.key_presses.tolist() == [[[0, 1], [0, 1], [0, 0], [0, 0]]]
    assert held.mouse_movements[0, :, 0].tolist() == [2.0, 2.0, 4.0, 4.0]
    assert at.hold_time(1) is at
