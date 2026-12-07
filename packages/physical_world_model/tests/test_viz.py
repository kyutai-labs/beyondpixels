import shutil

import pytest
import torch

from data.physical_states import PhysicalStateSpec
from physical_world_model.viz import encode_mp4, render_frames

SPEC = PhysicalStateSpec(("cars.is_local", "cars.player_id"))
KEY_NAMES = [f"K{i}" for i in range(19)]


def make_states(t: int = 6, spec: PhysicalStateSpec = SPEC) -> torch.Tensor:
    g = torch.Generator().manual_seed(3)
    states = torch.zeros((t, spec.dim))
    names = spec.field_names
    states[:, names.index("game.time_remaining")] = torch.linspace(120, 119, t)
    states[:, names.index("game.score_blue")] = 1.0
    for c, value in zip("xyz", (1000.0, -2000.0, 400.0)):
        states[:, names.index(f"ball.location.{c}")] = value + 50 * torch.randn(t, generator=g)
    for i in range(4):
        states[:, names.index(f"cars.{i}.team")] = float(i >= 2)
        states[:, names.index(f"cars.{i}.location.x")] = -3000.0 + 1500.0 * i
        states[:, names.index(f"cars.{i}.location.y")] = torch.linspace(-4000, 4000, t)
        states[:, names.index(f"cars.{i}.rotation.w")] = 1.0
        states[:, names.index(f"cars.{i}.boost_amount")] = torch.linspace(1.0, 0.0, t)
        states[:, names.index(f"cars.{i}.is_on_ground")] = 1.0
    return states


def make_actions(t: int = 6, pressed: tuple[int, ...] = (0, 3, 7)) -> torch.Tensor:
    actions = torch.zeros((t, 4, 19))
    for key in pressed:
        actions[::2, key % 4, key] = 1.0
    return actions


@pytest.mark.parametrize("pressed,nan_frame", [((0, 3, 7), None), ((), 2)])
def test_render_frames(pressed, nan_frame):
    """One panel per frame, keys pressed or not, and a NaN (glitch) frame drawn as missing."""
    t = 6
    gt = make_states(t)
    if nan_frame is not None:
        gt[nan_frame] = float("nan")
    frames = render_frames(
        gt=gt,
        generated=make_states(t),
        actions=make_actions(t, pressed),
        key_names=KEY_NAMES,
        field_names=SPEC.field_names,
        n_context=2,
    )
    assert frames.dtype.name == "uint8" and frames.shape[0] == t and frames.shape[-1] == 3


def test_encode_mp4(tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not on PATH")
    frames = render_frames(
        make_states(), make_states(), make_actions(), KEY_NAMES, SPEC.field_names, n_context=2
    )
    path = encode_mp4(frames, tmp_path / "viz" / "sample.mp4", fps=4)
    assert path.exists() and path.stat().st_size > 1000
