from itertools import islice

import pytest
import torch

from data.actions import ActionConfig, ActionTensors
from data.batch import Batch
from data.physical_states import PhysicalStateSpec
from dual_stream.data import (
    DEFAULT_EXCLUDE,
    ClipLoader,
    MixedClipLoader,
    canonical_states,
    free_schedule,
    largest_remainder,
    mix_schedule,
)


def quaternion_dots(states: torch.Tensor, group: list[int]) -> torch.Tensor:
    q = states[..., group]
    return (q[:, 1:] * q[:, :-1]).sum(-1)


def test_canonical_states_makes_every_track_sign_consistent_and_pinned():
    spec = PhysicalStateSpec(DEFAULT_EXCLUDE)
    groups = spec.quaternion_index_groups()
    assert groups, "the spec has rotation fields"
    torch.manual_seed(0)
    states = torch.randn(3, 6, spec.dim)
    for group in groups:
        q = torch.nn.functional.normalize(states[..., group], dim=-1)
        # Flip the sign of some frames, and force a negative w on one clip's first frame.
        q[:, 2::2] *= -1
        q[1, 0, 3] = -q[1, 0, 3].abs()
        states[..., group] = q

    out = canonical_states(states, groups)

    for group in groups:
        assert (quaternion_dots(out, group) >= 0).all()
        assert (out[:, 0, group[3]] >= 0).all()
        # The rotation itself is untouched: every frame is q or -q.
        ratio = out[..., group] / states[..., group]
        assert torch.allclose(ratio.abs(), torch.ones_like(ratio))
    non_quat = [i for i in range(spec.dim) if not any(i in g for g in groups)]
    assert torch.equal(out[..., non_quat], states[..., non_quat])


def test_clip_loader_drops_the_metadata_and_canonicalizes_the_states():
    spec = PhysicalStateSpec(DEFAULT_EXCLUDE)
    groups = spec.quaternion_index_groups()
    states = torch.randn(2, 4, spec.dim)
    batch = Batch(
        video=torch.zeros(2, 4, 3, 8, 8, dtype=torch.uint8),
        physical_states=states,
        slot=torch.tensor([0, 3]),
        map_id=torch.tensor([-1, -1]),
    )
    loader = ClipLoader([(batch, ["metadata"])], groups)

    assert len(loader) == 1
    (out,) = list(loader)
    assert isinstance(out, Batch)
    assert torch.equal(out.slot, batch.slot)
    assert torch.equal(out.physical_states, canonical_states(states, groups))


# --- the mixed-modality loader -----------------------------------------------------------------

T, D = 4, 5


def _actions(value: float) -> ActionTensors:
    a = ActionTensors(ActionConfig(valid_keys=["W", "A"], source_fps=20, target_fps=20))
    a.key_presses = torch.full((1, T, 2), int(value), dtype=torch.int32)
    a.mouse_movements = torch.full((1, T, 2), value)
    a.game_mouse_sensitivity = torch.ones(1)
    return a


def _source(modality: str, value: float):
    """An endless single-clip source tagged by `value`, shaped like `create_clip_dataloader`'s."""

    def clip() -> Batch:
        b = Batch(actions=_actions(value))
        if modality != "state_only":
            b.latents = torch.full((1, T, 3, 2, 2), value)
        if modality != "video_only":
            b.physical_states = torch.full((1, T, D), value)
            b.slot = torch.tensor([2])
            b.map_id = torch.tensor([1])
        return b

    class Endless:
        def __iter__(self):
            while True:
                yield clip()

        def __len__(self):
            return 10**9

    return Endless()


def test_largest_remainder_apportions_exactly():
    assert largest_remainder(64, [1, 1, 2]) == [16, 16, 32]
    assert sum(largest_remainder(7, [1, 1, 1])) == 7


def test_the_paired_seat_is_a_floor():
    # [2, 2, 2, 1] asks for 2/7 paired; at batch 3 it gets one seat in three.
    n_paired, schedule = mix_schedule(3, [2, 2, 2, 1], paired=[0])
    assert n_paired == 1
    assert set(schedule) == {1, 2, 3}
    assert mix_schedule(3, [1, 0, 0, 0], paired=[0]) == (3, [])
    with pytest.raises(AssertionError, match="paired"):
        mix_schedule(3, [0, 1, 1], paired=[0])


def test_mixed_batches_flag_and_zero_what_a_source_lacks():
    loader = MixedClipLoader(
        [_source("paired", 1.0), _source("state_only", 2.0), _source("video_only", 3.0)],
        ["paired", "state_only", "video_only"],
        weights=[1, 1, 1],
        batch_size=3,
        map_overrides=[None, 4, None],
    )
    assert loader.realized_share() == pytest.approx([1 / 3, 1 / 3, 1 / 3])
    batches = list(islice(iter(loader), 8))
    for b in batches:
        assert b.latents.shape == (3, T, 3, 2, 2)
        assert b.physical_states.shape == (3, T, D)
        assert b.has_video[0] and b.has_state[0], "the first seat is always paired"
        assert len(b.actions.key_presses) == 3
        for row in range(3):
            source = b.actions.mouse_movements[row, 0, 0].item()
            if source == 2.0:  # state-only: no pixels, its own states, the rlsynth bucket
                assert not b.has_video[row] and b.has_state[row]
                assert (b.latents[row] == 0).all() and (b.physical_states[row] == 2.0).all()
                assert b.map_id[row] == 4 and b.slot[row] == 2
            if source == 3.0:  # video-only: its pixels, no states, slot 0, no arena
                assert b.has_video[row] and not b.has_state[row]
                assert (b.latents[row] == 3.0).all() and (b.physical_states[row] == 0).all()
                assert b.map_id[row] == -1 and b.slot[row] == 0
    sources = torch.cat([b.actions.mouse_movements[:, 0, 0] for b in batches])
    # Every unpaired source shows up, in the requested proportion to within a seat or two.
    assert (sources == 2.0).sum() == pytest.approx(8, abs=2)
    assert (sources == 3.0).sum() == pytest.approx(8, abs=2)


def test_a_paired_only_mix_carries_all_true_flags():
    loader = MixedClipLoader(
        [_source("paired", 1.0), _source("state_only", 2.0)],
        ["paired", "state_only"],
        weights=[1, 0],
        batch_size=2,
    )
    b = next(iter(loader))
    assert b.has_video.all() and b.has_state.all()
    assert (b.physical_states == 1.0).all()


def test_without_the_floor_a_mix_needs_no_paired_source():
    # Setup A of the supervision sweep: the paired corpus split into state-only and video-only.
    loader = MixedClipLoader(
        [_source("state_only", 2.0), _source("video_only", 3.0)],
        ["state_only", "video_only"],
        weights=[0.3, 0.7],
        batch_size=3,
        paired_floor=False,
    )
    assert loader.realized_share() == pytest.approx([0.3, 0.7], abs=1 / 64)
    batches = list(islice(iter(loader), 64))
    for b in batches:
        assert b.latents.shape == (3, T, 3, 2, 2) and b.physical_states.shape == (3, T, D)
        assert (b.has_video ^ b.has_state).all(), "no sample carries both streams"
    sources = torch.cat([b.actions.mouse_movements[:, 0, 0] for b in batches])
    assert (sources == 2.0).float().mean().item() == pytest.approx(0.3, abs=0.03)


def test_without_the_floor_the_paired_share_can_go_below_one_seat():
    # Setup B: 10% paired, 90% video-only, at batch 3 (the floor would force 33% paired).
    loader = MixedClipLoader(
        [_source("paired", 1.0), _source("video_only", 3.0)],
        ["paired", "video_only"],
        weights=[0.1, 0.9],
        batch_size=3,
        paired_floor=False,
    )
    batches = list(islice(iter(loader), 128))
    sources = torch.cat([b.actions.mouse_movements[:, 0, 0] for b in batches])
    assert (sources == 1.0).float().mean().item() == pytest.approx(0.1, abs=0.03)


def test_a_tiny_weight_opens_a_source_for_shapes_only():
    # X = 0 / 1 endpoints: one stream never scheduled, but its placeholder shape is known.
    assert 1 not in free_schedule([1.0, 1e-6])
    loader = MixedClipLoader(
        [_source("video_only", 3.0), _source("state_only", 2.0)],
        ["video_only", "state_only"],
        weights=[1.0, 1e-6],
        batch_size=3,
        paired_floor=False,
    )
    for b in islice(iter(loader), 4):
        assert b.has_video.all() and not b.has_state.any()
        assert (b.physical_states == 0).all() and b.physical_states.shape == (3, T, D)
