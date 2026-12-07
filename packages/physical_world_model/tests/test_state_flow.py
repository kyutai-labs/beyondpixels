import json

import pytest
import torch

from data.physical_states import PhysicalStateSpec
from physical_world_model.model import StateNormalizer
from physical_world_model.physical_state_stats import FINAL_KEYS, save_final
from physical_world_model.state_flow import StateFlowSpace, StateHead

SPEC = PhysicalStateSpec(("cars.player_id", "cars.is_local"))


@pytest.fixture
def stats_path(tmp_path):
    """A synthetic stats file: zero-mean, sigma 2, bounds wide enough not to bind."""
    names = SPEC.field_names
    dim = len(names)
    mean = torch.zeros(dim)
    std = torch.full((dim,), 2.0)
    low = torch.full((dim,), -20_000.0)
    high = torch.full((dim,), 20_000.0)
    # `cars.0.team` and `cars.1.team` never vary, the way the real stats report them.
    constant = [names.index("cars.0.team"), names.index("cars.1.team")]
    for i in constant:
        low[i] = high[i] = 7.0
        std[i] = 0.0
    stats = {"mean": mean, "std": std, "min": low, "max": high}
    stats |= {f"delta_{k}": v.clone() for k, v in stats.items()}
    assert set(stats) == set(FINAL_KEYS)
    path = tmp_path / "stats.safetensors"
    save_final(stats, path, metadata={"field_names": json.dumps(names)})
    return str(path), constant


def test_flow_space_whitens_and_round_trips(stats_path):
    path, _ = stats_path
    flow = StateFlowSpace(SPEC, path, normalization="std", clip=4.0)
    torch.manual_seed(0)
    raw = torch.randn(2, 3, SPEC.dim).clamp(-3, 3) * 2.0  # inside 3 sigma, so nothing clips
    raw[..., flow.flag_mask] = (raw[..., flow.flag_mask] > 0).float()

    z = flow.encode(raw)
    # Whitening divides the continuous columns by their sigma, here 2.
    continuous = ~flow.flag_mask
    assert torch.allclose(z[..., continuous], raw[..., continuous] / 2.0, atol=1e-5)
    # Decoding returns the raw units for every predicted column.
    back = flow.decode(z)
    assert torch.allclose(back[..., flow.target_mask], raw[..., flow.target_mask], atol=1e-3)


def test_flags_are_mapped_to_plus_minus_one(stats_path):
    path, _ = stats_path
    flow = StateFlowSpace(SPEC, path)
    flags = flow.flag_mask.nonzero().flatten()
    assert flags.numel() > 0

    raw = torch.zeros(1, 1, SPEC.dim)
    assert torch.all(flow.encode(raw)[..., flags] == -1.0)
    raw[..., flags] = 1.0
    assert torch.all(flow.encode(raw)[..., flags] == 1.0)


def test_clip_bounds_the_flow_space(stats_path):
    path, _ = stats_path
    flow = StateFlowSpace(SPEC, path, clip=4.0)
    # A heavy tail 1000 sigma out must not reach the loss as 1000; that is what would drown
    # every other dimension.
    raw = torch.full((1, 1, SPEC.dim), 5000.0)
    assert flow.encode(raw).abs().max() <= 4.0


def test_constant_columns_are_dropped_and_written_back(stats_path):
    path, constant = stats_path
    flow = StateFlowSpace(SPEC, path)
    assert not flow.target_mask[constant].any()
    assert flow.target_mask.sum() == SPEC.dim - len(constant)

    decoded = flow.decode(torch.randn(2, 3, SPEC.dim))
    assert torch.all(decoded[..., constant] == 7.0)


@pytest.mark.parametrize("relative", [False, True])
def test_stats_survive_a_state_dict_round_trip(stats_path, relative):
    # The flow space is rebuilt with stats_path=None when a checkpoint is loaded, so its
    # buffers have to travel in the state_dict or inference silently runs unwhitened.
    path, _ = stats_path
    trained = StateFlowSpace(SPEC, path, relative=relative, anchored=relative)
    reloaded = StateFlowSpace(SPEC, None, relative=relative, anchored=relative)
    reloaded.load_state_dict(trained.state_dict())

    assert torch.equal(reloaded.target_mask, trained.target_mask)
    raw = torch.randn(2, 3, SPEC.dim) * 10
    for got, expected in zip(reloaded.encode_clip(raw), trained.encode_clip(raw)):
        assert (got is None and expected is None) or torch.equal(got, expected)


def test_relative_flow_space_encodes_steps(stats_path):
    path, _ = stats_path
    flow = StateFlowSpace(SPEC, path, normalization="std", clip=4.0, relative=True, anchored=True)
    torch.manual_seed(0)
    raw = torch.randn(2, 4, SPEC.dim)
    raw[..., flow.flag_mask] = (raw[..., flow.flag_mask] > 0).float()
    continuous = ~flow.flag_mask

    z, anchor = flow.encode_clip(raw)
    # The delta stats in this fixture have sigma 2 as well, so a step is halved.
    steps = raw[:, 1:] - raw[:, :-1]
    assert torch.allclose(z[:, 1:][..., continuous], steps[..., continuous] / 2.0, atol=1e-5)
    # A clip opens on a zero step: there is no previous frame to have moved from.
    assert torch.all(z[:, 0][..., continuous] == 0.0)
    # ... and on the previous frame's absolute state, which for frame 0 is itself.
    assert torch.allclose(anchor[:, 0][..., continuous], raw[:, 0][..., continuous] / 2.0)
    assert torch.allclose(anchor[:, 1:][..., continuous], raw[:, :-1][..., continuous] / 2.0)

    # Decoding a step needs the frame it steps from, and returns to raw units.
    back = flow.decode(z[:, 1:], raw[:, :-1])
    assert torch.allclose(back[..., flow.target_mask], raw[:, 1:][..., flow.target_mask], atol=1e-3)


def test_an_absolute_flow_space_can_be_anchored(stats_path):
    path, _ = stats_path
    plain = StateFlowSpace(SPEC, path, normalization="std", clip=4.0)
    anchored = StateFlowSpace(SPEC, path, normalization="std", clip=4.0, anchored=True)
    torch.manual_seed(0)
    raw = torch.randn(2, 4, SPEC.dim)
    raw[..., plain.flag_mask] = (raw[..., plain.flag_mask] > 0).float()

    z, anchor = anchored.encode_clip(raw)
    # An anchor changes what a state token carries, never what the stream flow-matches.
    assert torch.equal(z, plain.encode_clip(raw)[0])
    # The anchor is the previous frame under the same absolute map as the target.
    assert torch.equal(anchor[:, 1:], plain.encode(raw[:, :-1]))
    # Frame 0's previous frame is itself, and the absolute target *is* that frame, so anchoring
    # it would hand the head its answer. It gets the masked anchor instead.
    assert torch.all(anchor[:, 0] == 0.0)


def test_relative_flow_space_matches_the_physical_world_model(stats_path):
    # The step and the anchor are the world model's `flow_target=delta` encoding: every column
    # z-scored, flags included, and nothing clipped.
    path, _ = stats_path
    flow = StateFlowSpace(SPEC, path, relative=True, anchored=True)
    normalizer = StateNormalizer(SPEC.dim)
    normalizer.load_stats(path, SPEC.field_names)
    raw = torch.randn(2, 4, SPEC.dim) * 1e4
    flags = flow.flag_mask
    raw[..., flags] = (raw[..., flags] > 0).float()

    z, anchor = flow.encode_clip(raw)
    assert torch.allclose(z[:, 1:], normalizer.normalize_delta(raw[:, 1:] - raw[:, :-1]))
    assert torch.allclose(anchor[:, 1:], normalizer.normalize_abs(raw[:, :-1]))
    assert z.abs().max() > flow.clip
    # Stepping back onto the previous frame and projecting snaps the flag to a real value.
    stepped = flow.project(flow.decode(z[:, 1:], raw[:, :-1]))
    targets = flags & flow.target_mask
    assert torch.equal(stepped[..., targets], raw[:, 1:, targets])


def test_state_head_scatters_into_the_right_columns():
    # Each entity's head must land on that entity's columns, or a field silently swaps places.
    head = StateHead(dim=8, spec=SPEC, n_players=4)
    columns = torch.cat([head.env_columns, head.car_columns]).sort().values
    assert torch.equal(columns, torch.arange(SPEC.dim))
    assert sum(head.env_widths) == head.env_columns.numel()

    out = head(torch.randn(2, 3, 6, 8), torch.randn(2, 3, 1, 8))
    assert out.shape == (2, 3, SPEC.dim)
    # Zero-initialized: the stream predicts no velocity until it learns one.
    head.zero_init()
    out = head(torch.randn(2, 3, 6, 8), torch.randn(2, 3, 1, 8))
    assert torch.equal(out, torch.zeros_like(out))
