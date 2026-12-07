"""The Rocket League path is byte-identical across the state-schema generalisation (ViZDoom).

Golden values were captured from the code BEFORE the schema existed with

    RL_GOLDEN_WRITE=1 pytest packages/dual_stream/tests/test_rl_path_unchanged.py

and are compared exactly (torch.equal / identical lists) afterwards: the spec layout, parse() of a
real RL physics stream, the PWM's losses and rollout, the renderer's and the DSWM's forward passes
and rollouts, all at tiny sizes, fixed seeds and fixed weights (the golden state dicts are loaded
strictly, so a renamed or reshaped parameter fails too).
"""

import hashlib
import json
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from data.actions import ActionConfig, ActionTensors
from data.batch import Batch
from data.physical_states import PhysicalStateSpec
from physical_world_model.physical_state_stats import save_final

GOLDEN = Path(__file__).parent / "golden" / "rl_path.pt"
WRITE = os.environ.get("RL_GOLDEN_WRITE") == "1"
RL_PHYSICS = (
    Path(os.environ.get("DATA_ROOT", "data"))
    / "role_multi_260605_576p_20fps_physics_test_label_v4/dataset_0b.tar"
)
EXCLUDES = [(), ("cars.is_local",), ("cars.player_id", "cars.is_local")]


def _store():
    if WRITE:
        return {}
    if not GOLDEN.exists():
        pytest.skip("no golden file")
    return torch.load(GOLDEN, weights_only=False)


_GOLD = None


def gold():
    global _GOLD
    if _GOLD is None:
        _GOLD = _store()
    return _GOLD


def check(key, value):
    if WRITE:
        gold()[key] = value
        GOLDEN.parent.mkdir(exist_ok=True)
        torch.save(gold(), GOLDEN)
        return
    ref = gold()[key]
    if isinstance(value, torch.Tensor):
        assert value.dtype == ref.dtype and value.shape == ref.shape, key
        assert torch.equal(value.nan_to_num(123.0), ref.nan_to_num(123.0)), key
    elif isinstance(value, dict) and value and isinstance(next(iter(value.values())), torch.Tensor):
        assert value.keys() == ref.keys(), key
        for k in value:
            assert torch.equal(value[k], ref[k]), f"{key}.{k}"
    else:
        assert value == ref, key


def weights(key, model):
    """Fresh init on write; the golden weights loaded strictly afterwards."""
    if WRITE:
        gold()[key] = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        model.load_state_dict(gold()[key], strict=True)


def stats_file(tmp_path, spec):
    g = torch.Generator().manual_seed(7)
    dim = spec.dim
    mean = torch.randn(dim, generator=g)
    std = torch.rand(dim, generator=g) + 0.5
    dmean = torch.randn(dim, generator=g) * 0.1
    dstd = torch.rand(dim, generator=g) * 0.2 + 0.05
    stats = {
        "mean": mean, "std": std, "min": mean - 3 * std, "max": mean + 3 * std,
        "delta_mean": dmean, "delta_std": dstd,
        "delta_min": (dmean - 3 * dstd).clamp_max(-0.01),
        "delta_max": (dmean + 3 * dstd).clamp_min(0.01),
    }  # fmt: skip
    path = tmp_path / "stats.safetensors"
    save_final(stats, path, {"field_names": json.dumps(spec.field_names)})
    return str(path)


# --- spec -----------------------------------------------------------------------------------


@pytest.mark.parametrize("exclude", EXCLUDES)
def test_spec_layout(exclude):
    spec = PhysicalStateSpec(exclude)
    check(f"spec{exclude}", {
        "field_names": spec.field_names,
        "dim": spec.dim,
        "flags": spec.flag_indices(),
        "quats": spec.quaternion_index_groups(),
        "entities": spec.entity_index_groups(),
    })  # fmt: skip


@pytest.mark.skipif(not RL_PHYSICS.exists(), reason="RL corpus not mounted")
def test_parse_real_stream():
    import tarfile

    with tarfile.open(RL_PHYSICS) as tar:
        member = next(m for m in tar if m.name.endswith(".physics.jsonl"))
        lines = tar.extractfile(member).read().splitlines()[:3000]
    for exclude in EXCLUDES:
        states, replay = PhysicalStateSpec(exclude).parse_with_replay(lines)
        digest = hashlib.sha256(states.numpy().tobytes() + replay.numpy().tobytes()).hexdigest()
        check(f"parse{exclude}", (tuple(states.shape), digest))


# --- PWM ------------------------------------------------------------------------------------


def _pwm_batch(t=8, seed=0):
    loaded = PhysicalStateSpec(("cars.is_local",))
    g = torch.Generator().manual_seed(seed)
    match = torch.randn((2, t, loaded.dim), generator=g)
    for group in loaded.quaternion_index_groups():
        match[..., group] = F.normalize(match[..., group] + 1.0, dim=-1)
    for i in loaded.flag_indices():
        match[..., i] = (match[..., i] > 0).float()
    pid_cols = [loaded.field_names.index(f"cars.{i}.player_id") for i in range(4)]
    team_cols = [loaded.field_names.index(f"cars.{i}.team") for i in range(4)]
    players = [
        [(20.0, 0), (30.0, 0), (10.0, 1), (40.0, 1)],
        [(5.0, 0), (8.0, 0), (6.0, 1), (7.0, 1)],
    ]
    for group in range(2):
        for slot, (pid, team) in enumerate(players[group]):
            match[group, :, pid_cols[slot]] = pid
            match[group, :, team_cols[slot]] = float(team)
    kp = torch.randint(0, 2, (2 * 4, t, 19), dtype=torch.int32, generator=g)
    actions = ActionTensors(
        ActionConfig(valid_keys=[f"K{i}" for i in range(19)], source_fps=20, target_fps=20),
        batch_size=8,
    )
    actions.key_presses = kp
    actions.mouse_movements = torch.zeros((8, t, 2))
    return Batch(physical_states=match, actions=actions)


@pytest.mark.parametrize(
    "arm",
    [
        {"teacher_forced": True, "flow_target": "delta", "ego_actions_only": True},
        {"teacher_forced": False, "flow_target": "abs"},
    ],
)
def test_pwm(tmp_path, arm):
    from physical_world_model.model import AdaLNZero, PhysicalWorldModel, PhysicalWorldModelConfig

    key = "pwm" + "_".join(f"{k}{v}" for k, v in arm.items())
    torch.manual_seed(7)
    cfg = PhysicalWorldModelConfig(
        hidden_dim=32, n_head=2, n_kv_heads=1, n_layers=2, clip_length=8, context_length=7,
        stats_path=stats_file(tmp_path, PhysicalStateSpec()), **arm,
    )  # fmt: skip
    model = PhysicalWorldModel(cfg)
    g = torch.Generator().manual_seed(1)
    for module in model.modules():
        if isinstance(module, AdaLNZero):
            module.projection.weight.data.normal_(0, 0.05, generator=g)
    weights(key, model)
    torch.manual_seed(3)
    losses = model(_pwm_batch())
    check(
        key + "/losses", {k: v.detach() for k, v in losses.items() if isinstance(v, torch.Tensor)}
    )
    model.eval()
    torch.manual_seed(9)
    check(key + "/rollout", model.rollout(_pwm_batch(t=10), n_context=3))


# --- renderer -------------------------------------------------------------------------------

RENDERER_ARMS = {
    "no_rope": {"state_position_rope": False},
    "ego_ball_rope": {
        "state_position_rope": True,
        "state_position_rope_ego_only": True,
        "state_position_rope_ball": True,
    },
    "all_rope_maps": {"state_position_rope": True, "maps": ("a", "b", "c")},
}


@pytest.mark.parametrize("arm", RENDERER_ARMS)
def test_renderer(tmp_path, arm):
    from neural_renderer.video_model import VideoNeuralRendererConfig, VideoRendererBackbone

    over = RENDERER_ARMS[arm]
    spec = PhysicalStateSpec(("cars.player_id", "cars.is_local"))
    torch.manual_seed(0)
    cfg = VideoNeuralRendererConfig(
        hidden_dim=32, n_head=2, n_layers=3, time_attention_every=2, fps=20, n_sampling_steps=4,
        stats_path=stats_file(tmp_path, PhysicalStateSpec()), **over,
    )  # fmt: skip
    bb = VideoRendererBackbone(
        cfg, latent_dim=8, latent_height=3, latent_width=4, temporal_downsampling=2
    )
    torch.manual_seed(1)
    for p in bb.parameters():
        p.data.normal_(0, 0.05)
    weights(f"renderer_{arm}", bb)
    g = torch.Generator().manual_seed(0)
    z = torch.randn(2, 4, bb.n_tokens, 8, generator=g)
    state = torch.randn(2, 8, spec.dim, generator=g) * 500
    slot = torch.tensor([1, 3])
    tau = torch.rand(2, 4, generator=g)
    map_id = torch.tensor([0, 2]) if "maps" in over else None
    out = bb(z, state, slot, tau, map_id=map_id)
    check(f"renderer_{arm}/forward", out.detach())
    torch.manual_seed(5)
    check(f"renderer_{arm}/loss", bb.flow_matching_loss(z, state, slot, map_id=map_id).detach())


# --- DSWM -----------------------------------------------------------------------------------

DSWM_ARMS = {
    "abs": {},
    "rel_rope_maps": {
        "state_representation": "relative", "state_anchor": True,
        "state_anchor_position_rope": True, "maps": ("a", "b", "c"),
    },
    "abs_anchor_bounded": {"state_anchor": True, "normalization": "bounded"},
}  # fmt: skip


@pytest.mark.parametrize("arm", DSWM_ARMS)
def test_dswm(tmp_path, arm):
    from dual_stream.model import DualStreamBackbone, DualStreamConfig

    over = DSWM_ARMS[arm]
    spec = PhysicalStateSpec(("cars.player_id", "cars.is_local"))
    torch.manual_seed(0)
    cfg = DualStreamConfig(
        hidden_dim=32, n_head=2, n_layers=3, time_attention_every=2, fps=20, state_hidden_dim=16,
        n_sampling_steps=4, stats_path=stats_file(tmp_path, PhysicalStateSpec()), **over,
    )  # fmt: skip
    bb = DualStreamBackbone(cfg, latent_dim=8, latent_height=3, latent_width=4)
    torch.manual_seed(1)
    for p in bb.parameters():
        p.data.normal_(0, 0.05)
    weights(f"dswm_{arm}", bb)
    g = torch.Generator().manual_seed(0)
    z = torch.randn(2, 6, bb.n_tokens, 8, generator=g)
    raw = torch.randn(2, 6, spec.dim, generator=g)
    loc = [i for i, n in enumerate(spec.field_names) if ".location." in n]
    raw[..., loc] *= 1000.0
    for group in spec.quaternion_index_groups():
        raw[..., group] = F.normalize(raw[..., group], dim=-1)
    for i in spec.flag_indices():
        raw[..., i] = (raw[..., i] > 0).float()
    slot = torch.tensor([1, 3])
    map_id = torch.tensor([0, 2]) if "maps" in over else None
    torch.manual_seed(5)
    losses, _ = bb.flow_matching_loss(z, raw, slot, map_id=map_id)
    check(
        f"dswm_{arm}/losses",
        {k: v.detach() for k, v in losses.items() if isinstance(v, torch.Tensor)},
    )
    torch.manual_seed(6)
    with torch.no_grad():
        z_out, s_out = bb.sample_streaming(
            slot, z, raw, n_context=2, teacher_video=False, teacher_state=False, n_steps=3,
            schedule_type="linear", map_id=map_id,
        )  # fmt: skip
    check(f"dswm_{arm}/rollout_video", z_out)
    check(f"dswm_{arm}/rollout_state", s_out)
