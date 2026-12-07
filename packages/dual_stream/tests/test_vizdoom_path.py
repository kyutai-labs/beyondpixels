"""The ViZDoom path: the vizdoom_v1 state schema, its loaders and tiny forward passes of the three
world models' state-reading parts (transition model, renderer, DSWM) on real Doom states.

The schema / parse / model tests read a committed 160-frame fixture of one generated episode
(packages/data/tests/fixtures). The loader tests read a packed smoke dataset when it exists
(VIZDOOM_SMOKE, default the generator smoke test's output) and are skipped otherwise.
"""

import gzip
import json
import os
from pathlib import Path

import pytest
import torch

from data.actions import ActionConfig, ActionTensors
from data.batch import Batch
from data.physical_states import PhysicalStateSpec
from physical_world_model.physical_state_stats import StatsAccumulator, save_final

FIXTURES = Path(__file__).resolve().parents[2] / "data" / "tests" / "fixtures"
PHYSICS = FIXTURES / "vizdoom_v1_160.physics.jsonl.gz"
ACTIONS = FIXTURES / "vizdoom_v1_160.jsonl"
SMOKE = Path(os.environ.get("VIZDOOM_SMOKE", "vizdoom_smoke_train"))
VALID_KEYS = [
    "MOVE_FORWARD", "MOVE_BACKWARD", "MOVE_RIGHT", "MOVE_LEFT", "TURN_LEFT", "TURN_RIGHT",
    "ATTACK", "SPEED", "USE", "SELECT_NEXT_WEAPON", "SELECT_PREV_WEAPON",
]  # fmt: skip
MAPS = ("map01", "map02", "map04", "map05", "map06", "map07", "map08", "map09", "map10", "map13",
        "map14", "map15", "map17", "map25")  # fmt: skip


def spec() -> PhysicalStateSpec:
    return PhysicalStateSpec(schema="vizdoom_v1")


def states() -> torch.Tensor:
    with gzip.open(PHYSICS, "rb") as f:
        return spec().parse(f.read().splitlines())


def key_presses() -> torch.Tensor:
    rows = [json.loads(line)["keys"] for line in ACTIONS.read_text().splitlines()]
    out = torch.zeros(len(rows), len(VALID_KEYS), dtype=torch.int32)
    for t, keys in enumerate(rows):
        for k in keys:
            out[t, VALID_KEYS.index(k)] = 1
    return out


@pytest.fixture
def stats_path(tmp_path) -> str:
    acc = StatsAccumulator(spec())
    acc.update(states())
    path = tmp_path / "vizdoom_stats.safetensors"
    save_final(acc.finalize(), path, {"field_names": json.dumps(spec().field_names)})
    return str(path)


# --- schema ---------------------------------------------------------------------------------


def test_layout():
    s = spec()
    groups = [name for name, _ in s.entity_index_groups()]
    assert groups == (
        ["game", "ego"]
        + [f"projectiles.{i}" for i in range(12)]
        + [f"items.{i}" for i in range(8)]
        + [f"players.{i}" for i in range(9)]
    )
    assert s.dim == 2 + 15 + 12 * 10 + 8 * 9 + 9 * 14  # 335
    assert s.quaternion_index_groups() == []
    assert len(s.unit_vector_index_groups()) == 9
    assert all(s.field_names[g[0]].endswith(".yaw.c") for g in s.unit_vector_index_groups())
    assert len(s.position_index_groups()) == 9 + 12 + 8
    flags = {s.field_names[i] for i in s.flag_indices()}
    assert "players.3.alive" in flags and "ego.weapon_5" in flags and "items.0.present" in flags
    assert "players.3.location.x" not in flags and "ego.health" not in flags
    # The player group comes last: the models index env tokens first, then the player slots.
    assert s.field_names[-1].startswith("players.8.")


def test_parse_fixture():
    x = states()
    assert x.shape == (160, spec().dim) and x.isfinite().all()
    s = spec()
    for group in s.unit_vector_index_groups():
        norms = x[:, group].norm(dim=-1)
        present = x[:, s.field_names.index(s.field_names[group[0]].rsplit(".", 2)[0] + ".present")]
        assert torch.allclose(norms[present > 0.5], torch.ones(()), atol=1e-3)
    assert (x[:, s.field_names.index("players.0.present")] == 1).all()  # the ego slot
    assert s.ego_slot([]) == 0


def test_stats_pool_every_slot_group(stats_path):
    from physical_world_model.physical_state_stats import load_final

    stats, names = load_final(stats_path)
    for group, n in (("players", 9), ("projectiles", 12), ("items", 8)):
        cols = [names.index(f"{group}.{i}.location.x") for i in range(n)]
        assert torch.equal(stats["mean"][cols], stats["mean"][cols[:1]].expand(n))


# --- models on real states ------------------------------------------------------------------


def test_transition_model(stats_path):
    from physical_world_model.model import PhysicalWorldModel, PhysicalWorldModelConfig

    torch.manual_seed(0)
    cfg = PhysicalWorldModelConfig(
        state_schema="vizdoom_v1", n_players=9, action_dim=11, exclude_physical_states=(),
        hidden_dim=32, n_head=2, n_kv_heads=1, n_layers=2, clip_length=8, context_length=7,
        stats_path=stats_path, teacher_forced=True, flow_target="delta", ego_actions_only=True,
    )  # fmt: skip
    model = PhysicalWorldModel(cfg)
    assert [g for g, _ in model.env_groups] == ["game", "ego", "projectiles", "items"]
    assert model.player_dim == 14 and model.position_groups == []
    assert len(model.unit_groups) == 9
    x = states()
    kp = key_presses()
    batch_states = torch.stack([x[0:8], x[40:48]])
    actions = ActionTensors(ActionConfig(valid_keys=VALID_KEYS, source_fps=20, target_fps=20), 2)
    actions.key_presses = torch.stack([kp[0:8], kp[40:48]])
    actions.mouse_movements = torch.zeros(2, 8, 2)
    losses = model(Batch(physical_states=batch_states, actions=actions))
    assert losses["loss_total"].isfinite()
    losses["loss_total"].backward()
    # The ego (slot 0) is the one conditioned slot, and only it carries actions.
    assert model._ego_conditioned.tolist() == [[True] + [False] * 8] * 2
    model.eval()
    long_states = x[None, :12].repeat(2, 1, 1)
    actions.key_presses = kp[None, :12].repeat(2, 1, 1)
    actions.mouse_movements = torch.zeros(2, 12, 2)
    gen = model.rollout(Batch(physical_states=long_states, actions=actions), n_context=4)
    assert gen.shape == long_states.shape and gen.isfinite().all()
    flags = gen[:, 4:][..., model.flag_mask]
    assert ((flags == 0) | (flags == 1)).all()
    for group in model.unit_groups:
        norm = gen[:, 4:, group].norm(dim=-1)
        assert torch.allclose(norm, torch.ones_like(norm), atol=1e-4)


@pytest.mark.parametrize(
    "rope",
    [
        {},
        {"state_position_rope": True, "state_position_rope_ego_only": True},
        {"state_position_rope": True},
    ],
)
def test_renderer_backbone(stats_path, rope):
    from neural_renderer.video_model import VideoNeuralRendererConfig, VideoRendererBackbone

    torch.manual_seed(0)
    cfg = VideoNeuralRendererConfig(
        state_schema="vizdoom_v1", n_players=9, exclude_physical_states=(), maps=MAPS,
        hidden_dim=48, n_head=2, n_layers=2, time_attention_every=2, fps=20,
        stats_path=stats_path, **rope,
    )  # fmt: skip
    bb = VideoRendererBackbone(
        cfg, latent_dim=8, latent_height=9, latent_width=12, temporal_downsampling=2
    )
    tok = bb.state_tokenizer
    assert tok.n_env == 2 + 12 + 8 and tok.n_entities == tok.n_env + 9 + 1
    for p in bb.parameters():
        p.data.normal_(0, 0.05)
    x = states()[None, :8].repeat(2, 1, 1)
    z = torch.randn(2, 4, bb.n_tokens, 8)
    slot = torch.zeros(2, dtype=torch.long)
    map_id = torch.tensor([3, 13])
    out = bb(z, x, slot, torch.rand(2, 4), map_id=map_id)
    assert out.shape == z.shape and out.isfinite().all()
    loss = bb.flow_matching_loss(z, x, slot, map_id=map_id)
    loss.backward()
    if rope.get("state_position_rope"):
        pos = tok.positions(x, slot=slot)
        assert pos.shape == (2, 8, tok.n_entities, 3)
        if rope.get("state_position_rope_ego_only"):
            nonzero = pos.abs().sum((0, 1, 3)) > 0
            assert nonzero.nonzero().flatten().tolist() == [tok.n_env]  # the ego alone


@pytest.mark.parametrize("representation", ["absolute", "relative"])
def test_dswm_backbone(stats_path, representation):
    from dual_stream.model import DualStreamBackbone, DualStreamConfig

    torch.manual_seed(0)
    relative = representation == "relative"
    cfg = DualStreamConfig(
        state_schema="vizdoom_v1", n_players=9, exclude_physical_states=(), maps=MAPS,
        hidden_dim=48, n_head=2, n_layers=2, time_attention_every=2, fps=20, state_hidden_dim=16,
        n_sampling_steps=3, stats_path=stats_path, normalization="std",
        state_representation=representation, state_anchor=relative,
        state_anchor_position_rope=relative,
    )  # fmt: skip
    bb = DualStreamBackbone(cfg, latent_dim=8, latent_height=9, latent_width=12)
    x = states()[None, :6].repeat(2, 1, 1)
    z = torch.randn(2, 6, bb.n_tokens, 8)
    slot = torch.zeros(2, dtype=torch.long)
    map_id = torch.tensor([0, 5])
    losses, _ = bb.flow_matching_loss(z, x, slot, map_id=map_id)
    assert losses["loss_total"].isfinite()
    losses["loss_total"].backward()
    assert set(bb.state_flow.family_columns) == {
        "position",
        "velocity",
        "orientation",
        "game_clock",
    }
    with torch.no_grad():
        z_out, s_out = bb.sample_streaming(
            slot, z, x, n_context=2, teacher_video=False, teacher_state=False, n_steps=2,
            schedule_type="linear", map_id=map_id,
        )  # fmt: skip
    assert z_out.shape == z.shape and s_out.shape == x.shape and s_out.isfinite().all()
    for group in bb.state_flow.unit_groups:
        norm = s_out[:, 2:, group].norm(dim=-1)
        assert torch.allclose(norm, torch.ones_like(norm), atol=1e-4)


def test_state_errors_score_present_players_only():
    from training.validation.state_metrics import raw_state_errors

    s = spec()
    x = states()[None, :5]
    y = x.clone()
    absent = [i for i in range(1, 9) if x[0, 0, s.field_names.index(f"players.{i}.present")] < 0.5]
    for i in absent:  # moving an absent slot's padding must not count
        y[..., s.field_names.index(f"players.{i}.location.x")] += 1000.0
    m = raw_state_errors(y, x, s.field_names, {}, [], 9, torch.zeros(1, dtype=torch.long),
                         player_group="players")  # fmt: skip
    assert float(m["position_error_others"]) == 0.0 and "position_error_ball" not in m


# --- loaders on the packed smoke dataset ----------------------------------------------------

needs_smoke = pytest.mark.skipif(not (SMOKE / "index.json").exists(), reason="no packed smoke data")


def _loader(modalities, num_frames, target_fps=20, **kw):
    from data.unified_dataset import create_unified_dataloader

    return create_unified_dataloader(
        index_path=SMOKE / "index.json", modalities=modalities, num_frames=num_frames,
        target_fps=target_fps, valid_keys=VALID_KEYS, maps=MAPS, batch_size=2, num_workers=0,
        state_schema="vizdoom_v1", nominal_fps=20, max_concurrent_threads=1, **kw,
    )  # fmt: skip


@needs_smoke
def test_loader_renderer_modalities():
    batch, meta = next(iter(_loader(["video", "states"], 16, exclude_physical_states=())))
    assert batch.video.shape[:2] == (2, 16) and tuple(batch.video.shape[-2:]) == (240, 320)
    assert batch.physical_states.shape == (2, 16, spec().dim)
    assert batch.slot.tolist() == [0, 0] and (batch.map_id >= 0).all()


@needs_smoke
def test_loader_vwm_modalities():
    # The VWM: video + actions pooled to the 10-per-20-frames latent rate.
    batch, _ = next(iter(_loader(["video", "actions"], 16, action_target_fps=10)))
    assert batch.actions.key_presses.shape == (2, 8, 11)


@needs_smoke
def test_loader_transition_modalities():
    # The transition model: per-match (here: per-episode) states + the ego's actions.
    batch, meta = next(iter(_loader(["states", "actions"], 40, exclude_physical_states=())))
    assert batch.physical_states.shape == (2, 40, spec().dim)
    assert batch.actions.key_presses.shape == (2, 40, 11)


@needs_smoke
def test_loader_reads_the_nominal_clock():
    # 17.5 fps read as 20: target_fps 20 takes every frame, the paper transition model's 10
    # every other one, and the actions OR-pool over the pair.
    s = spec()
    t = s.field_names.index("game.time")
    for fps, step in ((20, 1), (10, 2)):
        loader = _loader(["states", "actions"], 12, target_fps=fps, exclude_physical_states=())
        batch, _ = next(iter(loader))
        dt = batch.physical_states[:, 1:, t] - batch.physical_states[:, :-1, t]
        assert torch.allclose(dt, torch.full_like(dt, step / 17.5), atol=2e-4)


@needs_smoke
def test_dswm_clip_loader():
    from dual_stream.data import create_clip_dataloader

    loader = create_clip_dataloader(
        index_path=SMOKE / "index.json", batch_size=2, seed=0, clip_length=16,
        clips_per_recording=4, exclude_physical_states=(), action_keys=VALID_KEYS, target_fps=20,
        maps=MAPS, num_workers=0, shuffle_buffer_size=2, max_concurrent_threads=1,
        state_schema="vizdoom_v1", nominal_fps=20,
    )  # fmt: skip
    batch = next(iter(loader))
    assert batch.video.shape[:2] == (2, 16) and batch.actions.key_presses.shape == (2, 16, 11)
    assert batch.slot.tolist() == [0, 0]
