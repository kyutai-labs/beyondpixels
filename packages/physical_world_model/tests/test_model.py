import json

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from data.actions import ActionConfig, ActionTensors
from data.batch import Batch
from data.physical_states import PhysicalStateSpec
from physical_world_model.model import (
    AdaLNZero,
    PhysicalWorldModel,
    PhysicalWorldModelConfig,
    project_to_arena,
    teacher_forcing_mask,
)
from physical_world_model.physical_state_stats import save_final

FULL_SPEC = PhysicalStateSpec()
# (player_id, team) per match, teams interleaved in pid order so action routing is non-trivial.
# Canonical slot order is (team, player_id); perspectives (rows) are ascending player_id.
GROUP_PLAYERS = [
    [(10.0, 1), (20.0, 0), (30.0, 0), (40.0, 1)],  # slots: pids [20, 30, 10, 40]
    [(5.0, 0), (6.0, 1), (7.0, 1), (8.0, 0)],  # slots: pids [5, 8, 6, 7]
]


def slot_pids(players: list[tuple[float, int]]) -> list[float]:
    return [pid for pid, _ in sorted(players, key=lambda x: (x[1], x[0]))]


def tiny_config(**overrides) -> PhysicalWorldModelConfig:
    defaults = {
        "hidden_dim": 32,
        "n_head": 2,
        "n_kv_heads": 1,
        "n_layers": 2,
        "clip_length": 8,
        "context_length": 7,
    }
    return PhysicalWorldModelConfig(**{**defaults, **overrides})


def write_stats(tmp_path, zero_range_dim: int | None = None, zero_std_dim: int | None = None):
    """A synthetic full-layout stats file with plausible values."""
    g = torch.Generator().manual_seed(7)
    dim = FULL_SPEC.dim
    mean = torch.randn(dim, generator=g)
    std = torch.rand(dim, generator=g) + 0.5
    low = mean - 3 * std
    high = mean + 3 * std
    dmean = torch.randn(dim, generator=g) * 0.1
    dstd = torch.rand(dim, generator=g) * 0.2 + 0.05
    stats = {
        "mean": mean, "std": std, "min": low, "max": high,
        "delta_mean": dmean, "delta_std": dstd,
        "delta_min": (dmean - 3 * dstd).clamp_max(-0.01),
        "delta_max": (dmean + 3 * dstd).clamp_min(0.01),
    }  # fmt: skip
    for d, keys in ((zero_range_dim, ("min", "max")), (zero_std_dim, ("std", "delta_std"))):
        if d is not None:
            for key in keys:
                stats[key][d] = 0.5 if "std" not in key else 0.0
    path = tmp_path / "stats.safetensors"
    save_final(stats, path, {"field_names": json.dumps(FULL_SPEC.field_names)})
    return path


def make_actions(key_presses: torch.Tensor) -> ActionTensors:
    """(G, P, T, K) key presses -> the loader's ActionTensors: perspectives stacked into the
    leading dim (G * P, T, K), ascending player_id per match."""
    g, players, t, k = key_presses.shape
    actions = ActionTensors(
        ActionConfig(valid_keys=[f"K{i}" for i in range(k)], source_fps=20, target_fps=20),
        batch_size=g * players,
    )
    actions.key_presses = key_presses.reshape(g * players, t, k)
    actions.mouse_movements = torch.zeros((g * players, t, 2))
    return actions


def make_batch(
    t: int = 8, n_groups: int = 2, seed: int = 0, nan_rows: dict[int, list[int]] | None = None
) -> Batch:
    """A batch as the loader emits it: one canonically-ordered state row per match, plus the
    4 perspectives' key presses in ascending player_id order."""
    loaded = PhysicalStateSpec(("cars.is_local",))
    g = torch.Generator().manual_seed(seed)
    match = torch.randn((n_groups, t, loaded.dim), generator=g)
    for group in loaded.quaternion_index_groups():
        match[..., group] = F.normalize(match[..., group] + 1.0, dim=-1)
    for i in loaded.flag_indices():
        match[..., i] = (match[..., i] > 0).float()

    pid_cols = [loaded.field_names.index(f"cars.{i}.player_id") for i in range(4)]
    team_cols = [loaded.field_names.index(f"cars.{i}.team") for i in range(4)]
    for group in range(n_groups):
        players = sorted(GROUP_PLAYERS[group % len(GROUP_PLAYERS)], key=lambda x: (x[1], x[0]))
        for slot, (pid, team) in enumerate(players):
            match[group, :, pid_cols[slot]] = pid
            match[group, :, team_cols[slot]] = float(team)

    states = match.clone()
    for row, frames in (nan_rows or {}).items():
        states[row, frames] = float("nan")

    key_presses = torch.randint(0, 2, (n_groups, 4, t, 19), dtype=torch.int32, generator=g)
    # Make every perspective's action stream identifiable: constant value = 4 * group + persp
    tags = 4 * torch.arange(n_groups, dtype=torch.int32)[:, None] + torch.arange(4, dtype=torch.int32)  # fmt: skip
    key_presses[..., 0] = tags[..., None]

    return Batch(physical_states=states, actions=make_actions(key_presses))


def unzero_adaln(model: torch.nn.Module, seed: int = 1):
    """Zero-init makes every gated branch a no-op; give the gates weight so tests see effects."""
    g = torch.Generator().manual_seed(seed)
    for module in model.modules():
        if isinstance(module, AdaLNZero):
            module.projection.weight.data.normal_(0, 0.05, generator=g)


def trunk_tokens(
    model: PhysicalWorldModel, batch: Batch, conditioned: torch.Tensor | None = None
) -> torch.Tensor:
    """Deterministic trunk pass on the clean states (tau = 1): the probe the structural
    tests use, since forward() samples tau and noise."""
    raw, valid, actions = model.prepare_batch(batch)
    z1 = model._model_input(raw, valid)
    tau = torch.ones(z1.shape[0], z1.shape[1])
    if conditioned is None:
        conditioned = torch.ones(z1.shape[0], model.config.n_players, dtype=torch.bool)
    with torch.no_grad():
        tokens, _ = model.trunk(z1, model.shift_actions(actions), tau, conditioned=conditioned)
    return tokens


# --- batch plumbing -----------------------------------------------------------------------


def test_route_actions_matches_pid_map():
    model = PhysicalWorldModel(tiny_config())
    batch = make_batch()
    raw, valid, actions = model.prepare_batch(batch)

    n_groups = batch.physical_states.shape[0]
    assert raw.shape[0] == valid.shape[0] == actions.shape[0] == n_groups
    for group in range(n_groups):
        players = GROUP_PLAYERS[group % len(GROUP_PLAYERS)]
        ascending_pids = sorted(pid for pid, _ in players)
        for slot, pid in enumerate(slot_pids(players)):
            source = group * 4 + ascending_pids.index(pid)
            # Actions were tagged with 4 * group + perspective in key 0
            assert (actions[group, :, slot, 0] == source).all(), (group, slot)


def test_prepare_batch_reads_pids_at_first_valid_frame():
    model = PhysicalWorldModel(tiny_config())
    batch = make_batch(nan_rows={0: [0, 1]})  # match 0's first two frames NaN
    _raw, valid, actions = model.prepare_batch(batch)
    _, _, clean_actions = model.prepare_batch(make_batch())

    assert not valid[0, :2].any() and valid[0, 2:].all()
    torch.testing.assert_close(actions, clean_actions)


def test_prepare_batch_masks_fully_nan_row():
    model = PhysicalWorldModel(tiny_config())
    batch = make_batch(nan_rows={0: list(range(8))})  # match 0 fully NaN
    _raw, valid, _actions = model.prepare_batch(batch)

    assert not valid[0].any()
    assert valid[1].all()  # match 1 untouched
    losses = model(batch)
    assert losses["loss_total"].isfinite()


def test_dims_token_layout_and_families():
    model = PhysicalWorldModel(tiny_config())
    assert (model.game_dim, model.ball_dim, model.player_dim) == (4, 13, 25)
    assert model.state_dim == 4 + 13 + 4 * 25
    assert model.head.out_features == model.game_dim + model.ball_dim + model.player_dim
    names = model.model_spec.field_names
    families = model.detail_families

    # ball (3) + 4 cars x 3 for vectors; ball quat (4) + 4 car quats
    assert len(families["position"]) == 15
    assert len(families["velocity"]) == 15
    assert len(families["orientation"]) == 20
    assert len(families["angular_velocity"]) == 15
    assert [names[i] for i in families["game_clock"]] == ["game.time_remaining"]
    assert len(families["boost"]) == 4


# --- normalization ------------------------------------------------------------------------


def test_normalizer_z_scores_every_column(tmp_path):
    stats_path = write_stats(tmp_path, zero_range_dim=6, zero_std_dim=7)
    model = PhysicalWorldModel(tiny_config(stats_path=str(stats_path)))
    norm = model.normalizer

    g = torch.Generator().manual_seed(11)
    x = norm.min_abs + torch.rand(4, model.state_dim, generator=g) * (norm.max_abs - norm.min_abs)
    z = norm.normalize_abs(x)
    assert z.isfinite().all()  # the zero-std dim is guarded by MIN_SCALE
    torch.testing.assert_close(norm.denormalize_abs(z), x, atol=1e-5, rtol=1e-5)
    # Flags are NOT exempt: their columns are z-scored like any other.
    flags = model.flag_mask
    assert not torch.allclose(z[:, flags], x[:, flags])


# --- training loss ------------------------------------------------------------------------


def test_forward_losses_and_slot_decomposition(tmp_path):
    torch.manual_seed(0)
    model = PhysicalWorldModel(tiny_config(stats_path=str(write_stats(tmp_path))))
    unzero_adaln(model)
    losses = model(make_batch())

    assert losses["loss_total"].isfinite() and losses["loss_total"].requires_grad
    slots = torch.stack([losses[f"loss_game_ball_slot{i}"] for i in range(4)])
    torch.testing.assert_close(slots.mean(), losses["loss_game_ball"])
    # The ensemble (averaged prediction) can only beat or match the average per-slot loss.
    assert losses["loss_game_ball_ensemble"] <= losses["loss_game_ball"] + 1e-6
    assert 0.0 <= losses["accuracy_flags"] <= 1.0
    for family in ("position", "velocity", "orientation", "angular_velocity", "flags"):
        assert losses[f"loss_{family}"].isfinite()

    losses["loss_total"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(g.isfinite().all() for g in grads)


def test_all_nan_window_gives_zero_loss():
    torch.manual_seed(0)
    model = PhysicalWorldModel(tiny_config())
    batch = make_batch(n_groups=1, nan_rows={0: list(range(8))})
    losses = model(batch)
    assert losses["loss_total"] == 0.0


# --- structure: causality, window, slot identity, conditioning -----------------------------


def test_temporal_causality_and_same_frame_coupling():
    model = PhysicalWorldModel(tiny_config()).eval()
    unzero_adaln(model)
    t0 = 4
    loaded_fields = PhysicalStateSpec(("cars.is_local",)).field_names

    tokens_a = trunk_tokens(model, make_batch())

    # Perturbing car 0's state reaches the OTHER cars' tokens at t0 (same-frame attention)
    # and later, never earlier.
    perturbed = make_batch()
    perturbed.physical_states[:, t0, loaded_fields.index("cars.0.location.x")] += 5.0
    tokens_b = trunk_tokens(model, perturbed)
    assert torch.equal(tokens_a[:, :t0], tokens_b[:, :t0])
    assert not torch.allclose(tokens_a[:, t0, 1], tokens_b[:, t0, 1])
    assert not torch.allclose(tokens_a[:, t0 + 1 :], tokens_b[:, t0 + 1 :])


def test_context_length_bounds_information_flow():
    # With L layers of windowed attention, frame 0 can reach at most frame L * context.
    config = tiny_config(clip_length=16, context_length=2)
    model = PhysicalWorldModel(config).eval()
    unzero_adaln(model)
    horizon = config.context_length * config.n_layers

    tokens_a = trunk_tokens(model, make_batch(t=16))
    perturbed = make_batch(t=16)
    ball_x = PhysicalStateSpec(("cars.is_local",)).field_names.index("ball.location.x")
    perturbed.physical_states[:, 0, ball_x] += 5.0
    tokens_b = trunk_tokens(model, perturbed)

    assert not torch.allclose(tokens_a[:, 1 : horizon + 1], tokens_b[:, 1 : horizon + 1])
    torch.testing.assert_close(tokens_a[:, horizon + 1 :], tokens_b[:, horizon + 1 :])


def test_slot_rope_distinguishes_identical_cars():
    # Slots 0 and 1 (same team in GROUP_PLAYERS[0]) get identical modeled dims and identical
    # actions; only the slot rotary axis can tell them apart, and only through attention.
    batch = make_batch(n_groups=1)
    names = PhysicalStateSpec(("cars.is_local",)).field_names
    source = [i for i, name in enumerate(names) if name.startswith("cars.0.")]
    target = [i for i, name in enumerate(names) if name.startswith("cars.1.")]
    states = batch.physical_states
    states[..., target] = states[..., source]
    states[..., names.index("cars.1.player_id")] = 30.0  # dropped from the modeled dims
    # Slot 0 = pid 20 = perspective 1, slot 1 = pid 30 = perspective 2 (pid-ascending)
    batch.actions.key_presses[2] = batch.actions.key_presses[1]

    model = PhysicalWorldModel(tiny_config()).eval()
    tokens = trunk_tokens(model, batch)
    # At init every attention branch is gated shut, so identical inputs give identical tokens.
    assert torch.equal(tokens[:, :, 0], tokens[:, :, 1])
    unzero_adaln(model)
    tokens = trunk_tokens(model, batch)
    assert not torch.allclose(tokens[:, :, 0], tokens[:, :, 1])


def test_actions_condition_one_frame_in_the_past():
    model = PhysicalWorldModel(tiny_config()).eval()
    unzero_adaln(model)
    t0, slot = 4, 2
    everyone = torch.ones(1, 4, dtype=torch.bool)

    batch = make_batch(n_groups=1)
    raw, valid, actions = model.prepare_batch(batch)
    z1 = model._model_input(raw, valid)
    tau = torch.ones(1, raw.shape[1])
    with torch.no_grad():
        base, _ = model.trunk(z1, model.shift_actions(actions), tau, conditioned=everyone)
        flipped = actions.clone()
        flipped[:, t0, slot] = 1.0 - flipped[:, t0, slot]
        out, _ = model.trunk(z1, model.shift_actions(flipped), tau, conditioned=everyone)

    # a_{t0} conditions frame t0 + 1, not t0: the token sees the action that produced it.
    assert torch.equal(base[:, : t0 + 1], out[:, : t0 + 1])
    assert not torch.allclose(base[:, t0 + 1, slot], out[:, t0 + 1, slot])


def test_inference_conditions_the_ego_car_only():
    model = PhysicalWorldModel(tiny_config()).eval()
    unzero_adaln(model)
    batch = make_batch(n_groups=1)  # slots' pids [20, 30, 10, 40]: ego (pid 10) = slot 2
    model.prepare_batch(batch)
    assert model._ego_conditioned.tolist() == [[False, False, True, False]]

    base = trunk_tokens(model, batch, conditioned=model._ego_conditioned)
    flipped_other = make_batch(n_groups=1)
    flipped_other.actions.key_presses[1] = 1 - flipped_other.actions.key_presses[1]  # slot 0
    out = trunk_tokens(model, flipped_other, conditioned=model._ego_conditioned)
    torch.testing.assert_close(base, out)  # a hidden car's actions cannot matter

    flipped_ego = make_batch(n_groups=1)
    flipped_ego.actions.key_presses[0] = 1 - flipped_ego.actions.key_presses[0]  # pid 10 = slot 2
    out = trunk_tokens(model, flipped_ego, conditioned=model._ego_conditioned)
    assert not torch.allclose(base, out)


def test_action_dropout_is_per_frame_and_car():
    torch.manual_seed(3)
    model = PhysicalWorldModel(tiny_config(action_dropout=0.5)).train()
    batch = make_batch(n_groups=1, t=32)
    _raw, _valid, actions = model.prepare_batch(batch)
    shifted = model.shift_actions(actions)
    tau = torch.ones(1, 32)

    hidden = torch.zeros(1, 4, dtype=torch.bool)
    all_dropped = model._conditioning(shifted, tau, hidden).reshape(1, 32, 4, -1)
    cond = model._conditioning(shifted, tau, None).reshape(1, 32, 4, -1)
    dropped = (cond == all_dropped).all(-1)  # a dropped (frame, car) is exactly tau-only

    assert 0.2 < dropped.float().mean() < 0.8
    # Independent per frame AND per car: no car is dropped for the whole window, and some
    # frame drops one car but not another.
    assert not dropped.all(dim=1).any() and not (~dropped).all(dim=1).any()
    assert (dropped.float().std(dim=2) > 0).any()

    model.config = model.config.model_copy(update={"action_dropout": 1.0})
    a = model._conditioning(shifted, tau, None)
    torch.testing.assert_close(a, all_dropped.reshape(1, 32 * 4, -1))


def test_ego_actions_only_hides_the_other_cars_while_training():
    torch.manual_seed(3)
    model = PhysicalWorldModel(tiny_config(action_dropout=0.5, ego_actions_only=True)).train()
    batch = make_batch(n_groups=1, t=32)  # slots' pids [20, 30, 10, 40]: ego (pid 10) = slot 2
    _, _, actions = model.prepare_batch(batch)
    shifted = model.shift_actions(actions)
    tau = torch.ones(1, 32)

    hidden = torch.zeros(1, 4, dtype=torch.bool)
    all_dropped = model._conditioning(shifted, tau, hidden).reshape(1, 32, 4, -1)
    cond = model._conditioning(shifted, tau, None).reshape(1, 32, 4, -1)
    dropped = (cond == all_dropped).all(-1)

    assert dropped[:, :, [0, 1, 3]].all()  # the three other cars are never conditioned
    assert 0.2 < dropped[:, :, 2].float().mean() < 0.8  # the ego keeps its own dropout


# --- inference ----------------------------------------------------------------------------


def test_kv_cache_parity_with_sliding_window():
    # Windowed full-sequence attention must agree with the incremental cached pass whose
    # cache is rolled to context_length frames; clean context at tau = 1 on both paths.
    model = PhysicalWorldModel(tiny_config(clip_length=8, context_length=3)).eval()
    unzero_adaln(model)
    batch = make_batch(t=8)
    raw, valid, actions = model.prepare_batch(batch)
    z1 = model._model_input(raw, valid)
    shifted = model.shift_actions(actions)
    everyone = torch.ones(2, 4, dtype=torch.bool)
    ones = torch.ones(2, 8)

    with torch.no_grad():
        full, _ = model.trunk(z1, shifted, ones, conditioned=everyone)

        n_prefix = 3
        tokens, caches = model.trunk(
            z1[:, :n_prefix], shifted[:, :n_prefix], ones[:, :n_prefix],
            return_kv=True, conditioned=everyone,
        )  # fmt: skip
        torch.testing.assert_close(tokens, full[:, :n_prefix], atol=1e-4, rtol=1e-4)
        caches = model._roll_caches(caches)
        for step in range(n_prefix, 8):
            tokens, caches = model.trunk(
                z1[:, step : step + 1], shifted[:, step : step + 1], ones[:, step : step + 1],
                kv_caches=caches, return_kv=True, conditioned=everyone,
            )  # fmt: skip
            torch.testing.assert_close(tokens[:, 0], full[:, step], atol=1e-4, rtol=1e-4)
            caches = model._roll_caches(caches)


def test_rollout_invariants(tmp_path):
    stats_path = write_stats(tmp_path)
    model = PhysicalWorldModel(
        tiny_config(stats_path=str(stats_path), clip_length=8, context_length=3)
    ).eval()
    unzero_adaln(model)
    n_context, t = 3, 12  # t - n_context > context_length: exercises cache rolling

    batch = make_batch(t=t)
    torch.manual_seed(5)
    gen = model.rollout(batch, n_context=n_context)
    raw, _, _ = model.prepare_batch(batch)

    assert gen.shape == raw.shape and gen.dtype == torch.float32
    torch.testing.assert_close(gen[:, :n_context], torch.nan_to_num(raw)[:, :n_context])

    norm = model.normalizer
    generated = gen[:, n_context:]
    # Quats are re-projected to unit norm AFTER the clamp and scores are rounded, so the
    # stats bounds apply to the remaining continuous columns.
    checked = ~model.flag_mask
    for i in [i for group in model.quat_groups for i in group] + model.score_cols:
        checked[i] = False
    tol = 1e-5
    assert (generated[..., checked] >= norm.min_abs[checked] - tol).all()
    assert (generated[..., checked] <= norm.max_abs[checked] + tol).all()
    flags = generated[..., model.flag_mask]
    assert ((flags == 0.0) | (flags == 1.0)).all()
    scores = generated[..., model.score_cols]
    torch.testing.assert_close(scores, scores.round())
    for group in model.quat_groups:
        norms = generated[..., group].norm(dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-4, rtol=0)

    # The denoise is stochastic but seeded: the same seed reproduces the rollout.
    torch.manual_seed(5)
    gen2 = model.rollout(batch, n_context=n_context)
    torch.testing.assert_close(gen, gen2)


def test_cfg_and_noise_reinjection_options(tmp_path):
    stats_path = str(write_stats(tmp_path))
    config = tiny_config(stats_path=stats_path, cfg_scale=2.0, inference_noise_level=0.2)
    model = PhysicalWorldModel(config).eval()
    unzero_adaln(model)
    batch = make_batch(t=8)
    torch.manual_seed(2)
    gen = model.rollout(batch, n_context=3)
    assert gen.isfinite().all()

    # cfg_scale = 1 must not pay for the unconditioned pass; both paths stay finite and the
    # guided rollout really differs from the unguided one.
    plain = PhysicalWorldModel(tiny_config(stats_path=stats_path)).eval()
    plain.load_state_dict(model.state_dict())
    unzero_adaln(plain)
    torch.manual_seed(2)
    gen_plain = plain.rollout(batch, n_context=3)
    assert not torch.allclose(gen[:, 3:], gen_plain[:, 3:])


def test_goal_geometry_clamp():
    model = PhysicalWorldModel(tiny_config()).eval()
    names = model.model_spec.field_names
    vector = torch.zeros(1, model.state_dim)

    def set_position(entity, x, y, z):
        for component, value in zip("xyz", (x, y, z)):
            vector[0, names.index(f"{entity}.location.{component}")] = value

    set_position("ball", 3000.0, 5800.0, 100.0)  # beside the goal, inside the wall
    set_position("cars.0", 0.0, -5800.0, 100.0)  # inside the goal mouth
    set_position("cars.1", 2000.0, -5800.0, 100.0)
    set_position("cars.2", 0.0, 5800.0, 1000.0)  # above the goal

    frame = project_to_arena(
        vector, model.normalizer, model.flag_mask, model.quat_groups, model.position_groups
    )

    def y_of(entity):
        return frame[0, names.index(f"{entity}.location.y")].item()

    assert y_of("ball") == 5120.0
    assert y_of("cars.0") == -5800.0
    assert y_of("cars.1") == -5120.0
    assert y_of("cars.2") == 5120.0


def test_checkpoint_roundtrip(tmp_path):
    stats_path = write_stats(tmp_path)
    config = tiny_config(stats_path=str(stats_path))
    model = PhysicalWorldModel(config).eval()
    unzero_adaln(model)

    conf = OmegaConf.create(
        {
            "model": {
                "architecture": {
                    "_target_": "physical_world_model.model.PhysicalWorldModel",
                    "config": {
                        "_target_": "physical_world_model.model.PhysicalWorldModelConfig",
                        **config.model_dump(),
                    },
                }
            }
        }
    )
    OmegaConf.save(conf, tmp_path / PhysicalWorldModel.CONFIG_FILENAME)
    checkpoint_path = tmp_path / "checkpoint.pth"
    model.save_checkpoint(checkpoint_path, extra_data={"step": 3})

    stats_path.unlink()  # the stats file must not be needed at load time
    loaded = PhysicalWorldModel.load_from_checkpoint(checkpoint_path)
    loaded.eval()
    assert loaded.info_from_checkpoint == {"step": 3}
    torch.testing.assert_close(loaded.normalizer.center_abs, model.normalizer.center_abs)

    batch = make_batch()
    torch.manual_seed(4)
    expected = model(batch)["loss_total"]
    torch.manual_seed(4)
    torch.testing.assert_close(loaded(batch)["loss_total"], expected)
    torch.manual_seed(4)
    gen = model.rollout(batch, 3)
    torch.manual_seed(4)
    torch.testing.assert_close(loaded.rollout(batch, 3), gen)


# --- teacher forcing ------------------------------------------------------------------------


def test_teacher_forcing_mask_properties():
    t, p, ctx = 5, 2, 2
    mask = teacher_forcing_mask(t, p, ctx, torch.device("cpu"))
    assert mask.shape == (2 * t * p, 2 * t * p)

    def sees(q_frame, q_noisy, k_frame, k_noisy):
        qi = (q_frame + q_noisy * t) * p
        ki = (k_frame + k_noisy * t) * p
        return bool(mask[qi : qi + p, ki : ki + p].all())

    for f in range(t):
        assert not sees(f, True, f, False)  # never the clean twin (the target)
        assert sees(f, True, f, True)  # a frame's noisy tokens denoise jointly
        assert sees(f, False, f, False)
        assert not sees(f, False, f, True)  # the clean stream never sees noise
    assert sees(3, True, 2, False) and sees(3, True, 1, False)
    assert not sees(3, True, 0, False)  # outside the context window
    assert not sees(2, False, 3, False) and not sees(2, True, 3, False)  # causality
    assert not sees(3, True, 2, True)  # noisy frames never see each other
    # Noisy frame 0 sees only itself: the unconditional marginal
    row = mask[t * p : t * p + p]
    expected = torch.zeros_like(row, dtype=torch.bool)
    expected[:, t * p : t * p + p] = True
    assert torch.equal(row, expected)


def test_teacher_forced_denoises_against_clean_context_without_leaks():
    torch.manual_seed(6)
    model = PhysicalWorldModel(tiny_config(teacher_forced=True)).eval()
    unzero_adaln(model)
    batch = make_batch(n_groups=1)
    raw, valid, actions = model.prepare_batch(batch)
    z1 = model._model_input(raw, valid)
    shifted = model.shift_actions(actions)
    tau = torch.full((1, 8), 0.5)
    z_tau = 0.5 * z1 + 0.5 * torch.randn_like(z1)
    t0 = 4

    def noisy_tokens(z1_in, z_tau_in):
        with torch.no_grad():
            return model.train_trunk(z1_in, z_tau_in, shifted, tau)

    base = noisy_tokens(z1, z_tau)
    assert base.shape == (1, 8, 4, model.config.hidden_dim)

    # A clean frame conditions the STRICTLY LATER noisy frames: no clean-twin leak at t0.
    z1_pert = z1.clone()
    z1_pert[:, t0] += 1.0
    out = noisy_tokens(z1_pert, z_tau)
    assert torch.equal(base[:, : t0 + 1], out[:, : t0 + 1])
    assert not torch.allclose(base[:, t0 + 1 :], out[:, t0 + 1 :])

    # Noisy frame 0 is the unconditional marginal: blind to every clean frame.
    z1_pert = z1 + 1.0
    out = noisy_tokens(z1_pert, z_tau)
    assert torch.equal(base[:, 0], out[:, 0])

    # A noisy frame is attended by nothing else: perturbing it moves only itself.
    z_pert = z_tau.clone()
    z_pert[:, t0] += 1.0
    out = noisy_tokens(z1, z_pert)
    changed = [not torch.equal(base[:, f], out[:, f]) for f in range(8)]
    assert changed == [f == t0 for f in range(8)]


def test_teacher_forced_forward_backward_and_rollout(tmp_path):
    torch.manual_seed(7)
    stats_path = str(write_stats(tmp_path))
    model = PhysicalWorldModel(tiny_config(teacher_forced=True, stats_path=stats_path))
    unzero_adaln(model)
    losses = model(make_batch())
    assert losses["loss_total"].isfinite() and losses["loss_total"].requires_grad
    losses["loss_total"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(g.isfinite().all() for g in grads)

    # Inference is untouched by the training option: same weights, same seed, same rollout.
    model.eval()
    df_twin = PhysicalWorldModel(tiny_config(stats_path=stats_path)).eval()
    df_twin.load_state_dict(model.state_dict())
    batch = make_batch(t=10)
    torch.manual_seed(9)
    gen = model.rollout(batch, n_context=3)
    torch.manual_seed(9)
    torch.testing.assert_close(df_twin.rollout(batch, n_context=3), gen)

    with pytest.raises(AssertionError, match="clean"):
        PhysicalWorldModel(tiny_config(teacher_forced=True, inference_noise_level=0.5))


def test_delta_flow_target_trains_and_rolls_out(tmp_path):
    overrides = {"flow_target": "delta"}
    torch.manual_seed(7)
    model = PhysicalWorldModel(
        tiny_config(teacher_forced=True, stats_path=str(write_stats(tmp_path)), **overrides)
    )
    unzero_adaln(model)
    losses = model(make_batch())
    assert losses["loss_total"].isfinite()
    losses["loss_total"].backward()
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)

    model.eval()
    gen = model.rollout(make_batch(t=10), n_context=3)
    assert gen.isfinite().all()
    flags = gen[:, 3:][..., model.flag_mask]
    assert ((flags == 0) | (flags == 1)).all()


def test_config_guards():
    with pytest.raises(AssertionError, match="absolute clean past"):
        PhysicalWorldModel(tiny_config(flow_target="delta"))
    with pytest.raises(ValueError, match="cars.player_id must be present"):
        PhysicalWorldModel(tiny_config(exclude_physical_states=("cars.is_local", "cars.player_id")))
    # Retired options: saved configs still validate at their paper value, nothing else does.
    tiny_config(prediction="flow", use_clean_past=False, flag_bce=0.0)
    with pytest.raises(ValueError):
        tiny_config(prediction="delta")


def test_tau_schedule_shift_keeps_the_endpoints_and_moves_the_steps(tmp_path):
    stats_path = str(write_stats(tmp_path))
    base = PhysicalWorldModel(tiny_config(tau_schedule="linear", stats_path=stats_path))
    taus = base._tau_schedule(torch.device("cpu"))
    for shift, side in ((3.0, "late"), (0.25, "early")):
        model = PhysicalWorldModel(
            tiny_config(tau_schedule="linear", tau_schedule_shift=shift, stats_path=stats_path)
        )
        shifted = model._tau_schedule(torch.device("cpu"))
        assert shifted[0] == 0.0 and shifted[-1] == 1.0
        assert (shifted.diff() > 0).all()
        # Sample points move up (steps bunch near the clean end) or down.
        assert (shifted > taus)[1:-1].all() if side == "late" else (shifted < taus)[1:-1].all()


def test_random_conditioned_car_covers_every_slot_in_training_only():
    torch.manual_seed(0)
    model = PhysicalWorldModel(tiny_config(ego_actions_only=True, conditioned_car="random")).train()
    batch = make_batch(n_groups=1, t=8)
    seen = set()
    for _ in range(64):
        model.prepare_batch(batch)
        mask = model._ego_conditioned
        assert mask.sum(-1).eq(1).all()  # exactly one conditioned car per match
        seen.add(int(mask[0].nonzero()))
    assert seen == {0, 1, 2, 3}
    model.eval().prepare_batch(batch)  # inference keeps the rank-0 car (pid 10 = slot 2)
    assert model._ego_conditioned[0].nonzero().flatten().tolist() == [2]
