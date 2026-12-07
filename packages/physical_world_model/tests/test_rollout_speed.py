"""Output-preserving rollout speedups: the FrozenContext denoise path is bit-identical to the
re-rotating cached path it replaces, and the opt-in compiled step traces without graph breaks
and matches eager."""

import pytest
import torch
from test_model import make_batch, tiny_config, unzero_adaln, write_stats

from physical_world_model.model import PhysicalWorldModel

TF_DELTA = {"teacher_forced": True, "flow_target": "delta"}  # the paper's transition recipe
VARIANTS = [TF_DELTA, {"cfg_scale": 1.5}, {"inference_noise_level": 0.1}]


def build(stats_path, seed=3, **overrides):
    torch.manual_seed(seed)
    model = PhysicalWorldModel(tiny_config(stats_path=str(stats_path), **overrides))
    unzero_adaln(model)
    return model.eval()


def rollout(model, inputs, n_context, frozen, seed=4, **kwargs):
    model.rollout_frozen_context = frozen
    torch.manual_seed(seed)
    return model.rollout_states(*inputs, n_context, **kwargs)


@pytest.mark.parametrize("overrides", VARIANTS)
@pytest.mark.parametrize("n_context", [2, 9])  # a growing window, and one past context_length
def test_frozen_context_rollout_is_bit_identical(tmp_path, overrides, n_context):
    model = build(write_stats(tmp_path), **overrides)
    inputs = model.prepare_batch(make_batch(t=14))
    legacy = rollout(model, inputs, n_context, frozen=False)
    frozen = rollout(model, inputs, n_context, frozen=True)
    assert torch.equal(legacy, frozen)


def test_frozen_context_is_bit_identical_under_bf16_autocast(tmp_path):
    model = build(write_stats(tmp_path), **TF_DELTA)
    inputs = model.prepare_batch(make_batch(t=12))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        legacy = rollout(model, inputs, 3, frozen=False)
        frozen = rollout(model, inputs, 3, frozen=True)
    assert torch.equal(legacy, frozen)


def test_frozen_context_tokens_match_the_cached_trunk(tmp_path):
    """One denoise step's tokens, both ways, on a full window (the serving steady state)."""
    model = build(write_stats(tmp_path), **TF_DELTA)
    raw, valid, actions = model.prepare_batch(make_batch(t=10))
    conditioned = model._ego_conditioned
    shifted = model.shift_actions(actions)
    with torch.no_grad():
        z_ctx = model._model_input(raw[:, :9], valid[:, :9])
        _, caches = model.trunk(
            z_ctx, shifted[:, :9], torch.ones(2, 9), return_kv=True, conditioned=conditioned
        )
        caches = model._roll_caches(caches)
        z = torch.randn(2, 1, model.state_dim)
        tau = torch.full((2, 1), 0.3)
        cached, _ = model.trunk(z, shifted[:, 9:], tau, caches, conditioned=conditioned)
        frozen, _ = model.trunk(
            z, shifted[:, 9:], tau, conditioned=conditioned, context=model.frozen_context(caches)
        )
    assert torch.equal(cached, frozen)


def test_training_unroll_keeps_the_re_rotating_path(tmp_path):
    """With autograd on (the self-forcing unroll) the frozen context is never used, so the
    training backward is the paper's."""
    model = build(write_stats(tmp_path), **TF_DELTA).train()
    raw, valid, actions = model.prepare_batch(make_batch(t=8))
    called = []
    original = model.frozen_context
    model.frozen_context = lambda caches: called.append(1) or original(caches)
    frames = model._flow_rollout(raw, valid, actions, 5, model._ego_conditioned)
    assert frames[-1].requires_grad and not called


@pytest.mark.parametrize("overrides", [TF_DELTA, {"cfg_scale": 1.5}])
def test_denoise_step_traces_without_graph_breaks(tmp_path, overrides):
    """The steady-state step torch.compile sees is one graph (fullgraph=True raises on a
    break), and with the eager backend it is the eager step exactly."""
    model = build(write_stats(tmp_path), **overrides)
    raw, valid, actions = model.prepare_batch(make_batch(t=10))
    conditioned = model._ego_conditioned
    shifted = model.shift_actions(actions)
    with torch.no_grad():
        z_ctx = model._model_input(raw[:, :9], valid[:, :9])
        _, caches = model.trunk(
            z_ctx, shifted[:, :9], torch.ones(2, 9), return_kv=True, conditioned=conditioned
        )
        context = model._static_context(model._roll_caches(caches))
        z = torch.randn(2, 1, model.state_dim)
        args = (z, shifted[:, 9:], None, conditioned, torch.tensor(0.2), torch.tensor(0.3), 2)
        torch._dynamo.reset()
        traced = torch.compile(model._denoise_step, backend="eager", fullgraph=True)
        assert torch.equal(model._denoise_step(*args, context), traced(*args, context))


def test_compiled_rollout_matches_eager(tmp_path):
    """rollout_states(compile_mode=...) under Inductor (on CPU here; "reduce-overhead" adds
    CUDA graphs on a GPU): the same frames up to fused-kernel float tolerance. Deterministic
    variant (no flag sampling) so the comparison is not a sampling coincidence."""
    model = build(write_stats(tmp_path), **TF_DELTA)
    inputs = model.prepare_batch(make_batch(t=14))
    torch._dynamo.reset()
    eager = rollout(model, inputs, 9, frozen=True)
    compiled = rollout(model, inputs, 9, frozen=True, compile_mode="default")
    assert "default" in model._compiled_steps and model._static_contexts
    torch.testing.assert_close(compiled, eager, rtol=1e-4, atol=1e-4)
    again = rollout(model, inputs, 9, frozen=True, compile_mode="default")
    assert torch.equal(again, compiled)  # buffers reused, refilled per frame


def test_finalize_matches_the_plain_reference(tmp_path):
    """_finalize_frame's out-of-place, cached-index writes (autograd- and sync-friendly) give
    what plain in-place indexing gives."""
    model = build(write_stats(tmp_path), **TF_DELTA)
    torch.manual_seed(0)
    z, previous = torch.randn(5, model.state_dim), 3 * torch.randn(5, model.state_dim)

    frame = model.normalizer.clamp_abs(previous + model.normalizer.denormalize_delta(z))
    frame[..., model.flag_mask] = (frame[..., model.flag_mask] > 0.5).float()
    frame[..., model.score_cols] = frame[..., model.score_cols].round()
    for group in model.quat_groups:
        frame[..., group] = frame[..., group] / frame[..., group].norm(dim=-1, keepdim=True)
    for x_col, y_col, z_col in model.position_groups:
        in_goal_mouth = (frame[..., x_col].abs() <= 893.0) & (frame[..., z_col] <= 642.8)
        y_limit = torch.where(in_goal_mouth, torch.inf, 5120.0)
        frame[..., y_col] = frame[..., y_col].clamp(-y_limit, y_limit)
    assert torch.equal(model._finalize_frame(z, previous), frame)
