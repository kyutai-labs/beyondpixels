"""Self-forcing (`forward(..., unroll_steps=k)`): off by default and then the paper's training
bit for bit; when on, a genuine backprop-through-rollout term on the window's last k frames
added to the unchanged teacher-forced loss of the first T-k. See
PhysicalWorldModel.forward_unrolled."""

import pytest
import torch
from test_model import make_batch, tiny_config, unzero_adaln, write_stats

from physical_world_model.model import PhysicalWorldModel

TF_DELTA = {"teacher_forced": True, "flow_target": "delta"}  # the paper's transition recipe


def build(stats_path, seed=3, **overrides):
    torch.manual_seed(seed)
    model = PhysicalWorldModel(tiny_config(stats_path=str(stats_path), **(TF_DELTA | overrides)))
    unzero_adaln(model)
    return model


def test_k0_is_the_current_training_bit_for_bit(tmp_path):
    model = build(write_stats(tmp_path))
    batch = make_batch(t=8)
    torch.manual_seed(5)
    default = model(batch)
    torch.manual_seed(5)
    k0 = model(batch, unroll_steps=0, unroll_weight=3.0, unroll_grad="last_step")
    torch.manual_seed(5)
    states = model.forward_states(*model.prepare_batch(batch))
    assert default.keys() == k0.keys() == states.keys()
    for key in default:
        assert torch.equal(default[key], k0[key]), key
        assert torch.equal(default[key], states[key]), key


@pytest.mark.parametrize(
    "overrides",
    [{}, {"teacher_forced": False, "flow_target": "abs"}, {"cfg_scale": 1.5}],
)
@pytest.mark.parametrize("unroll_grad", ["all", "last_step"])
def test_unrolled_losses_are_finite_and_reported(tmp_path, overrides, unroll_grad):
    model = build(write_stats(tmp_path), **overrides)
    losses = model(make_batch(t=8), unroll_steps=3, unroll_grad=unroll_grad)
    for key in ("loss_total", "loss_unroll", "loss_unroll_position", "loss_unroll_last_frame"):
        assert losses[key].isfinite(), key
    assert losses["loss_unroll"] > 0
    losses["loss_total"].backward()


@pytest.mark.parametrize("unroll_grad", ["all", "last_step"])
def test_gradients_flow_through_the_unrolled_steps(tmp_path, unroll_grad):
    """The unroll term reaches the weights: same seed, same batch, same k, the term weighted
    1 against 0, so the teacher-forced part is identical and any difference IS the unroll
    gradient."""
    batch = make_batch(t=8)
    stats_path = write_stats(tmp_path)

    def grads(weight: float) -> list[torch.Tensor]:
        model = build(stats_path)
        torch.manual_seed(11)
        model(batch, unroll_steps=3, unroll_weight=weight, unroll_grad=unroll_grad)[
            "loss_total"
        ].backward()
        return [p.grad.clone() for p in model.parameters() if p.grad is not None]

    with_unroll, without = grads(1.0), grads(0.0)
    assert len(with_unroll) == len(without)
    assert any(not torch.equal(a, b) for a, b in zip(with_unroll, without))


def test_gradient_reaches_the_first_unrolled_frame_through_later_ones(tmp_path):
    """Backprop-through-rollout, not a per-frame loss: the loss on the LAST unrolled frame
    alone has a gradient on the first generated frame, through the KV cache."""
    model = build(write_stats(tmp_path))
    raw, valid, actions = model.prepare_batch(make_batch(t=8))
    frames = model._flow_rollout(raw, valid, actions, 5, model._ego_conditioned)
    assert len(frames) == 3 and all(f.requires_grad for f in frames)
    (grad,) = torch.autograd.grad(frames[-1].pow(2).sum(), frames[0])
    assert grad.abs().sum() > 0


def test_unroll_is_the_rollout(tmp_path):
    """The unroll runs the serving loop: with the same noise it produces exactly the frames
    rollout_states does."""
    model = build(write_stats(tmp_path)).eval()
    raw, valid, actions = model.prepare_batch(make_batch(t=8))
    torch.manual_seed(4)
    rolled = model.rollout_states(raw, valid, actions, 5)
    torch.manual_seed(4)
    frames = model._flow_rollout(raw, valid, actions, 5, model._ego_conditioned)
    torch.testing.assert_close(torch.stack(frames, 1), rolled[:, 5:], rtol=0, atol=0)


def test_unrolled_teacher_part_is_the_context_loss(tmp_path):
    """With the unroll term weighted to zero, the total is exactly the teacher-forced loss of
    the context slice: the unroll adds a term, it never re-weights the existing one."""
    model = build(write_stats(tmp_path))
    k = 3
    raw, valid, actions = model.prepare_batch(make_batch(t=8))
    torch.manual_seed(9)
    unrolled = model.forward_unrolled(raw, valid, actions, k, unroll_weight=0.0)
    torch.manual_seed(9)
    context_only = model.forward_states(raw[:, :-k], valid[:, :-k], actions[:, :-k])
    for key in ("loss_total", "loss_cars", "loss_game_ball"):
        torch.testing.assert_close(unrolled[key], context_only[key])


def test_context_too_short_raises(tmp_path):
    model = build(write_stats(tmp_path))
    with pytest.raises(ValueError, match="unroll_steps"):
        model(make_batch(t=8), unroll_steps=7)


# --- self-forcing, mode `context` (training.self_forcing), the DSWM's and the VWM's counterpart ---

from training.self_forcing import SelfForcingConfig  # noqa: E402


def test_context_mode_splices_the_rollout_and_scores_only_after_it(tmp_path):
    model = build(write_stats(tmp_path))
    model.train()
    model.self_forcing = SelfForcingConfig(
        mode="context", steps=2, prob=1.0, min_prompt=2, min_targets=2
    )
    raw, valid, actions = model.prepare_batch(make_batch(t=8))
    torch.manual_seed(0)
    spliced, scored, split = model.self_forced_history(raw, valid, actions)
    p = int(split.prompt[0])
    clean = torch.nan_to_num(raw)
    assert torch.equal(torch.nan_to_num(spliced[:, :p]), clean[:, :p])
    assert torch.equal(torch.nan_to_num(spliced[:, p + 2 :]), clean[:, p + 2 :])
    assert not torch.equal(spliced[:, p : p + 2], clean[:, p : p + 2])
    assert not scored[:, : p + 2].any() and scored[:, p + 2 :].all()
    losses = model(make_batch(t=8))
    assert losses["loss_total"].isfinite() and losses["frac_self_forced"] == 1.0
    losses["loss_total"].backward()


def test_context_mode_off_is_the_paper_training(tmp_path):
    model = build(write_stats(tmp_path))
    batch = make_batch(t=8)
    torch.manual_seed(5)
    base = model(batch)["loss_total"]
    model.self_forcing = SelfForcingConfig(mode="context", steps=0)
    torch.manual_seed(5)
    assert torch.equal(model(batch)["loss_total"], base)


# --- Self Forcing with distribution matching (physical_world_model.self_forcing_dmd) ---

import copy  # noqa: E402

from physical_world_model.self_forcing_dmd import (  # noqa: E402
    dmd_generator_loss,
    fake_score_loss,
    generator_rollout,
)


def test_dmd_rollout_is_differentiable_and_zero_when_fake_is_teacher(tmp_path):
    gen = build(write_stats(tmp_path))
    teacher, fake = copy.deepcopy(gen), copy.deepcopy(gen)
    raw, valid, actions = gen.prepare_batch(make_batch(t=8))
    cond = gen._ego_conditioned
    generated = generator_rollout(gen, raw, valid, actions, cond, p=5, k=3)
    assert generated.shape == raw[:, 5:8].shape and generated.requires_grad
    generated.pow(2).mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in gen.parameters())
    g = generated.detach().requires_grad_(True)
    loss, _ = dmd_generator_loss(teacher.eval(), fake.eval(), raw, valid, actions, cond, g)
    loss.backward()
    assert g.grad.abs().max() < 1e-4
    fake.train()
    fake._ego_conditioned = cond
    lf = fake_score_loss(fake, raw, valid, actions, generated.detach())
    lf.backward()
    assert lf.isfinite()
