"""Self Forcing with distribution matching (world_model.self_forcing_dmd's method) for the
SCWM's transition model, the counterpart of the DSWM's and the VWM's so the three model types
are compared on one method: the generator rolls out its own states with the serving loop
(`_flow_rollout`, gradient through each frame's last sampler step), and is pulled along
(fake - teacher) clean-frame estimates of the generated segment, which both scores read in the
teacher-forced layout the model is trained in (every noised frame against the clean history).

Tensors are prepare_batch's: raw (B, T, D) fp32 model-space states, valid (B, T), actions
(B, T, P, K), and the ego mask `conditioned` (B, P).
"""

from __future__ import annotations

import torch
from torch import Tensor

from physical_world_model.model import PhysicalWorldModel, teacher_forcing_mask
from training.self_forcing import dmd_direction


def generator_rollout(
    model: PhysicalWorldModel, raw, valid, actions, conditioned, p: int, k: int, grad: bool = True
) -> Tensor:
    """`k` raw frames (B, k, D) after the first `p`, the serving loop, the last sampler step
    of each frame differentiable when `grad`."""
    with torch.set_grad_enabled(grad):
        frames = model._flow_rollout(
            raw[:, : p + k],
            valid[:, : p + k],
            actions[:, : p + k],
            p,
            conditioned,
            grad_last_step_only=True,
        )
    return torch.stack(frames, dim=1)


def _noised(model: PhysicalWorldModel, raw_seq: Tensor, valid: Tensor, tau: Tensor):
    """The training layout's noised variable for `raw_seq` at per-frame `tau` (B, T): the clean
    frames z1, the noised z_tau, and the map from a clean estimate of the noised variable back
    to raw states (the step from the previous frame under a delta flow target)."""
    z1 = model._model_input(raw_seq, valid)
    if model.config.flow_target == "abs":
        target, previous = z1, model.normalizer.denormalize_abs
    else:
        raw_clean = torch.nan_to_num(raw_seq)
        shifted = torch.cat([raw_clean[:, :1], raw_clean[:, :-1]], dim=1)
        steps = model.normalizer.normalize_delta(raw_clean[:, 1:] - raw_clean[:, :-1])
        target = torch.cat([torch.zeros_like(z1[:, :1]), steps], dim=1)

        def previous(z):
            return shifted + model.normalizer.denormalize_delta(z)

    z_tau = tau[..., None] * target + (1 - tau[..., None]) * torch.randn_like(target)
    return z1, z_tau, previous


def _clean_estimate(
    model: PhysicalWorldModel, z1, z_tau, previous, actions, tau, conditioned
) -> Tensor:
    """The model's clean estimate of every frame (B, T, D), normalized absolute, in the
    teacher-forced layout, conditioned on the ego actions only (as a rollout is)."""
    assert model.config.teacher_forced, "the transition model's DMD reads the teacher-forced layout"
    b, t, _ = z1.shape
    shifted = model.shift_actions(actions)
    z = torch.cat([z1, z_tau], dim=1)
    tau_dual = torch.cat([torch.ones_like(tau), tau], dim=1)
    positions = torch.arange(t, device=z1.device).repeat(2)
    mask = teacher_forcing_mask(t, model.config.n_players, model.config.context_length, z1.device)
    tokens, _ = model.trunk(
        z,
        torch.cat([shifted, shifted], dim=1),
        tau_dual,
        conditioned=conditioned,
        frame_positions=positions,
        attn_mask=mask,
    )
    pred = model.merge_velocity(*model.predict_velocity(tokens[:, t:])).float()
    return model.normalizer.normalize_abs(previous(z_tau + (1 - tau[..., None]) * pred))


def dmd_generator_loss(
    teacher: PhysicalWorldModel,
    fake: PhysicalWorldModel,
    raw,
    valid,
    actions,
    conditioned,
    generated: Tensor,
    tau_range: tuple[float, float] = (0.02, 0.98),
) -> tuple[Tensor, dict[str, Tensor]]:
    """DMD on the generated segment (normalized absolute, continuous columns), the prompt
    clean, the generated frames noised to one level per sample."""
    b, k = generated.shape[:2]
    p = raw.shape[1] - k  # raw holds the prompt and the frames the rollout replaced
    raw_seq = torch.cat([torch.nan_to_num(raw[:, :p]), generated.detach()], dim=1)
    lo, hi = tau_range
    tau_s = lo + (hi - lo) * torch.rand(b, 1, device=raw.device)
    tau = torch.cat([torch.ones(b, p, device=raw.device), tau_s.expand(b, k)], dim=1)
    with torch.no_grad():
        z1, z_tau, previous = _noised(teacher, raw_seq, valid, tau)
        x1_real = _clean_estimate(teacher, z1, z_tau, previous, actions, tau, conditioned)[:, p:]
        x1_fake = _clean_estimate(fake, z1, z_tau, previous, actions, tau, conditioned)[:, p:]
    cont = ~teacher.flag_mask
    g = teacher.normalizer.normalize_abs(generated)[..., cont]
    direction = dmd_direction(g.detach(), x1_real[..., cont], x1_fake[..., cont])
    loss = 0.5 * torch.nn.functional.mse_loss(g.float(), (g.detach() - direction).float())
    return loss, {"dmd_tau": tau_s.mean()}


def fake_score_loss(fake: PhysicalWorldModel, raw, valid, actions, generated: Tensor) -> Tensor:
    """The fake score's ordinary training loss (forward_states) on the prompt + generated
    segment, scored on the generated frames only."""
    t, k = raw.shape[1], generated.shape[1]
    p = t - k
    raw_seq = torch.cat([torch.nan_to_num(raw[:, :p]), generated.detach()], dim=1)
    scored = torch.zeros(raw.shape[:2], dtype=torch.bool, device=raw.device)
    scored[:, p:] = True
    return fake.forward_states(raw_seq, valid, actions, scored=scored)["loss_total"]
