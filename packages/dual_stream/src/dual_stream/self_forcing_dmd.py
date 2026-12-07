"""Self Forcing with distribution matching (world_model.self_forcing_dmd's method) for the
dual-stream model: the generator rolls out both streams jointly with the serving loop
(`DualStreamBackbone.stream`'s steps, finalization and cache writes), gradients kept through
each frame's last denoising step, and is pulled along (fake - teacher) clean-frame estimates of
the generated segment, video and state alike. All functions take `DualStreamBackbone`s.

Tensors: `z` normalized latents (b, t, s, c); `raw` latent-rate raw states (b, t, D); `s`
flow-space states (b, t, Ds); `action_cond` encoded actions (b, t, h) or None.
"""

from __future__ import annotations

import torch
from torch import Tensor

from training.self_forcing import dmd_direction
from world_model.utils import build_inference_schedule


def _renoise(x: Tensor, tau: float) -> Tensor:
    return x if tau >= 1.0 else tau * x + (1 - tau) * torch.randn_like(x)


def generator_rollout(
    bb,
    z_prompt: Tensor,
    raw_prompt: Tensor,
    slot: Tensor,
    k: int,
    sampler: dict,
    map_id: Tensor | None = None,
    action_cond: Tensor | None = None,
    grad: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """`k` frames of both streams after the prompt, joint mode, no guidance. Returns the
    generated latents (b, k, s, c) and flow-space states (b, k, Ds), differentiable through
    each frame's last step when `grad`, and the finalized raw states (b, k, D), not."""
    b, p = z_prompt.shape[:2]
    dev = z_prompt.device
    window = bb.config.attention_context
    window = None if window is None else window - 1
    n_steps = int(sampler["n_steps"])
    timesteps = build_inference_schedule(n_steps, dev, sampler["schedule_type"])
    tau_v_cache = 1.0 - float(sampler.get("noise_level") or 0.0)
    tau_s_cache = 1.0 - float(sampler.get("state_noise_level") or 0.0)
    full = lambda v, n=1: torch.full((b, n), float(v), device=dev)  # noqa: E731
    a = (lambda i, j: None) if action_cond is None else (lambda i, j: action_cond[:, i:j])  # noqa: E731

    s_prompt, anchor_prompt = bb.state_flow.encode_clip(raw_prompt)
    with torch.no_grad():
        _, _, caches = bb.forward_streaming(
            z_prompt,
            s_prompt,
            slot,
            full(1.0, p),
            full(1.0, p),
            return_kv=True,
            map_id=map_id,
            anchor=anchor_prompt,
            action_cond=a(0, p),
        )
    caches = caches.trim(window)
    prev_raw = raw_prompt[:, p - 1 : p]
    zs, ss, raws = [], [], []
    for j in range(k):
        a_j = a(p + j, p + j + 1)
        anchor = None if anchor_prompt is None else bb.state_flow.encode_anchor(prev_raw)
        z_i = torch.randn(b, 1, *z_prompt.shape[2:], device=dev, dtype=z_prompt.dtype)
        s_i = torch.randn(b, 1, s_prompt.shape[-1], device=dev, dtype=s_prompt.dtype)
        with torch.no_grad():
            for t0, t1 in zip(timesteps[:-2], timesteps[1:-1]):
                pv, ps, _ = bb.forward_streaming(
                    z_i,
                    s_i,
                    slot,
                    full(t0),
                    full(t0),
                    caches=caches,
                    map_id=map_id,
                    anchor=anchor,
                    action_cond=a_j,
                )
                z_i, s_i = z_i + (t1 - t0) * pv, s_i + (t1 - t0) * ps
        t0, t1 = timesteps[-2], timesteps[-1]
        with torch.set_grad_enabled(grad):
            pv, ps, _ = bb.forward_streaming(
                z_i.detach(),
                s_i.detach(),
                slot,
                full(t0),
                full(t0),
                caches=caches,
                map_id=map_id,
                anchor=anchor,
                action_cond=a_j,
            )
            z_i, s_i = z_i.detach() + (t1 - t0) * pv, s_i.detach() + (t1 - t0) * ps
        zs.append(z_i)
        ss.append(s_i)
        with torch.no_grad():
            raw_i = bb.state_flow.sample_to_raw(s_i.detach(), prev_raw)
            s_enc = bb.state_flow.encode(raw_i, prev_raw)
            _, _, new = bb.forward_streaming(
                _renoise(z_i.detach(), tau_v_cache),
                _renoise(s_enc, tau_s_cache),
                slot,
                full(tau_v_cache),
                full(tau_s_cache),
                caches=caches,
                return_kv=True,
                map_id=map_id,
                anchor=anchor,
                action_cond=a_j,
            )
            caches = caches.append(new, window)
        raws.append(raw_i)
        prev_raw = raw_i
    return torch.cat(zs, dim=1), torch.cat(ss, dim=1), torch.cat(raws, dim=1)


def _segment(bb, z_prompt, raw_prompt, z_gen, s_gen, raw_gen):
    """The clean prompt + generated segment in both streams' spaces, and the anchors."""
    p = z_prompt.shape[1]
    raw_seq = torch.cat([raw_prompt, raw_gen.detach()], dim=1)
    s_enc, anchor = bb.state_flow.encode_clip(raw_seq)
    z_seq = torch.cat([z_prompt, z_gen.detach()], dim=1)
    s_seq = torch.cat([s_enc[:, :p], s_gen.detach().to(s_enc.dtype)], dim=1)
    return z_seq, s_seq, anchor


def dmd_generator_loss(
    teacher,
    fake,
    z_prompt: Tensor,
    raw_prompt: Tensor,
    z_gen: Tensor,
    s_gen: Tensor,
    raw_gen: Tensor,
    slot: Tensor,
    map_id: Tensor | None,
    a_teacher: Tensor | None,
    a_fake: Tensor | None,
    tau_range: tuple[float, float] = (0.02, 0.98),
) -> tuple[Tensor, dict[str, Tensor]]:
    """DMD on the generated segment, both streams noised to one level per sample, the prompt
    clean; video and state terms summed with the model's state loss weight, the state on the
    columns the flow space trains (`target_mask`)."""
    b, p = z_prompt.shape[:2]
    k = z_gen.shape[1]
    dev = z_prompt.device
    z_seq, s_seq, anchor = _segment(teacher, z_prompt, raw_prompt, z_gen, s_gen, raw_gen)
    lo, hi = tau_range
    tau_s = lo + (hi - lo) * torch.rand(b, 1, device=dev)
    tau = torch.cat([torch.ones(b, p, device=dev), tau_s.expand(b, k)], dim=1)
    zt = tau[:, :, None, None] * z_seq + (1 - tau[:, :, None, None]) * torch.randn_like(z_seq)
    st = tau[:, :, None] * s_seq + (1 - tau[:, :, None]) * torch.randn_like(s_seq)
    with torch.no_grad():
        pv_r, ps_r = teacher(zt, st, slot, tau, tau, map_id, anchor, a_teacher)
        pv_f, ps_f = fake(zt, st, slot, tau, tau, map_id, anchor, a_fake)
    one_minus = (1 - tau)[:, p:]
    x1_real_v = zt[:, p:] + one_minus[:, :, None, None] * pv_r[:, p:]
    x1_fake_v = zt[:, p:] + one_minus[:, :, None, None] * pv_f[:, p:]
    x1_real_s = st[:, p:] + one_minus[:, :, None] * ps_r[:, p:]
    x1_fake_s = st[:, p:] + one_minus[:, :, None] * ps_f[:, p:]
    mask = teacher.state_flow.target_mask
    dir_v = dmd_direction(z_gen.detach(), x1_real_v, x1_fake_v)
    dir_s = dmd_direction(s_gen.detach()[..., mask], x1_real_s[..., mask], x1_fake_s[..., mask])
    loss_v = 0.5 * torch.nn.functional.mse_loss(z_gen.float(), (z_gen.detach() - dir_v).float())
    loss_s = 0.5 * torch.nn.functional.mse_loss(
        s_gen[..., mask].float(), (s_gen.detach()[..., mask] - dir_s).float()
    )
    loss = loss_v + teacher.config.state_loss_weight * loss_s
    return loss, {
        "dmd_loss_video": loss_v.detach(),
        "dmd_loss_state": loss_s.detach(),
        "dmd_tau": tau_s.mean(),
    }


def fake_score_loss(
    fake, z_prompt, raw_prompt, z_gen, s_gen, raw_gen, slot, map_id, a_fake
) -> Tensor:
    """The fake score's flow-matching loss on the generated segment (detached), both streams
    free (each frame and stream at its own level), the prompt clean and unscored."""
    b, p = z_prompt.shape[:2]
    k = z_gen.shape[1]
    dev = z_prompt.device
    z_seq, s_seq, anchor = _segment(fake, z_prompt, raw_prompt, z_gen, s_gen, raw_gen)
    ones = torch.ones(b, p, device=dev)
    tau_v = torch.cat([ones, torch.rand(b, k, device=dev)], dim=1)
    tau_s = torch.cat([ones, torch.rand(b, k, device=dev)], dim=1)
    z0, s0 = torch.randn_like(z_seq), torch.randn_like(s_seq)
    zt = tau_v[:, :, None, None] * z_seq + (1 - tau_v[:, :, None, None]) * z0
    st = tau_s[:, :, None] * s_seq + (1 - tau_s[:, :, None]) * s0
    pv, ps = fake(zt, st, slot, tau_v, tau_s, map_id, anchor, a_fake)
    mask = fake.state_flow.target_mask
    loss_v = torch.nn.functional.mse_loss(pv[:, p:].float(), (z_seq - z0)[:, p:].float())
    loss_s = torch.nn.functional.mse_loss(
        ps[:, p:][..., mask].float(), (s_seq - s0)[:, p:][..., mask].float()
    )
    return loss_v + fake.config.state_loss_weight * loss_s
