"""Self Forcing with distribution matching (Huang et al. 2025, "Self Forcing"; the loss is
DMD's, Yin et al. 2024) for the video world model.

Why not the cheaper `context` mode (training.self_forcing): there the model learns to continue
a self-generated history with the *recorded* frames, which a drifted history no longer predicts;
the video-only model learns to discount its own past and its rollouts jump (gFVD 96 -> 510).
Here no recorded frame is ever a target after the prompt. Three copies of the model:

    generator  the model being fine-tuned; rolls out its own frames with the serving sampler
               (kv cache, Euler steps, each finished frame cached at the serving re-noise level),
               gradients kept through the last denoising step of every frame only
    teacher    the frozen parent: the "real" score, what the data distribution looks like
    fake       a trainable copy that tracks the generator's own output distribution

The generator's loss pushes each generated segment along (fake - teacher) clean-frame
estimates at a random noise level, i.e. down the KL between what it generates and what the
teacher says the data looks like, given the real prompt and actions. The fake score is trained
with the ordinary flow-matching loss on the generated segments. Every function below works on
`LatentWorldModel` latents, (b, t, h, w, c) normalized tokens, and encoded actions (b, t, c).
"""

from __future__ import annotations

import torch
from torch import Tensor

from training.self_forcing import dmd_direction
from world_model.latent_world_model import LatentWorldModel
from world_model.utils import build_inference_schedule


def _append(caches: list, new: list) -> list:
    """Each layer's cache with the new frame's keys and values appended; layers that attend only
    within a frame (spatial attention) keep no cache (None), as in `denoise_streaming`."""
    return [
        None if c is None else (torch.cat([c[0], n[0]], dim=1), torch.cat([c[1], n[1]], dim=1))
        for c, n in zip(caches, new)
    ]


def generator_rollout(
    model: LatentWorldModel,
    prompt: Tensor,
    actions: Tensor,
    k: int,
    n_steps: int,
    schedule_type: str,
    noise_level: float,
    grad: bool = True,
) -> Tensor:
    """`k` frames after `prompt` (b, p, h, w, c), driven by `actions` (b, p + k, c) encoded by
    `model`. The serving sampler (`denoise_streaming`'s steps, its cache write), the cache
    growing from the prompt. With `grad`, the last Euler step of each frame is differentiable
    (the earlier steps and every cache write are not), so each frame's gradient reaches the
    weights through that frame's final velocity. Returns (b, k, h, w, c)."""
    wm = model.world_model
    b, p = prompt.shape[:2]
    dev, dt = prompt.device, prompt.dtype
    ones = lambda v: torch.full((b, 1, 1, 1, 1), float(v), device=dev, dtype=dt)  # noqa: E731
    timesteps = build_inference_schedule(n_steps, dev, schedule_type)
    with torch.no_grad():
        _, caches = wm(prompt, actions[:, :p], ones(1.0).expand(b, p, 1, 1, 1), return_kv=True)
    frames = []
    for j in range(k):
        a_j = actions[:, p + j : p + j + 1]
        x = torch.randn_like(prompt[:, :1])
        with torch.no_grad():
            for t0, t1 in zip(timesteps[:-2], timesteps[1:-1]):
                x = x + (t1 - t0) * wm(x, a_j, ones(t0), kv_caches=caches)
        t0, t1 = timesteps[-2], timesteps[-1]
        with torch.set_grad_enabled(grad):
            x = x.detach() + (t1 - t0) * wm(x.detach(), a_j, ones(t0), kv_caches=caches)
        frames.append(x)
        with torch.no_grad():
            tau = 1.0 - noise_level
            cached = tau * x.detach() + (1 - tau) * torch.randn_like(x)
            _, new = wm(cached, a_j, ones(tau), kv_caches=caches, return_kv=True)
            caches = _append(caches, new)
    return torch.cat(frames, dim=1)


def _clean_estimate(model: LatentWorldModel, x_t: Tensor, actions: Tensor, tau: Tensor) -> Tensor:
    """The model's clean-frame estimate x1 = x_t + (1 - tau) v (flow from noise at tau=0)."""
    return x_t + (1 - tau) * model.world_model(x_t, actions, tau)


def dmd_generator_loss(
    teacher: LatentWorldModel,
    fake: LatentWorldModel,
    prompt: Tensor,
    generated: Tensor,
    a_teacher: Tensor,
    a_fake: Tensor,
    tau_range: tuple[float, float] = (0.02, 0.98),
) -> tuple[Tensor, dict[str, Tensor]]:
    """DMD on the generated segment, given the clean prompt: the generated frames are noised to
    one level per sample (the prompt stays clean, as a cache holds it), the teacher and the fake
    score each estimate the clean segment, and the generator is pulled along (fake - teacher),
    normalized per sample by the teacher's error (DMD's weighting). Gradient flows into
    `generated` only."""
    b, p = prompt.shape[:2]
    k = generated.shape[1]
    lo, hi = tau_range
    tau_s = lo + (hi - lo) * torch.rand(b, 1, 1, 1, 1, device=prompt.device)
    tau = torch.cat(
        [torch.ones(b, p, 1, 1, 1, device=prompt.device), tau_s.expand(b, k, 1, 1, 1)], dim=1
    )
    seq = torch.cat([prompt, generated.detach()], dim=1)
    x_t = tau * seq + (1 - tau) * torch.randn_like(seq)
    with torch.no_grad():
        x1_real = _clean_estimate(teacher, x_t, a_teacher, tau)[:, p:]
        x1_fake = _clean_estimate(fake, x_t, a_fake, tau)[:, p:]
        g = generated.detach()
        direction = dmd_direction(g, x1_real, x1_fake)
        target = (g - direction).detach()
    loss = 0.5 * torch.nn.functional.mse_loss(generated.float(), target.float())
    return loss, {"dmd_grad_norm": direction.float().pow(2).mean().sqrt(), "dmd_tau": tau_s.mean()}


def fake_score_loss(
    fake: LatentWorldModel, prompt: Tensor, generated: Tensor, a_fake: Tensor
) -> Tensor:
    """The fake score's flow-matching loss on the generated segment (detached), the prompt held
    clean and unscored, each generated frame at its own noise level (diffusion forcing, as the
    model was trained)."""
    b, p = prompt.shape[:2]
    k = generated.shape[1]
    seq = torch.cat([prompt, generated.detach()], dim=1)
    z_0 = torch.randn_like(seq)
    tau = torch.cat(
        [
            torch.ones(b, p, 1, 1, 1, device=seq.device),
            torch.rand(b, k, 1, 1, 1, device=seq.device),
        ],
        dim=1,
    )
    z_t = tau * seq + (1 - tau) * z_0
    v = fake.world_model(z_t, a_fake, tau)
    return torch.nn.functional.mse_loss(v[:, p:].float(), (seq - z_0)[:, p:].float())
