"""Diagnostic variants of the two video models' streamed rollouts (fid_bottleneck study).

Each is the serving loop of `LatentWorldModel.sample_rollout_streaming` /
`VideoNeuralRenderer.sample_rollout_streaming`, unchanged by default, with three knobs:

- `teacher`: one-step teacher forcing. Every frame is still sampled by the model (and scored),
  but what enters the kv-cache - and the decoder's latent window - is the clip's REAL latent
  of that frame (cached at tau = 1, as the prompt is). Every generated frame therefore sees a
  real past: its quality is the model's per-frame quality, free of compounding error.
- `temperature`: the scale of the initial Gaussian noise of each generated frame.
- `cfg_scale` (renderer): state guidance, which the protocol's `renderer_rollout` pins to 1.

With teacher=False, temperature=1 and the checkpoint's own sampler, the output equals the
protocol's rollout up to the random draws' order.
"""

from __future__ import annotations

import itertools

import torch
from torch import Tensor

from neural_renderer.video_model import (
    VideoNeuralRenderer,
    append_caches,
    apply_guidance,
    trim_caches,
)
from world_model.latent_world_model import LatentWorldModel, WorldModelInferenceConfig
from world_model.utils import build_inference_schedule


def _encode_clips(encode, video: Tensor) -> Tensor:
    """Encode each clip of (b, t, ...) on its own (the codec's causal encoder must see a clip
    whole along time; batching over clips is what costs memory)."""
    return torch.cat([encode(video[i : i + 1]) for i in range(video.shape[0])])


def swap_decoder(codec, checkpoint: str) -> None:
    """Load the decoder weights of another codec checkpoint (same encoder; e.g. the GAN-tuned
    decoder of scripts/finetune_decoder_gan.py) into `codec`."""
    from training.checkpoints import resolve_checkpoint

    state = torch.load(resolve_checkpoint(checkpoint), map_location="cpu", weights_only=False)[
        "state_dict"
    ]
    dec = {k[len("decoder.") :]: v for k, v in state.items() if k.startswith("decoder.")}
    codec.decoder.load_state_dict(dec)


# --- The video world model ----------------------------------------------------------------


def _vwm_denoise(
    model: LatentWorldModel,
    z_t: Tensor,
    a: Tensor,
    caches,
    inference: WorldModelInferenceConfig,
    cache_latent: Tensor | None,
):
    """`LatentWorldModel.denoise_streaming` (use_clean_past=False), except that with
    `cache_latent` the frame written into the cache is that latent at tau = 1."""
    assert not model.config.use_clean_past
    b, n = z_t.shape[:2]
    device = z_t.device
    timesteps = build_inference_schedule(
        inference.n_diffusion_steps, device, inference.schedule_type
    )
    delta_ts = timesteps[1:] - timesteps[:-1]
    noise_level = inference.noise_level
    if cache_latent is not None:
        noise_level = 0.0
    if n > 1 and caches is None:
        tau = torch.ones((b, n - 1, 1, 1, 1), device=device, dtype=z_t.dtype)
        _, caches = model.world_model(z_t[:, :-1], a[:, :-1], tau, return_kv=True)
    last_kv = None
    for i, (timestep, dt) in enumerate(zip(timesteps[:-1], delta_ts)):
        tau = timestep * torch.ones((b, 1, 1, 1, 1), device=device, dtype=z_t.dtype)
        return_kv = noise_level is None and i == len(delta_ts) - 1
        out = model.world_model(z_t[:, -1:], a[:, -1:], tau, kv_caches=caches, return_kv=return_kv)
        if return_kv:
            out, last_kv = out
        z_t[:, -1:] += dt * out
    if noise_level is not None:
        tau_c = (1 - noise_level) * torch.ones((b, 1, 1, 1, 1), device=device, dtype=z_t.dtype)
        src = z_t[:, -1:] if cache_latent is None else cache_latent.to(z_t.dtype)
        z_c = (tau_c * src + (1 - tau_c) * torch.randn_like(src)).to(z_t.dtype)
        _, last_kv = model.world_model(z_c, a[:, -1:], tau_c, kv_caches=caches, return_kv=True)
    for i in range(len(caches)):
        if caches[i] is not None:
            k, v = caches[i]
            nk, nv = last_kv[i]
            caches[i] = (
                torch.cat([k[:, 1:], nk], dim=1).clone(),
                torch.cat([v[:, 1:], nv], dim=1).clone(),
            )
    return z_t, caches


@torch.no_grad()
def vwm_rollout(
    model: LatentWorldModel,
    batch,
    n_context_frames: int,
    decoder_context: int,
    inference: WorldModelInferenceConfig,
    teacher: bool = False,
    temperature: float = 1.0,
) -> Tensor:
    td = model.temporal_downsampling
    t_prompt, t_total = n_context_frames // td, batch.video.shape[1] // td
    if teacher:
        z_real = _encode_clips(model.encode_frames, batch.video.float() / 255.0)[:, :t_total]
        z_prompt = z_real[:, :t_prompt]
    else:
        z_prompt = model.encode_frames(batch.video[:, :n_context_frames].float() / 255.0)
    z_t = temperature * torch.randn(
        (z_prompt.shape[0], t_total, *z_prompt.shape[2:]),
        dtype=z_prompt.dtype,
        device=z_prompt.device,
    )
    z_t[:, :t_prompt] = z_prompt
    window = model.n_context_latents + 1

    def decode(z: Tensor) -> Tensor:
        return model.decode_to_video(z).clamp(0, 1)

    frames = [decode(z_prompt)]
    z_recent = z_prompt[:, -decoder_context:]
    caches = None
    for start in range(t_prompt - model.n_context_latents, t_total - window + 1):
        new = start + window - 1
        cache_latent = z_real[:, new : new + 1] if teacher else None
        z_t[:, start : start + window], caches = _vwm_denoise(
            model,
            z_t[:, start : start + window],
            model._window_actions(batch.actions, start, window),
            caches,
            inference,
            cache_latent,
        )
        z_new = z_t[:, new : new + 1]
        z_recent = torch.cat([z_recent, z_new], dim=1)[:, -decoder_context:]
        frames.append(decode(z_recent)[:, -td:])
        if teacher:
            # The decoder's window, like the model's, holds the real past.
            z_recent = torch.cat([z_recent[:, :-1], z_real[:, new : new + 1]], dim=1)
            z_t[:, new : new + 1] = z_real[:, new : new + 1]
    return torch.cat(frames, dim=1)


# --- The renderer -------------------------------------------------------------------------


@torch.no_grad()
def renderer_stream(
    backbone,
    state: Tensor,
    slot: Tensor,
    z_context: Tensor,
    n_steps: int,
    schedule_type: str,
    cfg_scale: float,
    noise_level: float | None,
    map_id: Tensor | None,
    z_teacher: Tensor | None,
    temperature: float,
):
    """`VideoRendererBackbone.stream_latents`, with teacher forcing and temperature."""
    b, t_total = state.shape[0], backbone.n_latent_frames(state)
    t_ctx = z_context.shape[1]
    window = backbone.config.attention_context
    window = None if window is None else window - 1
    device = state.device
    timesteps = build_inference_schedule(n_steps, device, schedule_type)
    state, slot, map_id, drop_state = backbone._guided_inputs(state, slot, cfg_scale, map_id)
    guided = drop_state is not None
    n = state.shape[0]
    if z_teacher is not None:
        noise_level = 0.0

    def branches(z: Tensor) -> Tensor:
        return z.repeat(2, 1, 1, 1) if guided else z

    _, caches = backbone.forward_streaming(
        branches(z_context),
        backbone._state_window(state, 0, t_ctx),
        slot,
        torch.ones(n, t_ctx, device=device),
        return_kv=True,
        drop_state=drop_state,
        map_id=map_id,
    )
    caches = trim_caches(caches, window)
    for i in range(t_ctx, t_total):
        state_i = backbone._state_window(state, i)
        z_i = temperature * torch.randn(b, 1, backbone.n_tokens, backbone.latent_dim, device=device)
        new_caches = None
        last = len(timesteps) - 2
        for step, (t0, t1) in enumerate(itertools.pairwise(timesteps)):
            return_kv = noise_level is None and step == last
            pred_v, step_caches = backbone.forward_streaming(
                branches(z_i),
                state_i,
                slot,
                t0.expand(n, 1),
                kv_caches=caches,
                return_kv=return_kv,
                drop_state=drop_state,
                map_id=map_id,
            )
            if return_kv:
                new_caches = step_caches
            z_i = z_i + (t1 - t0) * apply_guidance(pred_v, cfg_scale)
        if noise_level is not None:
            tau_cache = 1.0 - noise_level
            src = z_i if z_teacher is None else z_teacher[:, i : i + 1].to(z_i.dtype)
            z_cache = tau_cache * src + (1 - tau_cache) * torch.randn_like(src)
            _, new_caches = backbone.forward_streaming(
                branches(z_cache),
                state_i,
                slot,
                torch.full((n, 1), tau_cache, device=device),
                kv_caches=caches,
                return_kv=True,
                drop_state=drop_state,
                map_id=map_id,
            )
        caches = append_caches(caches, new_caches, window)
        yield z_i


@torch.no_grad()
def renderer_rollout(
    model: VideoNeuralRenderer,
    video: Tensor,
    n_context_frames: int,
    states: Tensor,
    slot: Tensor,
    map_id: Tensor | None,
    decoder_context: int,
    cfg_scale: float = 1.0,
    teacher: bool = False,
    temperature: float = 1.0,
) -> Tensor:
    td = model.backbone.temporal_downsampling
    t_ctx = n_context_frames // td
    t_total = model.backbone.n_latent_frames(states)
    z_real = None
    if teacher:
        z_real = _encode_clips(model.encode_frames, video)[:, :t_total]
        z_context = z_real[:, :t_ctx]
    else:
        z_context = model.encode_frames(video[:, :n_context_frames])
    frames_iter = renderer_stream(
        model.backbone,
        states,
        slot,
        z_context,
        model.config.n_sampling_steps,
        model.config.schedule_type,
        cfg_scale,
        model.config.noise_level,
        map_id,
        z_real,
        temperature,
    )
    decoded = [model._decode_latents(z_context)]
    z_recent = z_context[:, -decoder_context:]
    for i in range(t_ctx, t_total):
        z_i = next(frames_iter)
        z_recent = torch.cat([z_recent, z_i], dim=1)[:, -decoder_context:]
        decoded.append(model._decode_latents(z_recent)[:, -td:])
        if teacher:
            z_recent = torch.cat([z_recent[:, :-1], z_real[:, i : i + 1]], dim=1)
    return torch.cat(decoded, dim=1)
