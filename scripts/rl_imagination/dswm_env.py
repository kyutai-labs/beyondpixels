"""The dual-stream world model (DSWM) as a batched, steppable environment.

`DualStreamBackbone.stream` in the joint mode the paper scores (video and state denoised together
from noise, the model's 10-step sampler, cache re-noise 0 for the video and 0.3 for the state, as
t1_dswm_eval.py and bench_efficiency.py run it), unrolled one frame at a time: stream() encodes
the whole clip's actions up front, which a policy choosing keys from the frame it just saw cannot
do. Every call below is the model's own (forward_streaming, state_flow, encode_actions,
DualCaches); the loop body is stream()'s for teacher_video = teacher_state = False, cfg 1.

The policy reads only the state stream (same observation and reward as the SCWM arms); the video
stream is still generated every frame, because the joint model's states are read off it. That is
the DSWM's cost to an agent.

Actions: the ego's keys at the video rate (2 steps per 10 fps latent frame). encode_actions pools,
for model frame i, the video steps 2i-1 and 2i (its `temporal_downsampling - 1` offset); a policy
acting on frame i-1 therefore writes its keys into those two steps before frame i is denoised.
Large batches are rolled out in chunks of `--chunk` (KV memory: the video stream caches ~0.1 GB
per sample).
"""

from __future__ import annotations

import itertools

import common as C
import torch

from data.actions import ActionTensors
from dual_stream.model import DualStreamModel, _renoise

DSWM_NOISE = (0.0, 0.3)  # (video, state) cache re-noise of the paper's DSWM eval


def _schedule():
    import dual_stream.model as dm

    return dm.build_inference_schedule


def load_dswm(checkpoint: str, device, compile: bool = True) -> DualStreamModel:
    model = DualStreamModel.load_from_checkpoint(checkpoint, device=device)
    model.config.noise_level, model.config.state_noise_level = DSWM_NOISE
    model = model.eval().requires_grad_(False)
    if compile:
        # as train_dual_stream.py compiles it for its rollouts (one frame per call is
        # launch-bound eager); dynamic shapes, since the prompt pass is longer than a step
        model.backbone.forward_streaming = torch.compile(
            model.backbone.forward_streaming, dynamic=True
        )
    assert list(model.backbone.spec.field_names) == C.NAMES, "DSWM state layout differs"
    return model


class _Chunk:
    """One chunk of envs: its caches, last state, key buffer."""


class DSWMEnv:
    def __init__(self, model: DualStreamModel, chunk: int = 128):
        self.model = model
        self.bb = model.backbone
        self.td = model.temporal_downsampling
        assert self.td == 2
        self.chunk = chunk
        cfg = model.config
        self.window = None if cfg.attention_context is None else cfg.attention_context - 1
        self.kw = model._stream_kwargs(None)
        self.table = C.ACTION_TABLE.to(next(model.parameters()).device)
        self.actions_cfg = cfg.actions

    def _actions(self, keys: torch.Tensor) -> ActionTensors:
        a = ActionTensors(self.actions_cfg, batch_size=keys.shape[0])
        a.key_presses = keys.int()
        a.mouse_movements = torch.zeros(*keys.shape[:2], 2, device=keys.device)
        a.game_mouse_sensitivity = torch.ones(keys.shape[0], device=keys.device)
        return a

    @torch.no_grad()
    def reset(self, latents, states, keys, slot, map_id):
        """latents (B, N_CONTEXT, c, h, w) raw codec latents; states (B, N_CONTEXT, D) raw at the
        latent rate; keys (B, 2 N_CONTEXT, K) the ego's recorded keys at the video rate;
        slot (B,) the camera (= ego) car; map_id (B,). -> the last context state (B, D)."""
        bb, td = self.bb, self.td
        n_ctx = states.shape[1]
        self.n_ctx = n_ctx
        self.ego = slot
        self.chunks = []
        for lo in range(0, len(states), self.chunk):
            sl = slice(lo, lo + self.chunk)
            ch = _Chunk()
            b = len(states[sl])
            ch.slot, ch.map_id = slot[sl], map_id[sl]
            # key buffer for the prompt and HORIZON + 1 more frames
            buf = torch.zeros(b, (n_ctx + C.HORIZON + 1) * td, keys.shape[-1], device=keys.device)
            buf[:, : n_ctx * td] = keys[sl].float()
            ch.keys = buf
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = self.model.normalize_latents(latents[sl])
                s_all, anchor_all = bb.state_flow.encode_clip(states[sl])
                action_all = bb.encode_actions(self._actions(buf[:, : n_ctx * td]), n_ctx)
                ones = torch.ones(b, n_ctx, device=states.device)
                _, _, caches = bb.forward_streaming(
                    z, s_all, ch.slot, ones, ones, return_kv=True, map_id=ch.map_id,
                    anchor=None if anchor_all is None else anchor_all,
                    action_cond=action_all,
                )  # fmt: skip
            ch.caches = caches.trim(self.window)
            ch.prev_raw = states[sl, n_ctx - 1 : n_ctx].float()
            ch.anchored = anchor_all is not None
            ch.shape = (z.shape[2], z.shape[3], s_all.shape[-1])
            self.chunks.append(ch)
        self.i = n_ctx
        return states[:, -1].float()

    @torch.no_grad()
    def step(self, action_ids: torch.Tensor) -> torch.Tensor:
        bb, td, i = self.bb, self.td, self.i
        keys = self.table[action_ids]
        out = []
        timesteps = _schedule()(self.kw["n_steps"], keys.device, self.kw["schedule_type"])
        noise_v, noise_s = self.kw["noise_level"], self.kw["state_noise_level"]
        lo = 0
        for ch in self.chunks:
            b = len(ch.slot)
            # the policy acted on frame i-1: its keys drive video steps 2i-1, 2i
            ch.keys[:, td * i - 1 : td * i + 1] = keys[lo : lo + b, None]
            lo += b
            n_tok, d_lat, d_s = ch.shape
            dev = keys.device
            with torch.autocast("cuda", dtype=torch.bfloat16):
                action_i = bb.encode_actions(self._actions(ch.keys[:, : (i + 1) * td]), i + 1)[
                    :, i : i + 1
                ]
                z_i = torch.randn(b, 1, n_tok, d_lat, device=dev)
                s_i = torch.randn(b, 1, d_s, device=dev)
                anchor_i = bb.state_flow.encode_anchor(ch.prev_raw) if ch.anchored else None
                for t0, t1 in itertools.pairwise(timesteps):
                    tau = t0.expand(b, 1)
                    pv, ps, _ = bb.forward_streaming(
                        z_i, s_i, ch.slot, tau, tau, caches=ch.caches, map_id=ch.map_id,
                        anchor=anchor_i, action_cond=action_i,
                    )  # fmt: skip
                    z_i = z_i + (t1 - t0) * pv
                    s_i = s_i + (t1 - t0) * ps
                raw_i = bb.state_flow.sample_to_raw(s_i, ch.prev_raw)
                s_i = bb.state_flow.encode(raw_i, ch.prev_raw)
                tau_v = 1.0 if noise_v is None else 1.0 - noise_v
                tau_s = 1.0 if noise_s is None else 1.0 - noise_s
                _, _, new = bb.forward_streaming(
                    _renoise(z_i, tau_v), _renoise(s_i, tau_s), ch.slot,
                    torch.full((b, 1), tau_v, device=dev), torch.full((b, 1), tau_s, device=dev),
                    caches=ch.caches, return_kv=True, map_id=ch.map_id, anchor=anchor_i,
                    action_cond=action_i,
                )  # fmt: skip
            ch.caches = ch.caches.append(new, self.window)
            ch.prev_raw = raw_i.float()
            out.append(raw_i[:, 0].float())
        self.i += 1
        return torch.cat(out)
