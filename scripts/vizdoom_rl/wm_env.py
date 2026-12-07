"""A ViZDoom transition model as a batched, steppable environment (the Rocket League study's
wm_env.py on the Doom layout): `_flow_rollout` of physical_world_model.model unrolled one model step
at a time, so the policy chooses the ego's keys from the frame it just saw. Nothing in the model is
changed; this calls its own trunk, sampler (n_diffusion_steps = 10) and finalization in the same
order as rollout_states:

    reset: prefill the KV window with the N_CONTEXT real context frames (tau = 1), each token
           conditioned on the ego's keys before it (shift_actions); slot 0 (the ego) is the
           conditioned player, as in training;
    step:  denoise the next frame with the ego's new keys (steady-state step CUDA-graphed with
           compile_mode), finalize it (delta -> absolute, clamp, flags snapped, integer counters
           rounded), append it to the window with the same keys.

The 8 other player slots are never conditioned: the model imagines what the bots do. bf16 autocast.
"""

from __future__ import annotations

import common as C
import torch


class WorldModelEnv:
    def __init__(self, wm, compile_mode: str | None = "reduce-overhead"):
        self.wm = wm.eval()
        assert list(wm.model_spec.field_names) == C.NAMES, "state layout mismatch"
        assert wm.config.context_length == C.N_CONTEXT
        assert wm.config.n_players == 9 and wm.config.action_dim == len(C.BUTTONS)
        self.compile_mode = compile_mode
        self.table = C.ACTION_TABLE.to(next(wm.parameters()).device)
        self.P = wm.config.n_players

    @torch.no_grad()
    def reset(self, context: torch.Tensor, context_keys: torch.Tensor) -> torch.Tensor:
        """context (B, N_CONTEXT, D) model-layout states, context_keys (B, N_CONTEXT, 11) the ego's
        pooled keys (key t = held after frame t) -> the last context frame (B, D)."""
        wm = self.wm
        b, n, _ = context.shape
        assert n == C.N_CONTEXT
        self.b = b
        self.conditioned = torch.zeros(b, self.P, dtype=torch.bool, device=context.device)
        self.conditioned[:, 0] = True
        acts = torch.zeros(b, n, self.P, context_keys.shape[-1], device=context.device)
        acts[:, :, 0] = context_keys.float()
        shifted = wm.shift_actions(acts)
        valid = torch.ones(b, n, dtype=torch.bool, device=context.device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            z_ctx = wm._model_input(context, valid)
            tau = torch.ones(b, n, device=context.device)
            _, caches = wm.trunk(z_ctx, shifted, tau, return_kv=True, conditioned=self.conditioned)
        self.caches = wm._roll_caches(caches)
        self.previous = context[:, -1].float()
        return self.previous

    @torch.no_grad()
    def step_keys(self, keys: torch.Tensor) -> torch.Tensor:
        """(B, 11) key vectors -> the next frame (B, D) raw fp32."""
        wm = self.wm
        act = torch.zeros(self.b, 1, self.P, keys.shape[-1], device=keys.device)
        act[:, 0, 0] = keys.float()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            z = wm._denoise_frame(
                act, self.caches, self.conditioned, compile_mode=self.compile_mode
            )
            frame = wm._finalize_frame(z.squeeze(1), self.previous)
            z_cache = wm.normalizer.normalize_abs(frame)[:, None]
            tau = torch.ones(self.b, 1, device=frame.device)
            _, caches = wm.trunk(
                z_cache, act, tau, kv_caches=self.caches, return_kv=True,
                conditioned=self.conditioned,
            )  # fmt: skip
        self.caches = wm._roll_caches(caches)
        self.previous = frame
        return frame

    def step(self, action_ids: torch.Tensor) -> torch.Tensor:
        return self.step_keys(self.table[action_ids])


def load_wm(checkpoint: str, device):
    from physical_world_model.model import PhysicalWorldModel

    wm = PhysicalWorldModel.load_from_checkpoint(checkpoint, device=device).eval()
    for p in wm.parameters():
        p.requires_grad_(False)
    return wm
