"""A transition model as a batched, steppable environment: `_flow_rollout` of
physical_world_model.model, unrolled one frame at a time so a policy chooses the ego's keys from
the frame it just saw. Nothing in the model is changed or subclassed; this calls its own trunk,
sampler and finalization in the same order as rollout_states:

    reset: prefill the KV window with the N_CONTEXT real context frames (tau = 1), each token
           conditioned on the action before it (shift_actions), ego car only;
    step:  denoise the next frame with the ego's new keys (the model's own n_diffusion_steps
           flow sampler; the steady-state step CUDA-graphed with compile_mode), finalize it
           (delta -> absolute, arena projection), append it to the window with the same keys.

The other three cars are never conditioned (their action streams hidden, as at serving time):
the model imagines what the opponents and the teammate do. Runs under bf16 autocast, as the
evals do.
"""

from __future__ import annotations

import common as C
import torch
import torch.nn.functional as F

from physical_world_model.model import PhysicalWorldModel


class WorldModelEnv:
    def __init__(self, wm: PhysicalWorldModel, compile_mode: str | None = "reduce-overhead"):
        self.wm = wm.eval()
        assert wm.model_spec.field_names == C.NAMES
        assert int(wm.config.fps) == C.FPS
        assert wm.config.context_length == C.N_CONTEXT
        self.compile_mode = compile_mode
        self.table = C.ACTION_TABLE.to(next(wm.parameters()).device)

    @torch.no_grad()
    def reset(self, context: torch.Tensor, context_actions: torch.Tensor, ego_slot: torch.Tensor):
        """context (B, N_CONTEXT, D) raw model layout, context_actions (B, N_CONTEXT, P, K)
        recorded keys, ego_slot (B,) -> the last context frame (B, D)."""
        wm = self.wm
        b, n, _ = context.shape
        assert n == C.N_CONTEXT
        self.b = b
        self.ego = ego_slot
        self.conditioned = F.one_hot(ego_slot, C.N_PLAYERS).bool()
        valid = torch.ones(b, n, dtype=torch.bool, device=context.device)
        shifted = wm.shift_actions(context_actions.float())
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            z_ctx = wm._model_input(context, valid)
            tau = torch.ones(b, n, device=context.device)
            _, caches = wm.trunk(z_ctx, shifted, tau, return_kv=True, conditioned=self.conditioned)
        self.caches = wm._roll_caches(caches)
        self.previous = context[:, -1].float()
        return self.previous

    @torch.no_grad()
    def step(self, action_ids: torch.Tensor) -> torch.Tensor:
        """(B,) action ids -> the next frame (B, D) raw fp32."""
        wm = self.wm
        keys = self.table[action_ids]  # (B, K)
        act = torch.zeros(self.b, 1, C.N_PLAYERS, keys.shape[-1], device=keys.device)
        act[torch.arange(self.b, device=keys.device), 0, self.ego] = keys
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


class StepModes(WorldModelEnv):
    """WorldModelEnv plus the stepping modes the error decomposition (diagnose.py) needs:

    step_keys(keys)              one step with raw (B, K) key vectors (open-loop replays, probes)
    step_teacher(keys, true)     predict the next frame from the TRUE history, then cache the true
                                 frame (not the prediction): one-step error with no compounding.
                                 The true frame's quaternion signs are aligned with the previous
                                 cached frame, as the training data's canonicalisation does.
    """

    @torch.no_grad()
    def _advance(self, keys: torch.Tensor, cached_frame=None) -> torch.Tensor:
        wm = self.wm
        act = torch.zeros(self.b, 1, C.N_PLAYERS, keys.shape[-1], device=keys.device)
        act[torch.arange(self.b, device=keys.device), 0, self.ego] = keys.float()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            z = wm._denoise_frame(
                act, self.caches, self.conditioned, compile_mode=self.compile_mode
            )
            frame = wm._finalize_frame(z.squeeze(1), self.previous)
            keep = frame if cached_frame is None else self._align(cached_frame.float())
            z_cache = wm.normalizer.normalize_abs(keep)[:, None]
            tau = torch.ones(self.b, 1, device=frame.device)
            _, caches = wm.trunk(z_cache, act, tau, kv_caches=self.caches, return_kv=True,
                                 conditioned=self.conditioned)  # fmt: skip
        self.caches = wm._roll_caches(caches)
        self.previous = keep
        return frame

    def _align(self, frame: torch.Tensor) -> torch.Tensor:
        out = frame.clone()
        for g in self.wm.quat_groups:
            dot = (out[:, g] * self.previous[:, g]).sum(-1, keepdim=True)
            out[:, g] = torch.where(dot < 0, -out[:, g], out[:, g])
        return out

    def step_keys(self, keys: torch.Tensor) -> torch.Tensor:
        return self._advance(keys)

    def step_teacher(self, keys: torch.Tensor, true_next: torch.Tensor) -> torch.Tensor:
        return self._advance(keys, cached_frame=true_next)
