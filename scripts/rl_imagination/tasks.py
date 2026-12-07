"""Tasks for the imagination-RL study: reward and success, computed from states alike in a world model
and in RocketSim.

    reach   the original task (common.py): progress toward the ball + 1 at the first touch
            (centre distance < TOUCH_UU), which ends the episode.
    direct  directional hit: touch the ball and send it toward the opponent's end of the arena
            (+y for the blue team, -y for orange).
    power   power shot: touch the ball and make it fast.

For `direct` and `power` the approach is shaped as in `reach` (at half weight), the touch is worth
+1, and K = 2 frames (0.2 s) after the touch the ball's velocity is scored and the episode ends:

    direct  + clip(v_toward / 1000, -1, 3)      v_toward = ball velocity along the target direction
    power   + clip(|v| / 1000, 0, 4)

Success, in the world model, is the distance touch followed by the scored quantity above a threshold
(direct: v_toward > DIRECT_THR; power: |v| > POWER_THR) 0.2 s later. In RocketSim it is the same with
the simulator's own car-ball contact event in place of the distance touch, the ball's velocity read
0.2 s after the contact. Several thresholds are reported, the headline one being the constant.
"""

from __future__ import annotations

import common as C
import torch

MEASURE_K = 2  # frames after the touch at which the ball velocity is scored
DIRECT_THR = 1000.0  # uu/s toward the target
POWER_THR = 2500.0  # uu/s ball speed
THRESHOLDS = {"direct": (500.0, 1000.0, 1500.0), "power": (1500.0, 2500.0, 3500.0)}


def ego_team(state: torch.Tensor, ego: torch.Tensor) -> torch.Tensor:
    return C.ego_block(state, ego)[:, C.OFF["team"]].round()


def target_dir(state: torch.Tensor, ego: torch.Tensor) -> torch.Tensor:
    """(B, 3) unit vector toward the opponent's end: +y for blue (team 0), -y for orange."""
    sign = 1.0 - 2.0 * ego_team(state, ego)
    out = torch.zeros(len(state), 3, device=state.device)
    out[:, 1] = sign
    return out


class Reach:
    name = "reach"
    extra_obs = 0

    def extra(self, s, ego):
        return s.new_zeros(len(s), 0)

    def reset(self, s0, ego):
        n, dev = len(s0), s0.device
        self.d_prev = C.ball_distance(s0, ego)
        self.alive = torch.ones(n, dtype=torch.bool, device=dev)
        self.touched = torch.zeros(n, dtype=torch.bool, device=dev)
        self.real_contact = torch.zeros(n, dtype=torch.bool, device=dev)

    def step(self, t, s, ego, hit=None):
        d = C.ball_distance(s, ego)
        r, touched = C.step_reward(self.d_prev, d, self.alive)
        self.touched |= touched
        valid = self.alive.clone()
        self.alive &= ~touched
        self.d_prev = d
        if hit is not None:
            self.real_contact = hit.to(s.device)
        return r, touched, valid

    def results(self) -> dict:
        return {"success": self.touched, "touch": self.touched, "real_success": self.real_contact,
                "real_contact": self.real_contact}  # fmt: skip


class Strike:
    """`direct` or `power` (module docstring)."""

    extra_obs = 3  # the target direction in the car's frame

    def __init__(self, kind: str):
        assert kind in ("direct", "power")
        self.name = kind
        self.thr = DIRECT_THR if kind == "direct" else POWER_THR

    def extra(self, s, ego):
        rot = C.quat_to_mat(C.ego_block(s, ego)[:, C.OFF["rotation.x"] : C.OFF["rotation.x"] + 4])
        return torch.einsum("bij,bi->bj", rot, target_dir(s, ego))

    def value(self, s, ego):
        v = s[:, C.BALL_VEL]
        if self.name == "direct":
            return (v * target_dir(s, ego)).sum(-1)
        return v.norm(dim=-1)

    def term(self, val):
        if self.name == "direct":
            return (val / 1000.0).clamp(-1, 3)
        return (val / 1000.0).clamp(0, 4)

    def reset(self, s0, ego):
        n, dev = len(s0), s0.device
        self.d_prev = C.ball_distance(s0, ego)
        self.alive = torch.ones(n, dtype=torch.bool, device=dev)
        self.phase = torch.zeros(n, dtype=torch.long, device=dev)  # 0 approach, 1 after the touch
        self.k = torch.zeros(n, dtype=torch.long, device=dev)
        self.touched = torch.zeros(n, dtype=torch.bool, device=dev)
        self.val = torch.full((n,), float("nan"), device=dev)
        # RocketSim's own contact event, and the ball velocity MEASURE_K frames after it
        self.real_contact = torch.zeros(n, dtype=torch.bool, device=dev)
        self.real_k = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.real_val = torch.full((n,), float("nan"), device=dev)

    def step(self, t, s, ego, hit=None):
        last = t == C.HORIZON - 1
        valid = self.alive.clone()
        d = C.ball_distance(s, ego)
        r = torch.zeros(len(s), device=s.device)
        approach = self.alive & (self.phase == 0)
        r += 0.5 * ((self.d_prev - d) / 1000.0).clamp(-1, 1) * approach.float()
        new = approach & (d < C.TOUCH_UU)
        r += new.float()
        self.touched |= new
        self.phase = torch.where(new, torch.ones_like(self.phase), self.phase)
        after = self.alive & (self.phase == 1) & ~new
        self.k = torch.where(after, self.k + 1, self.k)
        measure = self.alive & (self.phase == 1) & ((self.k >= MEASURE_K) | last)
        val = self.value(s, ego)
        r += torch.where(measure, self.term(val), torch.zeros_like(r))
        self.val = torch.where(measure, val, self.val)
        done = measure | (self.alive & last)
        self.alive &= ~done
        self.d_prev = d
        if hit is not None:
            hit = hit.to(s.device)
            first = hit & ~self.real_contact
            self.real_contact |= hit
            self.real_k = torch.where(first, torch.zeros_like(self.real_k), self.real_k)
            counting = self.real_contact & ~first & torch.isnan(self.real_val)
            self.real_k = torch.where(counting, self.real_k + 1, self.real_k)
            take = (
                self.real_contact & torch.isnan(self.real_val) & ((self.real_k >= MEASURE_K) | last)
            )
            self.real_val = torch.where(take, val, self.real_val)
        return r * valid.float(), done, valid

    def results(self) -> dict:
        ok = self.touched & (torch.nan_to_num(self.val, -1e9) > self.thr)
        out = {"success": ok, "touch": self.touched, "value": self.val}
        out["real_contact"] = self.real_contact
        out["real_value"] = self.real_val
        out["real_success"] = self.real_contact & (torch.nan_to_num(self.real_val, -1e9) > self.thr)
        return out


def make(name: str):
    return Reach() if name == "reach" else Strike(name)
