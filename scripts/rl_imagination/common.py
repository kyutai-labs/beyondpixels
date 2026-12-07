"""Shared pieces of the imagination-RL illustration: the task, the observation, the action set and
the policy, defined once on the transition model's state layout so the world-model env
(wm_env.py) and the RocketSim env (rs_env.py) score a policy with the same code.

TASK ("reach the ball"). A start is a real moment of play from the corpus: 39 frames (3.9 s at 10
fps) of history and the frame after it, chosen with the ego car on the ground, 500-3000 uu from a
ball below 300 uu, every object inside the box the flat RocketSim arena models (at the start). The policy drives
the ego car (the lowest player_id, the car the transition model conditions on) for H = 30 frames
(3 s at 10 fps, each action held 100 ms). Reward, from the state alone:

    r_t = (d_{t-1} - d_t) / 1000            progress toward the ball (centre to centre, uu)
        + 1                                 once, the first frame with d_t < TOUCH_UU; the
                                            episode then ends (later rewards masked)

so a return is ~ (d_0 - TOUCH_UU)/1000 + 1 when the ball is reached and the progress made
otherwise. Success = the touch event. The same reward function runs on the 10 fps states either
env produces; RocketSim additionally reports its own car-ball contact (true hit).

ACTIONS. 36 discrete key combinations: throttle {W, none, S} x steer {A, none, D} x boost
{LShiftKey, none} x jump {Space, none}, as the corpus's 19-key vector (any-press over 100 ms, the
10 fps loader's amax) for the world model, and through the App E.2 key map
(scripts/rocketsim_validation/rocketsim_replay.controls) for RocketSim.
"""

from __future__ import annotations

import itertools
import math
import os
from pathlib import Path

import torch
from torch import nn

from data.physical_states import PhysicalStateSpec

ROOT = Path(os.environ.get("RLIMAG_ROOT", f"{os.environ.get('LOG_ROOT', 'runs')}/rl_imagination"))
PYDEPS = (
    ROOT / "pydeps"
)  # rocketsim==2.2.1, installed with `uv pip install --target` (no venv change)

FPS = 10
N_CONTEXT = 39  # = the ladder's context_length: the KV window is full from the first step
HORIZON = 30  # 3 s
TOUCH_UU = 200.0
N_PLAYERS = 4

VALID_KEYS = [
    "W", "A", "S", "D", "Q", "E", "Space", "LShiftKey", "LControlKey", "LButton", "RButton",
    "Tab", "XButton2", "MButton", "Back", "D1", "XButton1", "C", "D2",
]  # fmt: skip
MODEL_SPEC = PhysicalStateSpec(("cars.is_local", "cars.player_id"))
NAMES = MODEL_SPEC.field_names
STATE_DIM = len(NAMES)  # 117


def col(name: str) -> int:
    return NAMES.index(name)


def car_cols(slot: int, field: str, comps: str = "") -> list[int]:
    if not comps:
        return [col(f"cars.{slot}.{field}")]
    return [col(f"cars.{slot}.{field}.{c}") for c in comps]


BALL_POS = [col(f"ball.location.{c}") for c in "xyz"]
BALL_VEL = [col(f"ball.velocity.{c}") for c in "xyz"]
CAR_DIM = 25
CAR0 = col("cars.0.team")
assert col("cars.1.team") - CAR0 == CAR_DIM
# offsets inside one car block
OFF = {
    name: col(f"cars.0.{name}") - CAR0
    for name in (
        "team", "location.x", "velocity.x", "rotation.x", "angular_velocity.x", "boost_amount",
        "is_on_ground", "is_supersonic", "is_demolished", "has_jumped", "has_double_jumped",
        "has_flip", "is_dodging", "jump_time", "dodge_time", "is_on_wall",
    )
}  # fmt: skip


# --- actions -------------------------------------------------------------------------------
ACTIONS: list[dict[str, int]] = [
    {"throttle": t, "steer": s, "boost": b, "jump": j}
    for t, s, b, j in itertools.product((1, 0, -1), (-1, 0, 1), (0, 1), (0, 1))
]
N_ACTIONS = len(ACTIONS)


def action_keys(a: dict[str, int]) -> list[str]:
    keys = []
    keys += ["W"] if a["throttle"] > 0 else ["S"] if a["throttle"] < 0 else []
    keys += ["A"] if a["steer"] < 0 else ["D"] if a["steer"] > 0 else []
    keys += ["LShiftKey"] if a["boost"] else []
    keys += ["Space"] if a["jump"] else []
    return keys


ACTION_TABLE = torch.zeros(N_ACTIONS, len(VALID_KEYS))
for _i, _a in enumerate(ACTIONS):
    for _k in action_keys(_a):
        ACTION_TABLE[_i, VALID_KEYS.index(_k)] = 1.0
KEYS_OF_ACTION = [action_keys(a) for a in ACTIONS]
SCRIPTED_FORWARD_BOOST = ACTIONS.index({"throttle": 1, "steer": 0, "boost": 1, "jump": 0})


# --- state -> ego / ball -------------------------------------------------------------------
def ego_block(state: torch.Tensor, ego_slot: torch.Tensor) -> torch.Tensor:
    """(B, D) model-layout states, (B,) slots -> (B, CAR_DIM) the ego car's block."""
    cars = state[:, CAR0 : CAR0 + N_PLAYERS * CAR_DIM].reshape(-1, N_PLAYERS, CAR_DIM)
    return cars[torch.arange(len(state), device=state.device), ego_slot]


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """(..., 4) [x, y, z, w] -> (..., 3, 3) with columns forward, right, up (RocketSim's RotMat,
    rocketsim_replay.quat_to_mat)."""
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    x, y, z, w = q.unbind(-1)
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def ball_distance(state: torch.Tensor, ego_slot: torch.Tensor) -> torch.Tensor:
    ego = ego_block(state, ego_slot)
    p = ego[:, OFF["location.x"] : OFF["location.x"] + 3]
    return (state[:, BALL_POS] - p).norm(dim=-1)


OBS_DIM = 23


def observe(state: torch.Tensor, ego_slot: torch.Tensor) -> torch.Tensor:
    """(B, D) model-layout states -> (B, OBS_DIM) ego-centric features."""
    state = state.float()
    ego = ego_block(state, ego_slot)
    pos = ego[:, OFF["location.x"] : OFF["location.x"] + 3]
    vel = ego[:, OFF["velocity.x"] : OFF["velocity.x"] + 3]
    rot = quat_to_mat(ego[:, OFF["rotation.x"] : OFF["rotation.x"] + 4])  # (B, 3, 3)
    ang = ego[:, OFF["angular_velocity.x"] : OFF["angular_velocity.x"] + 3]
    ball_p, ball_v = state[:, BALL_POS], state[:, BALL_VEL]
    local = lambda v: torch.einsum("bij,bi->bj", rot, v)  # R^T v: (forward, right, up) parts
    rel = ball_p - pos
    dist = rel.norm(dim=-1, keepdim=True)
    feats = [
        local(rel) / 2000.0,
        local(ball_v - vel) / 2000.0,
        local(vel) / 2300.0,
        local(ang) / 5.5,
        rot[:, 2, :],  # z of forward, right, up
        pos / torch.tensor([4096.0, 5120.0, 2044.0], device=state.device),
        ball_p[:, 2:3] / 1000.0,
        ego[:, OFF["boost_amount"] : OFF["boost_amount"] + 1],
        ego[:, OFF["is_on_ground"] : OFF["is_on_ground"] + 1],
        ego[:, OFF["has_flip"] : OFF["has_flip"] + 1],
        dist / 3000.0,
    ]
    out = torch.cat(feats, dim=-1)
    assert out.shape[-1] == OBS_DIM
    return out.clamp(-10, 10)


def step_reward(d_prev: torch.Tensor, d: torch.Tensor, alive: torch.Tensor):
    """-> (reward, touched) for one frame; `alive` masks envs whose episode already ended."""
    touched = alive & (d < TOUCH_UU)
    r = ((d_prev - d) / 1000.0).clamp(-1, 1) + touched.float()
    return r * alive.float(), touched


def scripted_action(state: torch.Tensor, ego_slot: torch.Tensor) -> torch.Tensor:
    """Drive at the ball: steer toward it, boost when roughly facing it, never jump."""
    obs = observe(state, ego_slot)
    fwd, right = obs[:, 0], obs[:, 1]
    angle = torch.atan2(right, fwd)
    steer = torch.where(angle > 0.1, 1, torch.where(angle < -0.1, -1, 0))
    boost = (angle.abs() < 0.5).long()
    idx = []
    for s, b in zip(steer.tolist(), boost.tolist()):
        idx.append(ACTIONS.index({"throttle": 1, "steer": s, "boost": b, "jump": 0}))
    return torch.tensor(idx, device=state.device)


# --- policy --------------------------------------------------------------------------------
class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, hidden: int = 256):
        super().__init__()

        def net(out: int, gain: float) -> nn.Sequential:
            layers = nn.Sequential(
                nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                nn.Linear(hidden, out),
            )  # fmt: skip
            for m in layers:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, math.sqrt(2))
                    nn.init.zeros_(m.bias)
            nn.init.orthogonal_(layers[-1].weight, gain)
            return layers

        self.pi = net(N_ACTIONS, 0.01)
        self.v = net(1, 1.0)

    def dist(self, obs: torch.Tensor) -> torch.distributions.Categorical:
        return torch.distributions.Categorical(logits=self.pi(obs))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.v(obs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, greedy: bool = False) -> torch.Tensor:
        d = self.dist(obs)
        return d.probs.argmax(-1) if greedy else d.sample()
