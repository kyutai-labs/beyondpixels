"""Shared pieces of the ViZDoom imagination-RL study: the state layout, the two tasks, the
observation, the action set, the policy and the scripted baselines, defined once on the
transition model's state layout so the world-model env (wm_env.py, GPU) and the real ViZDoom env
(real_env.py, CPU workers) score a policy with the same code.

Clock. The transition model runs at every 2nd dataset frame ("10 fps" = 8.75 Hz real). One policy
step = one model step = 2 dataset frames = 4 engine tics (114 ms), the keys held throughout.

STATE. vizdoom_v1 records flattened as the models read them (game.time excluded): game.n_players,
the ego's HUD block, 12 projectile slots, 8 nearest items (sorted by distance to the ego), 9 player
slots (slot 0 = the ego). The real env builds the same vector from the engine (players after the
ego in object-id order: the observation never depends on slot identity).

TASKS (start = a real moment of play, 39 frames of model context + the frame after; the ego alive):
  nav     pick up the TARGET: the nearest health or armor item the ego can take at the start
          (health items below 100 health, armor below 100 armor), 96-640 units away, that no
          tracked player has walked over in the last 35 s (picked items respawn after 30 s and
          stay in the object list while hidden, so availability is read off the history).
          H = 35 steps (4.0 s). r_t = (d_{t-1} - d_t)/256 (2D distance to the target, clipped to
          +-1) + 1 on success, which ends the episode. Success: the ego's path passes within
          PICK_R of the target and the HUD counter of its kind (health / armor) goes up on that
          step or the next. (Ammo items are left out: the state only carries the selected weapon's ammo.)
  combat  frag an enemy: the start has a live enemy within 768 units in static line of sight and
          the ego has ammo. H = 44 steps (5.0 s). r_t = 0.05 * aim_t + 0.02 * fire-while-aimed
          + 1 on a frag (ego.frags increases), which ends the episode; aim_t = cos of the bearing
          to the nearest live enemy in static line of sight (0 if none). Success: a frag. The
          real engine also reports damage dealt (DAMAGECOUNT), which the state does not carry.
  Both: the ego's death ends the episode (failure).

ACTIONS. 54 discrete key combinations, SPEED (run) always held: forward {fwd, none, back} x strafe
{none, right, left} x turn {none, left, right} x attack {no, yes}; no USE, no weapon switch.

OBSERVATION (90 floats): the ego's HUD and velocity, 16 wall-distance rays from the map's static
blocking lines, the target block (nav: the target spot; combat: the nearest live enemy), the 3
nearest live enemies and the 4 nearest items in the ego frame, the fraction of time left.
"""

from __future__ import annotations

import itertools
import json
import math
import os
from pathlib import Path

import torch
from torch import nn

ROOT = Path(
    os.environ.get(
        "VIZDOOM_RL_ROOT", f"{os.environ.get('LOG_ROOT', 'runs')}/vizdoom/rl_imagination"
    )
)
MAPS_DIR = (
    Path(os.environ.get("VIZDOOM_DATA", f"{os.environ.get('DATA_ROOT', 'data')}/vizdoom_v1"))
    / "raw/gen1/maps"
)
MAPS = [
    "map01", "map02", "map04", "map05", "map06", "map07", "map08", "map09", "map10", "map13",
    "map14", "map15", "map17", "map25",
]  # fmt: skip
STRIDE = 2  # dataset frames per model step
TICS = 4  # engine tics per model step
N_CONTEXT = 39
HORIZON = {"nav": 35, "combat": 44}
PICK_R = 48.0  # closest approach of the ego's path to the target (pickup: boxes touch at 36)
NAV_D = (96.0, 640.0)
COMBAT_D = 768.0

# --- the state layout (= PhysicalStateSpec(exclude=["game.time"], schema="vizdoom_v1")) ---------
_XYZ = ("x", "y", "z")
GROUPS = [
    ("game", None, [("n_players", None)]),
    (
        "ego",
        None,
        [
            ("health", None),
            ("armor", None),
            ("ammo", None),
            ("frags", None),
            ("deaths", None),
            ("attack_ready", None),
            ("dead", None),
            ("damage_taken", None),
            *[(f"weapon_{k}", None) for k in range(1, 8)],
        ],
    ),  # fmt: skip
    (
        "projectiles",
        12,
        [
            ("present", None),
            ("rocket", None),
            ("plasma", None),
            ("bfg", None),
            ("location", _XYZ),
            ("velocity", _XYZ),
        ],
    ),  # fmt: skip
    (
        "items",
        8,
        [
            ("present", None),
            ("health", None),
            ("armor", None),
            ("ammo", None),
            ("weapon", None),
            ("powerup", None),
            ("location", _XYZ),
        ],
    ),  # fmt: skip
    (
        "players",
        9,
        [
            ("present", None),
            ("alive", None),
            ("just_respawned", None),
            ("location", _XYZ),
            ("velocity", _XYZ),
            ("yaw", ("c", "s")),
            ("color", ("r", "g", "b")),
        ],
    ),  # fmt: skip
]


def _names() -> list[str]:
    out = []
    for group, n, fields in GROUPS:
        for slot in [f"{group}.{i}" for i in range(n)] if n else [group]:
            for name, comps in fields:
                out += (
                    [f"{slot}.{name}"] if comps is None else [f"{slot}.{name}.{c}" for c in comps]
                )
    return out


NAMES = _names()
D = len(NAMES)
assert D == 334, D
COL = {n: i for i, n in enumerate(NAMES)}


def record_to_row(rec: dict) -> list[float]:
    """A dataset/engine record -> the model-layout row (PhysicalStateSpec._row for vizdoom_v1)."""
    row = []
    for group, n, fields in GROUPS:
        entries = rec[group] if n else [rec[group]]
        for e in entries:
            for name, comps in fields:
                v = e[name]
                row += [float(v)] if comps is None else [float(v[c]) for c in comps]
    return row


EGO = {f: COL[f"ego.{f}"] for f in ("health", "armor", "ammo", "frags", "dead", "attack_ready")}
WEAPONS = [COL[f"ego.weapon_{k}"] for k in range(1, 8)]
P_PRESENT = [COL[f"players.{k}.present"] for k in range(9)]
P_ALIVE = [COL[f"players.{k}.alive"] for k in range(9)]
P_LOC = [[COL[f"players.{k}.location.{c}"] for c in _XYZ] for k in range(9)]
P_VEL = [[COL[f"players.{k}.velocity.{c}"] for c in _XYZ] for k in range(9)]
P_YAW = [[COL[f"players.{k}.yaw.{c}"] for c in "cs"] for k in range(9)]
I_PRESENT = [COL[f"items.{k}.present"] for k in range(8)]
I_KIND = [
    [COL[f"items.{k}.{c}"] for c in ("health", "armor", "ammo", "weapon", "powerup")]
    for k in range(8)
]
I_LOC = [[COL[f"items.{k}.location.{c}"] for c in _XYZ] for k in range(8)]
KINDS = ("health", "armor", "ammo")


# --- actions ------------------------------------------------------------------------------
BUTTONS = [
    "MOVE_FORWARD", "MOVE_BACKWARD", "MOVE_RIGHT", "MOVE_LEFT", "TURN_LEFT", "TURN_RIGHT",
    "ATTACK", "SPEED", "USE", "SELECT_NEXT_WEAPON", "SELECT_PREV_WEAPON",
]  # fmt: skip
ACTIONS = list(
    itertools.product((1, 0, -1), (0, 1, -1), (0, 1, -1), (0, 1))
)  # fwd, strafe R, turn L, atk
N_ACTIONS = len(ACTIONS)


def action_buttons(a) -> list[float]:
    fwd, strafe, turn, atk = a
    b = dict.fromkeys(BUTTONS, 0.0)
    b["SPEED"] = 1.0
    if fwd > 0:
        b["MOVE_FORWARD"] = 1.0
    elif fwd < 0:
        b["MOVE_BACKWARD"] = 1.0
    if strafe > 0:
        b["MOVE_RIGHT"] = 1.0
    elif strafe < 0:
        b["MOVE_LEFT"] = 1.0
    if turn > 0:
        b["TURN_LEFT"] = 1.0
    elif turn < 0:
        b["TURN_RIGHT"] = 1.0
    b["ATTACK"] = float(atk)
    return [b[k] for k in BUTTONS]


ACTION_TABLE = torch.tensor([action_buttons(a) for a in ACTIONS])  # (54, 11)
ACTION_INDEX = {a: i for i, a in enumerate(ACTIONS)}


# --- map geometry ---------------------------------------------------------------------------
class MapGeometry:
    """The 14 maps' blocking lines (deduplicated), padded into one (n_maps, L, 4) tensor."""

    def __init__(self, device="cpu"):
        segs = []
        for m in MAPS:
            g = json.load(open(MAPS_DIR / f"{m}.json"))
            seen = set()
            lines = []
            for x1, y1, x2, y2, blocking, _ in g["lines"]:
                if not blocking:
                    continue
                k = tuple(sorted([(x1, y1), (x2, y2)]))
                if k in seen:
                    continue
                seen.add(k)
                lines.append((x1, y1, x2, y2))
            segs.append(torch.tensor(lines, dtype=torch.float32))
        n = max(len(s) for s in segs)
        self.lines = torch.full((len(MAPS), n, 4), 1e6)
        for i, s in enumerate(segs):
            self.lines[i, : len(s)] = s
            self.lines[i, len(s) :, 2:] = 1e6 + 1  # degenerate far segments: never hit
        self.lines = self.lines.to(device)

    def to(self, device):
        self.lines = self.lines.to(device)
        return self

    def _hits(self, map_id, o, d):
        """Ray (o (B, R, 2), d (B, R, 2) unnormalised) vs the map's lines -> (B, R) the smallest
        t >= 0 along d at which a blocking line is crossed (inf if none)."""
        seg = self.lines[map_id]  # (B, L, 4)
        p, q = seg[:, None, :, :2], seg[:, None, :, 2:]  # (B, 1, L, 2)
        e = q - p
        o, d = o[:, :, None], d[:, :, None]  # (B, R, 1, 2)
        cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]  # noqa: E731
        den = cross(d, e)
        w = p - o
        t = cross(w, e) / den
        u = cross(w, d) / den
        ok = (den.abs() > 1e-9) & (t >= 0) & (u >= 0) & (u <= 1)
        return torch.where(ok, t, torch.full_like(t, math.inf)).amin(-1)

    def rays(self, map_id, pos, yaw, n: int = 16, max_d: float = 1024.0):
        """(B,) map ids, (B, 2) positions, (B,) yaw (rad) -> (B, n) wall distances / max_d."""
        ang = yaw[:, None] + torch.arange(n, device=pos.device) * (2 * math.pi / n)
        d = torch.stack([ang.cos(), ang.sin()], -1)  # unit
        t = self._hits(map_id, pos[:, None].expand(-1, n, -1), d)
        return (t / max_d).clamp(max=1.0)

    def los(self, map_id, a, b):
        """(B,) map ids, (B, K, 2) from, (B, K, 2) to -> (B, K) bool: no blocking line between."""
        t = self._hits(map_id, a, b - a)
        return t > 1.0


# --- state features ----------------------------------------------------------------------------
def ego_pose(s):
    pos = s[:, P_LOC[0][:2]]
    yc, ys = s[:, P_YAW[0][0]], s[:, P_YAW[0][1]]
    return pos, torch.atan2(ys, yc)


def to_ego(v, yaw):
    """(B, K, 2) world vectors -> ego frame (forward, left)."""
    c, s = yaw.cos()[:, None], yaw.sin()[:, None]
    return torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], -1)


def enemies(s):
    """(B, 8, 2) positions, (B, 8, 2) velocities, (B, 8) live mask of the non-ego slots."""
    loc = s[:, [c for k in range(1, 9) for c in P_LOC[k][:2]]].view(-1, 8, 2)
    vel = s[:, [c for k in range(1, 9) for c in P_VEL[k][:2]]].view(-1, 8, 2)
    live = (s[:, P_PRESENT[1:]] > 0.5) & (s[:, P_ALIVE[1:]] > 0.5)
    return loc, vel, live


def items(s):
    loc = s[:, [c for k in range(8) for c in I_LOC[k][:2]]].view(-1, 8, 2)
    kind = s[:, [c for k in range(8) for c in I_KIND[k]]].view(-1, 8, 5)
    present = s[:, I_PRESENT] > 0.5
    return loc, kind, present


def nearest_enemy(s, geo: MapGeometry, map_id):
    """-> (B, 2) position, (B,) distance (inf if none), (B,) static LOS, (B, 8) los of each slot."""
    pos, _ = ego_pose(s)
    loc, _, live = enemies(s)
    d = (loc - pos[:, None]).norm(dim=-1)
    los = geo.los(map_id, pos[:, None].expand(-1, 8, -1), loc) & live
    d_los = torch.where(los, d, torch.full_like(d, math.inf))
    k = d_los.argmin(-1)
    ar = torch.arange(len(s), device=s.device)
    return loc[ar, k], d_los[ar, k], los[ar, k], los


class Task:
    """Per-episode task state: the start's target and baselines; reward/success per step."""

    def __init__(self, name: str, geo: MapGeometry):
        assert name in HORIZON
        self.name, self.geo, self.H = name, geo, HORIZON[name]

    def reset(self, s0, map_id, target=None):
        """s0 (B, D) start state; target (B, 3) nav [x, y, kind index] from the start set."""
        self.map_id = map_id
        self.frags0 = s0[:, EGO["frags"]].clone()
        self.target = target
        self.prev_d = self._dist(s0)
        self.prev_pos = ego_pose(s0)[0]
        self.prev_hp, self.prev_ar = s0[:, EGO["health"]].clone(), s0[:, EGO["armor"]].clone()
        b = len(s0)
        self.alive = torch.ones(b, dtype=torch.bool, device=s0.device)
        self.success = torch.zeros(b, dtype=torch.bool, device=s0.device)
        self.died = torch.zeros(b, dtype=torch.bool, device=s0.device)
        self.reached = torch.zeros(b, dtype=torch.bool, device=s0.device)  # nav: path within PICK_R
        self.near_prev = torch.zeros(b, dtype=torch.bool, device=s0.device)

    def _dist(self, s):
        if self.name != "nav":
            return None
        pos, _ = ego_pose(s)
        return (self.target[:, :2] - pos).norm(dim=-1)

    def target_present(self, s):
        loc, kind, present = items(s)
        k = self.target[:, 2].long()
        same = kind.gather(2, k[:, None, None].expand(-1, 8, 1)).squeeze(-1)
        near = (loc - self.target[:, None, :2]).norm(dim=-1) < 20.0
        return (present & (same > 0.5) & near).any(-1)

    def step(self, s, action_ids):
        """-> (reward (B,), done (B,)) for the frame s reached by `action_ids`; masks finished envs."""
        alive0 = self.alive.clone()
        dead = s[:, EGO["dead"]] > 0.5
        if self.name == "nav":
            d = self._dist(s)
            pos = ego_pose(s)[0]
            # closest approach to the target over the step's straight path (a running ego covers
            # ~65 units a step, so the frame after a pickup can already be past the spot)
            seg = pos - self.prev_pos
            u = ((self.target[:, :2] - self.prev_pos) * seg).sum(-1) / seg.pow(2).sum(-1).clamp_min(
                1e-6
            )
            closest = (self.prev_pos + u.clamp(0, 1)[:, None] * seg - self.target[:, :2]).norm(
                dim=-1
            )
            # picked up = the HUD counter of the target's kind went up on that step. (Picked items
            # are hidden, not removed, until they respawn: the item list never changes on a pickup.)
            kind = self.target[:, 2].long()
            hp, ar = s[:, EGO["health"]], s[:, EGO["armor"]]
            gain = torch.where(kind == 0, hp > self.prev_hp + 0.5, ar > self.prev_ar + 0.5)
            near = closest < PICK_R
            # the counter may tick one step after the pass in a model's imagined frames
            got = (near | self.near_prev) & gain & ~dead
            self.reached |= near & alive0
            self.near_prev = near
            self.prev_hp, self.prev_ar = hp, ar
            r = ((self.prev_d - d) / 256.0).clamp(-1, 1) + got.float()
            self.prev_d = d
            self.prev_pos = pos
        else:
            frag = s[:, EGO["frags"]] - self.frags0 > 0.5
            tgt, dist, los, _ = nearest_enemy(s, self.geo, self.map_id)
            pos, yaw = ego_pose(s)
            rel = to_ego((tgt - pos)[:, None], yaw)[:, 0]
            cosb = rel[:, 0] / rel.norm(dim=-1).clamp_min(1e-6)
            aim = torch.where(los & torch.isfinite(dist), cosb, torch.zeros_like(cosb))
            fire = ACTION_TABLE.to(s.device)[action_ids][:, BUTTONS.index("ATTACK")]
            r = 0.05 * aim + 0.02 * fire * (aim > 0.97).float() + frag.float()
            got = frag
        got = got & alive0
        self.success |= got
        self.died |= dead & alive0 & ~got
        r = r * alive0.float()
        done = got | dead
        self.alive &= ~done
        return r, done & alive0


def observe(s, task: Task, t: int):
    """(B, D) model-layout states -> (B, OBS_DIM) policy features."""
    s = torch.nan_to_num(s.float())
    b = len(s)
    dev = s.device
    pos, yaw = ego_pose(s)
    ego = torch.stack(
        [s[:, EGO["health"]] / 100, s[:, EGO["armor"]] / 100, s[:, EGO["ammo"]] / 100,
         s[:, EGO["attack_ready"]], (s[:, EGO["frags"]] - task.frags0).clamp(-2, 2)], -1,
    )  # fmt: skip
    vel = to_ego(s[:, P_VEL[0][:2]][:, None], yaw)[:, 0] / 20.0
    feats = [ego, s[:, WEAPONS], vel]
    feats.append(task.geo.rays(task.map_id, pos, yaw))
    loc, evel, live = enemies(s)
    rel = to_ego(loc - pos[:, None], yaw)  # (B, 8, 2)
    d = rel.norm(dim=-1)
    los = task.geo.los(task.map_id, pos[:, None].expand(-1, 8, -1), loc) & live
    # target block
    if task.name == "nav":
        trel = to_ego((task.target[:, :2] - pos)[:, None], yaw)[:, 0]
        tlos = task.geo.los(task.map_id, pos[:, None], task.target[:, None, :2])[:, 0]
        tpres = task.target_present(s)
    else:
        dd = torch.where(los, d, torch.full_like(d, math.inf))
        k = dd.argmin(-1)
        trel = rel[torch.arange(b, device=dev), k]
        tlos = torch.isfinite(dd.min(-1).values)
        tpres = tlos
        trel = torch.where(tlos[:, None], trel, torch.zeros_like(trel))
    tdist = trel.norm(dim=-1, keepdim=True)
    feats += [
        trel / 1024.0, tdist / 1024.0, trel / tdist.clamp_min(1e-3),
        tlos.float()[:, None], tpres.float()[:, None],
    ]  # fmt: skip
    # 3 nearest live enemies
    dl = torch.where(live, d, torch.full_like(d, 1e4))
    order = dl.argsort(-1)[:, :3]
    g = lambda x: x.gather(
        1, order if x.dim() == 2 else order[..., None].expand(-1, -1, x.shape[-1])
    )  # noqa: E731
    er, ed, el, ev, eok = g(rel), g(d), g(los.float()), g(to_ego(evel, yaw)), g(live.float())
    efeat = torch.cat(
        [er / 1024.0, (ed / 1024.0)[..., None], er / ed[..., None].clamp_min(1e-3), el[..., None],
         ev / 20.0], -1,
    ) * eok[..., None]  # fmt: skip
    feats.append(efeat.flatten(1))
    # 4 nearest items (the state keeps them sorted by distance)
    iloc, ikind, ipres = items(s)
    irel = to_ego(iloc[:, :4] - pos[:, None], yaw)
    idist = irel.norm(dim=-1, keepdim=True)
    ifeat = torch.cat([irel / 1024.0, idist / 1024.0, ikind[:, :4, :4]], -1) * ipres[:, :4, None]
    feats.append(ifeat.flatten(1))
    feats.append(torch.full((b, 1), 1.0 - t / task.H, device=dev))
    out = torch.cat(feats, -1)
    assert out.shape[-1] == OBS_DIM, out.shape
    return out.clamp(-10, 10)


OBS_DIM = 5 + 7 + 2 + 16 + 7 + 24 + 28 + 1  # 90


# --- policies ---------------------------------------------------------------------------------
class Policy(nn.Module):
    """The RL study's actor-critic: two tanh MLPs (256 x 2), orthogonal init."""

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

    def value(self, obs):
        return self.v(obs).squeeze(-1)


def sample(logits, gen=None, greedy=False):
    if greedy:
        return logits.argmax(-1)
    probs = torch.softmax(logits.float(), -1)
    return torch.multinomial(probs, 1, generator=gen).squeeze(-1)


def scripted(s, task: Task, t: int, gen=None) -> torch.Tensor:
    """Task-specific scripted policy on the state (static-geometry aware, no wallhack aim).

    nav:    turn toward the target (turn when the bearing is > 15 deg), run forward when it is
            within 45 deg; strafe away from a wall closer than 48 units on either side.
    combat: turn toward the nearest live enemy in line of sight (else the nearest live enemy),
            fire when within 6 deg and in line of sight, advance while farther than 320 units,
            back off when closer than 160, strafe in a direction that flips every 1 s.
    """
    obs = observe(s, task, t)
    b = len(s)
    if task.name == "nav":
        trel = obs[:, 30:32]
    else:
        pos, yaw = ego_pose(s)
        loc, _, live = enemies(s)
        tgt, dist, los, _ = nearest_enemy(s, task.geo, task.map_id)
        d_any = torch.where(
            live, (loc - pos[:, None]).norm(dim=-1), torch.full_like(live, 1e9, dtype=torch.float)
        )
        anyk = d_any.argmin(-1)
        fallback = loc[torch.arange(b, device=s.device), anyk]
        tgt = torch.where(torch.isfinite(dist)[:, None], tgt, fallback)
        trel = to_ego((tgt - pos)[:, None], yaw)[:, 0] / 1024.0
    bearing = torch.atan2(trel[:, 1], trel[:, 0])  # > 0: target to the left
    dist = trel.norm(dim=-1) * 1024.0
    turn = torch.where(
        bearing > math.radians(10), 1, torch.where(bearing < -math.radians(10), -1, 0)
    )
    out = []
    rays = obs[:, 14:30] * 1024.0  # ray 4 = left (90 deg), ray 12 = right
    for i in range(b):
        tr = int(turn[i])
        if task.name == "nav":
            fwd = 1 if abs(float(bearing[i])) < math.radians(45) else 0
            atk = 0
            strafe = 0
            if rays[i, 4] < 48:
                strafe = 1
            elif rays[i, 12] < 48:
                strafe = -1
        else:
            los_i = bool(obs[i, 35] > 0.5)
            aimed = abs(float(bearing[i])) < math.radians(6)
            atk = int(los_i and aimed)
            fwd = 1 if dist[i] > 320 else (-1 if dist[i] < 160 else 0)
            strafe = 1 if (t // 9) % 2 == 0 else -1
            if abs(float(bearing[i])) < math.radians(3):
                tr = 0
        out.append(ACTION_INDEX[(fwd, strafe, tr, atk)])
    return torch.tensor(out, device=s.device)
