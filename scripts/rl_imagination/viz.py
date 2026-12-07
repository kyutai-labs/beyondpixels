"""Top-down clips of learned policies (RocketSim and imagined rollouts), for the paper's page.

Two stages:

  collect  roll fixed and trained policies out on every held-out test start, in RocketSim and in
           the world model each was trained in, keeping per-frame states, keys and RocketSim's
           contact frame -> <ROOT>/viz/rollouts.pt
  render   mine those episodes for the behaviours worth showing (imagination vs reality, curved
           approaches, jumps, recoveries, the 13M model's optimism, random/scripted/learned from one
           start) and draw each as an mp4 -> <ROOT>/viz/*.mp4 + index.json

Each clip shows the last second of the start's real history (faded), then the 3-s episode, then
holds the last frame. Cars are boxes pointing along their heading (ego outlined in black), the
ball is a circle whose label gives its height, trails show the last second, and a HUD lights the
keys the ego holds. Positions are game units (uu); the frame is cropped to the action.

    python scripts/rl_imagination/viz.py collect
    python scripts/rl_imagination/viz.py render
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import common as C
import numpy as np
import torch
from train import Env, Policy, policy_obs, sample

OUT = C.ROOT / "viz"
RUNS = C.ROOT / "runs"
TEAM = {0: "#3987e5", 1: "#e8833a"}
HISTORY = 10  # context frames shown before the episode (1 s)
HOLD = 8  # frames the last image is held


# --- collect --------------------------------------------------------------------------------
def make_policy(name: str, device):
    if name == "random":
        return lambda s, e, t, g: torch.randint(
            0, C.N_ACTIONS, (len(s),), generator=g, device=s.device
        )
    if name == "scripted":
        return lambda s, e, t, g: C.scripted_action(s, e)
    pol = Policy().to(device)
    pol.load_state_dict(torch.load(name, map_location=device))
    return lambda s, e, t, g: sample(pol.pi(policy_obs(s, e, t)), g)


@torch.no_grad()
def record(env: Env, idx: torch.Tensor, act, seed: int) -> dict:
    torch.manual_seed(seed)
    gen = torch.Generator(device=env.device).manual_seed(seed)
    s = env.reset(idx)
    ego = env.ego
    states, actions, hits = [s.cpu()], [], []
    for t in range(C.HORIZON):
        a = act(s, ego, t, gen)
        s = env.step(a)
        states.append(s.cpu())
        actions.append(a.cpu())
        if env.kind == "rs":
            hits.append(torch.from_numpy(env.env.hit.copy()))
    out = {"states": torch.stack(states, 1), "actions": torch.stack(actions, 1)}
    if hits:
        out["hit"] = torch.stack(hits, 1)  # (n, H) cumulative contact flag
    return out


def collect(args):
    import fig3_transition_ladder

    from physical_world_model.model import PhysicalWorldModel

    device = torch.device("cuda")
    test = torch.load(C.ROOT / "starts_test.pt")
    n = len(test["states"])
    policies = {
        "random": "random",
        "scripted": "scripted",
        "w1024": str(RUNS / "w1024/seed0/policy_0250.pt"),
        "w256": str(RUNS / "w256/seed0/policy_0250.pt"),
    }
    rec = {
        "ego_slot": test["ego_slot"],
        "context": test["states"][:, C.N_CONTEXT - HISTORY - 1 : C.N_CONTEXT],
    }
    rs = Env("rs", test, n, device)
    for name, p in policies.items():
        rec[f"rs/{name}"] = record(rs, torch.arange(n), make_policy(p, device), seed=7)
        print("rs", name, rec[f"rs/{name}"]["hit"][:, -1].float().mean().item(), flush=True)
    # each trained policy imagined in its own model (and the 13M policy also in the 197M model)
    for width, names in ((1024, ["w1024", "w256"]), (256, ["w256", "w1024"])):
        wm = PhysicalWorldModel.load_from_checkpoint(
            fig3_transition_ladder.checkpoint(width), device=device
        ).eval()
        env = Env("wm", test, 1024, device, wm=wm)
        env.env.compile_mode = None
        for name in names:
            parts = [
                record(env, sub, make_policy(policies[name], device), seed=7)
                for sub in torch.arange(n).split(1024)
            ]
            rec[f"wm{width}/{name}"] = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
            print("wm", width, name, flush=True)
        del wm, env
        torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(rec, OUT / "rollouts.pt")


# --- episode statistics -----------------------------------------------------------------------
def ego_xyz(states, ego):  # (n, T, D), (n,) -> (n, T, 3)
    n, t, _ = states.shape
    flat = states.reshape(n * t, -1)
    e = C.ego_block(flat, ego.repeat_interleave(t))
    return e[:, C.OFF["location.x"] : C.OFF["location.x"] + 3].reshape(n, t, 3)


def dist(states, ego):
    return (states[..., C.BALL_POS] - ego_xyz(states, ego)).norm(dim=-1)


def first_touch(d: torch.Tensor) -> torch.Tensor:
    """(n, T) distances -> first frame index with d < TOUCH_UU, or -1."""
    hit = d < C.TOUCH_UU
    idx = hit.float().argmax(-1)
    return torch.where(hit.any(-1), idx, torch.full_like(idx, -1))


def first_hit(hit: torch.Tensor) -> torch.Tensor:
    idx = hit.float().argmax(-1) + 1  # hit[t] is after step t -> frame t + 1
    return torch.where(hit.any(-1), idx, torch.full_like(idx, -1))


def start_angle(states, ego):
    obs = C.observe(states[:, 0], ego)
    return torch.atan2(obs[:, 1], obs[:, 0]).abs()  # 0 = ball dead ahead, pi = behind


def _inside(states, ego) -> torch.Tensor:
    pos = torch.cat([states[..., C.BALL_POS][:, :, None], ego_xyz(states, ego)[:, :, None]], 2)
    return ((pos[..., 0].abs() < 3900) & (pos[..., 1].abs() < 4900)).all(-1).all(-1)


# --- render -----------------------------------------------------------------------------------
KEYS = [("W", 0), ("A", 1), ("S", 2), ("D", 3), ("boost", 7), ("jump", 6)]


def yaw_of(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def draw_panel(ax, ctx, states, actions, ego, frame, title, contact, faded_until):
    """One panel at `frame` (index into the concatenated history + episode)."""
    import matplotlib.patches as mp
    import matplotlib.transforms as mt

    seq = torch.cat([ctx, states], 0).numpy()  # (HISTORY + 1 + H, D) - the start frame twice
    seq = np.concatenate([seq[:HISTORY], seq[HISTORY + 1 :]], 0)  # drop the duplicate start
    f = min(frame, len(seq) - 1)
    ax.clear()
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_aspect("equal")
    ax.set_facecolor("#f6f6f3")
    ax.tick_params(labelsize=6, colors="#777")
    for spine in ax.spines.values():
        spine.set_color("#bbb")
    lo, hi = VIEW
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    # arena walls and goal mouths
    ax.add_patch(mp.Rectangle((-4096, -5120), 8192, 10240, fill=False, ec="#999", lw=1))
    for gy, team in ((-5120, 0), (5120, 1)):
        ax.plot([-893, 893], [gy, gy], color=TEAM[team], lw=4, solid_capstyle="butt")
    trail = slice(max(0, f - 10), f + 1)
    ball = seq[:, C.BALL_POS]
    ax.plot(ball[trail, 0], ball[trail, 1], color="#555", lw=1, alpha=0.6)
    for slot in range(C.N_PLAYERS):
        base = C.CAR0 + slot * C.CAR_DIM
        p = seq[:, base + C.OFF["location.x"] : base + C.OFF["location.x"] + 3]
        q = seq[f, base + C.OFF["rotation.x"] : base + C.OFF["rotation.x"] + 4]
        team = int(round(seq[f, base + C.OFF["team"]]))
        is_ego = slot == ego
        ax.plot(p[trail, 0], p[trail, 1], color=TEAM[team], lw=2.2 if is_ego else 1, alpha=0.7)
        rect = mp.Rectangle((-59, -42), 118, 84, fc=TEAM[team], ec="black" if is_ego else "white",
                            lw=1.6 if is_ego else 0.6, alpha=0.45 if f < faded_until else 1.0)  # fmt: skip
        rect.set_transform(
            mt.Affine2D().rotate(yaw_of(q)).translate(p[f, 0], p[f, 1]) + ax.transData
        )
        ax.add_patch(rect)
    ax.add_patch(mp.Circle(ball[f, :2], 93, fc="white", ec="#333", lw=1.2, zorder=5))
    ax.annotate(f"z={ball[f, 2]:.0f}", ball[f, :2], xytext=(8, 8), textcoords="offset points",
                fontsize=6, color="#555")  # fmt: skip
    t = (f - HISTORY) / C.FPS
    phase = "real history" if f < faded_until else f"t = {t:.1f} s"
    ax.text(0.02, 0.97, phase, transform=ax.transAxes, va="top", fontsize=8, color="#333")
    if contact >= 0 and f - HISTORY >= contact:
        ax.text(0.98, 0.97, "TOUCH", transform=ax.transAxes, va="top", ha="right", fontsize=9,
                color="#2e7d32", weight="bold")  # fmt: skip
    # key HUD (the action held during the step from this frame)
    a = None
    if 0 <= f - HISTORY < len(actions):
        a = C.ACTION_TABLE[int(actions[f - HISTORY])]
    for i, (label, k) in enumerate(KEYS):
        on = a is not None and a[k] > 0
        ax.text(0.02 + 0.115 * i, 0.03, label, transform=ax.transAxes, fontsize=7, ha="left",
                color="white" if on else "#999",
                bbox={"boxstyle": "round,pad=0.25", "fc": "#333" if on else "#e8e8e4", "ec": "none"})  # fmt: skip


VIEW = ((-1, -1), (1, 1))


def crop(panels, ctx, ego):
    """A square view around every ego and ball position of the clip, with a margin."""
    global VIEW
    pts = []
    for st in [ctx] + [p["states"] for p in panels]:
        pts.append(st[:, C.BALL_POS[:2]].numpy())
        e = C.ego_block(st, ego.expand(len(st)))
        pts.append(e[:, C.OFF["location.x"] : C.OFF["location.x"] + 2].numpy())
    pts = np.concatenate(pts)
    c = (pts.min(0) + pts.max(0)) / 2
    half = max((pts.max(0) - pts.min(0)).max() / 2 + 500, 1200)
    VIEW = ((c[0] - half, c[1] - half), (c[0] + half, c[1] + half))


def render_clip(path: Path, panels: list[dict], ctx, ego):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter

    crop(panels, ctx, ego)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.9), squeeze=False)
    n_frames = HISTORY + C.HORIZON + 1 + HOLD
    writer = FFMpegWriter(
        fps=C.FPS,
        codec="libx264",
        extra_args=["-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"],
    )
    with writer.saving(fig, str(path), dpi=100):
        for f in range(n_frames):
            for ax, p in zip(axes[0], panels):
                draw_panel(
                    ax,
                    ctx,
                    p["states"],
                    p["actions"],
                    int(ego),
                    f,
                    p["title"],
                    p["contact"],
                    HISTORY,
                )
            fig.tight_layout()
            writer.grab_frame()
    plt.close(fig)


def render(args):
    rec = torch.load(OUT / "rollouts.pt")
    ego = rec["ego_slot"]
    ctx = rec["context"]
    stats = {}
    for key in [k for k in rec if "/" in k]:
        r = rec[key]
        d = dist(r["states"], ego)
        stats[key] = {
            "touch": first_touch(d),
            "hit": first_hit(r["hit"]) if "hit" in r else None,
            "jump": (
                r["actions"].unsqueeze(-1)
                == torch.tensor([i for i, a in enumerate(C.ACTIONS) if a["jump"]])
            )
            .any(-1)
            .any(-1),
            "boost_frac": torch.tensor(
                [[C.ACTIONS[a]["boost"] for a in row] for row in r["actions"].tolist()]
            )
            .float()
            .mean(-1),
            "dmin": d.min(-1).values,
            # ego and ball stay inside the real arena (RocketSim's flat arena has no back walls)
            "inside": _inside(r["states"], ego),
            "d": d,
        }
    ang = start_angle(rec["rs/w1024"]["states"], ego)
    d0 = dist(rec["rs/w1024"]["states"], ego)[:, 0]
    S = stats

    def panel(key, title, i):
        r = rec[key]
        st = S[key]
        contact = int(st["hit"][i]) if st["hit"] is not None else int(st["touch"][i])
        return {
            "states": r["states"][i],
            "actions": r["actions"][i],
            "title": title,
            "contact": contact,
        }

    def pick(mask, score, name):
        cand = torch.nonzero(mask).flatten()
        if len(cand) == 0:
            print("no candidate for", name)
            return None
        return int(cand[score[cand].argmax()])

    real, imag = "RocketSim (true physics)", "imagined in the 197M world model"
    picks = [
        ("imagination_vs_reality_197M",
         (S["rs/w1024"]["hit"] >= 15) & (S["wm1024/w1024"]["touch"] >= 15), d0,
         [("rs/w1024", real), ("wm1024/w1024", imag)],
         "The policy trained in the 197M transition model, from one held-out start, in RocketSim (left) and "
         "in its own world model (right): the same approach and a touch at about the same time."),
        ("curved_approach_197M",
         (S["rs/w1024"]["hit"] > 0) & (ang > 2.0), ang,
         [("rs/w1024", real)],
         "A curved approach: the ball starts behind the car; the 197M-trained policy turns around and reaches it (RocketSim)."),
        ("jump_touch_197M",
         (S["rs/w1024"]["hit"] > 0) & S["rs/w1024"]["jump"], rec["rs/w1024"]["states"][:, :, C.BALL_POS[2]].max(-1).values,
         [("rs/w1024", real)],
         "The learned policy jumps (Space lit in the key strip) and boosts into the ball, sending it high (RocketSim)."),
        ("overshoot_recovery_197M",
         (S["rs/w1024"]["hit"] > 0)
         & ((S["rs/w1024"]["d"][:, :-1] < 500) & (S["rs/w1024"]["d"][:, 1:] - S["rs/w1024"]["d"][:, :-1] > 50)).any(-1)
         & (S["rs/w1024"]["hit"] >= 15), S["rs/w1024"]["hit"].float(),
         [("rs/w1024", real)],
         "Recovering after a miss: the car passes the ball, turns back and touches it on the second attempt (RocketSim)."),
        ("optimism_13M_judged_by_197M",
         (S["wm256/w256"]["touch"] >= 0) & (S["rs/w256"]["hit"] < 0) & (S["wm1024/w256"]["touch"] < 0), S["rs/w256"]["dmin"],
         [("rs/w256", real), ("wm256/w256", "imagined, 13M model"), ("wm1024/w256", "imagined, 197M model")],
         "The same 13M-trained policy imagined in its own model (touch) and in the 197M model (no touch), against RocketSim (no touch)."),
        ("random_scripted_learned",
         (S["rs/w1024"]["hit"] > 0) & (S["rs/scripted"]["hit"] < 0) & (S["rs/random"]["hit"] < 0), d0,
         [("rs/random", "random keys"), ("rs/scripted", "scripted: drive at the ball"), ("rs/w1024", "learned in the 197M model")],
         "One start, three drivers in RocketSim: random keys, the hand-written drive-at-the-ball policy (misses), and the learned policy (touches)."),
        ("small_vs_large_model_policy",
         (S["rs/w1024"]["hit"] > 0) & (S["rs/w256"]["hit"] < 0), d0,
         [("rs/w256", "policy learned in the 13M model"), ("rs/w1024", "policy learned in the 197M model")],
         "Policies learned in the 13M and the 197M transition model from the same start, both in RocketSim."),
        ("imagination_disagrees_197M",
         (S["wm1024/w1024"]["touch"] >= 0) & (S["rs/w1024"]["hit"] < 0), S["rs/w1024"]["dmin"],
         [("rs/w1024", real), ("wm1024/w1024", imag)],
         "Where even the 197M model is wrong: it imagines a touch that does not happen in RocketSim."),
    ]  # fmt: skip
    index = []
    for name, mask, score, spec, caption in picks:
        for k, _ in spec:
            mask = mask & S[k]["inside"]
        i = pick(mask, score, name)
        if i is None:
            continue
        panels = [panel(k, t, i) for k, t in spec]
        path = OUT / f"{name}.mp4"
        render_clip(path, panels, ctx[i], ego[i])
        index.append({
            "file": path.name, "caption": caption, "start_index": i,
            "panels": [t for _, t in spec],
            "shows": name.replace("_", " "),
            "outcome": {k: {"rocketsim_contact_frame": int(S[k]["hit"][i]) if S[k]["hit"] is not None else None,
                            "distance_touch_frame": int(S[k]["touch"][i])} for k, _ in spec},
        })  # fmt: skip
        print("wrote", path, flush=True)
    meta = {
        "about": "Top-down clips (10 fps; 1 s of real history, faded, then the 3-s episode, then a hold). "
        "Ego = black-outlined car; blue/orange = teams; circle = ball with its height; trails = last 1 s; "
        "the strip at the bottom lights the keys the ego holds. Policies sample from their action "
        "distribution (seed 7), as in evaluation. Starts: held-out test matches.",
        "clips": index,
    }
    (OUT / "index.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("collect", "render"))
    a = ap.parse_args()
    {"collect": collect, "render": render}[a.stage](a)
