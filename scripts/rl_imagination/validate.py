"""Sanity checks before any policy is trained: do RocketSim and a transition model agree with the
recording, and with each other, when driven the same way from the same real start?

1. replay: from each start, the ego's RECORDED keys drive (a) the world model and (b) RocketSim
   (other cars: unconditioned in the WM, recorded keys in RocketSim). Error of the ego car and of
   the ball against the recorded future at 1, 2, 3 s. Catches a wrong key map, a wrong state
   conversion or a broken step loop (errors of a ~1000 uu scale would show it).
2. policies: random and scripted (drive at the ball) in both envs, with the task's reward; and the
   10 fps distance touch against RocketSim's own car-ball contact (calibrates common.TOUCH_UU).

    python scripts/rl_imagination/validate.py --starts <starts.pt> --widths 256,1024 --out <json>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import common as C
import torch
from rs_env import RocketSimBatch
from wm_env import WorldModelEnv

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sweeps" / "paper"))


def ladder_checkpoint(width: int) -> str:
    import fig3_transition_ladder

    return fig3_transition_ladder.checkpoint(width)


def load_wm(width: int, device):
    from physical_world_model.model import PhysicalWorldModel

    return PhysicalWorldModel.load_from_checkpoint(ladder_checkpoint(width), device=device).eval()


def ego_pos(states, ego):
    e = C.ego_block(states, ego)
    return e[:, C.OFF["location.x"] : C.OFF["location.x"] + 3]


def run_policy(env_kind, env, starts, policy, device, idx):
    """-> dict of per-episode tensors: return, touched, min_dist, (true hit for RocketSim)."""
    states, actions, ego = starts["states"][idx], starts["actions"][idx], starts["ego_slot"][idx]
    t0 = C.N_CONTEXT - 1
    if env_kind == "wm":
        s = env.reset(
            states[:, : C.N_CONTEXT].to(device),
            actions[:, : C.N_CONTEXT].to(device),
            ego.to(device),
        )
        ego_d = ego.to(device)
    else:
        s = env.reset(states[:, t0], actions[:, t0:].float(), ego).float()
        ego_d = ego
    d_prev = C.ball_distance(s, ego_d)
    alive = torch.ones(len(idx), dtype=torch.bool, device=s.device)
    ret = torch.zeros(len(idx), device=s.device)
    min_d = d_prev.clone()
    traj = [s]
    for t in range(C.HORIZON):
        a = policy(s, ego_d, t)
        if env_kind == "wm":
            s = env.step(a.to(device))
        else:
            s = env.step([C.KEYS_OF_ACTION[i] for i in a.tolist()]).float()
        d = C.ball_distance(s, ego_d)
        r, touched = C.step_reward(d_prev, d, alive)
        ret += r
        alive &= ~touched
        min_d = torch.minimum(min_d, d)
        d_prev = d
        traj.append(s)
    out = {
        "return": ret.cpu(),
        "touched": (~alive).cpu(),
        "min_dist": min_d.cpu(),
        "traj": torch.stack(traj, 1).cpu(),
    }
    if env_kind == "rs":
        out["hit"] = torch.from_numpy(env.hit.copy())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--starts", type=Path, required=True)
    ap.add_argument("--widths", default="256,1024")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    device = torch.device("cuda")
    starts = torch.load(args.starts)
    n = min(args.n, len(starts["states"]))
    idx = torch.arange(n)
    t0 = C.N_CONTEXT - 1
    states, actions, ego = starts["states"][idx], starts["actions"][idx], starts["ego_slot"][idx]
    truth = states[:, t0:]  # (n, H+1, D)
    report = {"n": n}

    # --- 1. replay recorded ego keys --------------------------------------------------------
    rec_keys = actions[:, t0 : t0 + C.HORIZON]  # (n, H, P, K): key at t drives t -> t+1
    rec_ego = rec_keys[torch.arange(n), :, ego]  # (n, H, K)

    def err(traj):
        out = {}
        for sec in (1, 2, 3):
            f = sec * C.FPS
            out[f"ego_{sec}s"] = (
                (ego_pos(traj[:, f], ego) - ego_pos(truth[:, f], ego)).norm(dim=-1).median().item()
            )
            out[f"ball_{sec}s"] = (
                (traj[:, f][:, C.BALL_POS] - truth[:, f][:, C.BALL_POS])
                .norm(dim=-1)
                .median()
                .item()
            )
        return out

    rs = RocketSimBatch(n)
    s = rs.reset(states[:, t0], actions[:, t0:].float(), ego)
    traj = [s]
    for t in range(C.HORIZON):
        keys = [[k for k, on in zip(C.VALID_KEYS, rec_ego[i, t]) if on] for i in range(n)]
        traj.append(rs.step(keys))
    report["replay_rocketsim"] = err(torch.stack(traj, 1))
    # the do-nothing baseline: how far the recording moves from where it started
    report["replay_static"] = err(states[:, t0 : t0 + 1].expand(-1, C.HORIZON + 1, -1))
    # mirrored steering: the error must get worse if the key map's sign is right
    s = rs.reset(states[:, t0], actions[:, t0:].float(), ego)
    traj = [s]
    swap = {"A": "D", "D": "A"}
    for t in range(C.HORIZON):
        keys = [
            [swap.get(k, k) for k, on in zip(C.VALID_KEYS, rec_ego[i, t]) if on] for i in range(n)
        ]
        traj.append(rs.step(keys))
    report["replay_rocketsim_steer_mirrored"] = err(torch.stack(traj, 1))

    for w in [int(x) for x in args.widths.split(",")]:
        wm = load_wm(w, device)
        env = WorldModelEnv(wm, compile_mode=None)
        s = env.reset(
            states[:, : C.N_CONTEXT].to(device),
            actions[:, : C.N_CONTEXT].float().to(device),
            ego.to(device),
        )
        traj = [s.cpu()]
        for t in range(C.HORIZON):
            keys = rec_ego[:, t].float().to(device)
            # step with a raw key vector: temporarily route through a one-off table
            env.table = keys
            traj.append(env.step(torch.arange(n, device=device)).cpu())
        env.table = C.ACTION_TABLE.to(device)
        report[f"replay_wm{w}"] = err(torch.stack(traj, 1))
        # mirrored steering in the WM too
        s = env.reset(
            states[:, : C.N_CONTEXT].to(device),
            actions[:, : C.N_CONTEXT].float().to(device),
            ego.to(device),
        )
        traj = [s.cpu()]
        for t in range(C.HORIZON):
            keys = rec_ego[:, t].float().clone()
            keys[:, [1, 3]] = keys[:, [3, 1]]
            env.table = keys.to(device)
            traj.append(env.step(torch.arange(n, device=device)).cpu())
        env.table = C.ACTION_TABLE.to(device)
        report[f"replay_wm{w}_steer_mirrored"] = err(torch.stack(traj, 1))

        # --- 2. policies in the WM ------------------------------------------------------------
        g = torch.Generator().manual_seed(0)
        pols = {
            "random": lambda s, e, t: torch.randint(0, C.N_ACTIONS, (len(s),), generator=g).to(
                s.device
            ),
            "scripted": lambda s, e, t: C.scripted_action(s, e),
            "forward_boost": lambda s, e, t: torch.full(
                (len(s),), C.SCRIPTED_FORWARD_BOOST, device=s.device
            ),
        }
        for name, pol in pols.items():
            tic = time.time()
            r = run_policy("wm", env, starts, pol, device, idx)
            report[f"wm{w}_{name}"] = {
                "return": r["return"].mean().item(),
                "success": r["touched"].float().mean().item(),
                "sec": time.time() - tic,
            }
        del wm, env
        torch.cuda.empty_cache()

    # --- 2. policies in RocketSim ------------------------------------------------------------
    g = torch.Generator().manual_seed(0)
    pols = {
        "random": lambda s, e, t: torch.randint(0, C.N_ACTIONS, (len(s),), generator=g),
        "scripted": lambda s, e, t: C.scripted_action(s, e),
        "forward_boost": lambda s, e, t: torch.full((len(s),), C.SCRIPTED_FORWARD_BOOST),
    }
    for name, pol in pols.items():
        tic = time.time()
        r = run_policy("rs", rs, starts, pol, "cpu", idx)
        hit = r["hit"]
        report[f"rs_{name}"] = {
            "return": r["return"].mean().item(),
            "success": r["touched"].float().mean().item(),
            "true_hit": hit.float().mean().item(),
            "touch_and_hit": (r["touched"] & hit).float().mean().item(),
            "min_dist_hit_q90": r["min_dist"][hit].quantile(0.9).item() if hit.any() else None,
            "min_dist_nohit_q10": r["min_dist"][~hit].quantile(0.1).item()
            if (~hit).any()
            else None,
            "sec": time.time() - tic,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
