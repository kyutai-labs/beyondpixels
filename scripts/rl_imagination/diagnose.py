"""Where do policies trained in imagination fail in RocketSim: the policy or the world model?

For one ladder model (--width), on the held-out test starts, with the final compute-matched policies
(3 seeds) trained in that model:

  a. confusion    closed-loop rollouts of the policy in the world model and in RocketSim from the same
                  starts: imagined touch (distance) x real contact (RocketSim's event).
  b. replay       the action sequence the policy executed in RocketSim, replayed open-loop in the world
                  model (and the imagined action sequence replayed in RocketSim): the model's outcome
                  for the very same actions, the first frame the trajectories diverge (ego or ball
                  > DIVERGE uu apart), and the error against time.
  c. one-step     the world model teacher-forced on the RocketSim trajectory: each frame predicted from
                  the true history and the executed action, the true frame then cached. One-step errors
                  split by situation:
                    ego kinematics   ego car > 400 uu from the ball, no contact in the step
                    ball free flight ball > 400 uu from every car, no contact
                    contact          the ego's RocketSim contact happens within the step: the ball's
                                     velocity response (predicted vs real change), against a ballistic
                                     extrapolation that ignores the contact
                  compared with the free (open-loop replay) error at the same horizons: local error vs
                  accumulated drift.
  d. bias         the PPO policy trained in RocketSim itself (the ceiling) and the scripted policy,
                  closed loop in this model: imagined vs real return and touch rate.
  e. sensitivity  fixed open-loop keys (straight + boost, left, right, reverse, none) for 2 s: the
                  model's ego displacement vs RocketSim's: steering gain (left-right lateral separation,
                  model / RocketSim), forward response, and the pull toward the ball (change of the
                  ego-ball distance, model minus RocketSim; negative = the model brings the car closer).

Writes <ROOT>/diagnose/w<width>.json and, for seed 0, w<width>_traj.pt (trajectories for clips).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import common as C
import torch
from train import Env, Policy, policy_obs, sample
from wm_env import StepModes

OUT = C.ROOT / "diagnose"
DIVERGE = 150.0
CHUNK = 512
G = torch.tensor([0.0, 0.0, -650.0])


def final_policy(width: int, seed: int) -> Path:
    run = C.ROOT / "runs" / (f"w{width}" if width == 2304 else f"cm_w{width}") / f"seed{seed}"
    return sorted(run.glob("policy_*.pt"), key=lambda p: int(p.stem.split("_")[1]))[-1]


def load_policy(path, device):
    pol = Policy().to(device)
    pol.load_state_dict(torch.load(path, map_location=device))
    return lambda s, e, t, g: sample(pol.pi(policy_obs(s, e, t)), g)


def scripted(s, e, t, g):
    return C.scripted_action(s, e)


def const(action_id):
    return lambda s, e, t, g: torch.full((len(s),), action_id, device=s.device)


# --- rollouts ---------------------------------------------------------------------------------
@torch.no_grad()
def run_rs(rs: Env, n, act=None, actions=None, seed=7):
    """Closed loop with `act`, or open loop with `actions` (n, H). -> states, actions, hit (n, H)."""
    torch.manual_seed(seed)
    gen = torch.Generator(device=rs.device).manual_seed(seed)
    s = rs.reset(torch.arange(n))
    ego = rs.ego
    S, A, H = [s.cpu()], [], []
    for t in range(C.HORIZON):
        a = act(s, ego, t, gen) if actions is None else actions[:, t].to(s.device)
        s = rs.step(a)
        S.append(s.cpu())
        A.append(a.cpu())
        H.append(torch.from_numpy(rs.env.hit.copy()))
    return torch.stack(S, 1), torch.stack(A, 1), torch.stack(H, 1)


@torch.no_grad()
def run_wm(wm_env: Env, n, act=None, actions=None, teacher=None, seed=7):
    """Closed loop (`act`), open loop (`actions`), or teacher-forced on `teacher` (n, H+1, D) with
    `actions`. Chunks of CHUNK episodes. -> states (n, H+1, D), actions (n, H)."""
    torch.manual_seed(seed)
    gen = torch.Generator(device=wm_env.device).manual_seed(seed)
    S_all, A_all = [], []
    table = C.ACTION_TABLE.to(wm_env.device)
    for idx in torch.arange(n).split(CHUNK):
        s = wm_env.reset(idx)
        ego = wm_env.ego
        S, A = [s.cpu()], []
        for t in range(C.HORIZON):
            a = act(s, ego, t, gen) if actions is None else actions[idx, t].to(s.device)
            keys = table[a]
            if teacher is None:
                s = wm_env.env.step_keys(keys)
            else:
                s = wm_env.env.step_teacher(keys, teacher[idx, t + 1].to(s.device))
            S.append(s.cpu())
            A.append(a.cpu())
        S_all.append(torch.stack(S, 1))
        A_all.append(torch.stack(A, 1))
    return torch.cat(S_all), torch.cat(A_all)


# --- geometry -----------------------------------------------------------------------------------
def ego_pos(S, ego):
    n, t, _ = S.shape
    e = C.ego_block(S.reshape(n * t, -1), ego.repeat_interleave(t))
    return e[:, C.OFF["location.x"] : C.OFF["location.x"] + 3].reshape(n, t, 3)


def ego_vel(S, ego):
    n, t, _ = S.shape
    e = C.ego_block(S.reshape(n * t, -1), ego.repeat_interleave(t))
    return e[:, C.OFF["velocity.x"] : C.OFF["velocity.x"] + 3].reshape(n, t, 3)


def car_pos(S):
    cars = S[..., C.CAR0 : C.CAR0 + 4 * C.CAR_DIM].unflatten(-1, (4, C.CAR_DIM))
    return cars[..., C.OFF["location.x"] : C.OFF["location.x"] + 3]


def dist(S, ego):
    return (S[..., C.BALL_POS] - ego_pos(S, ego)).norm(dim=-1)


def first_true(m):  # (n, T) bool -> first index or -1
    i = m.float().argmax(-1)
    return torch.where(m.any(-1), i, torch.full_like(i, -1))


def q(x, qs=(0.5,)):
    x = x[torch.isfinite(x)]
    if len(x) == 0:
        return None
    return (
        [float(torch.quantile(x.float(), v)) for v in qs]
        if len(qs) > 1
        else float(torch.quantile(x.float(), qs[0]))
    )


def confusion(imag, real):
    return {
        "both": float((imag & real).float().mean()), "imagined_only": float((imag & ~real).float().mean()),
        "real_only": float((~imag & real).float().mean()), "neither": float((~imag & ~real).float().mean()),
    }  # fmt: skip


# --- the analyses -----------------------------------------------------------------------------
def analyse_seed(rs, wm, n, act, ego):
    S_rs, A_rs, H_rs = run_rs(rs, n, act)
    S_wm, A_wm = run_wm(wm, n, act)
    real = H_rs[:, -1]
    imag = (dist(S_wm, ego) < C.TOUCH_UU).any(-1)
    out = {"confusion": confusion(imag, real), "real_contact": float(real.float().mean()),
           "imagined_touch": float(imag.float().mean())}  # fmt: skip

    # b. same actions
    S_rep, _ = run_wm(wm, n, actions=A_rs)
    S_rs_wmA, _, H_rs_wmA = run_rs(rs, n, actions=A_wm)
    e_ego = (ego_pos(S_rep, ego) - ego_pos(S_rs, ego)).norm(dim=-1)  # (n, H+1)
    e_ball = (S_rep[..., C.BALL_POS] - S_rs[..., C.BALL_POS]).norm(dim=-1)
    div = first_true((e_ego > DIVERGE) | (e_ball > DIVERGE))
    imag_same = (dist(S_rep, ego) < C.TOUCH_UU).any(-1)
    out["same_actions"] = {
        "confusion_wm_on_rs_actions": confusion(imag_same, real),
        "rs_contact_of_imagined_plans": float(H_rs_wmA[:, -1].float().mean()),
        "diverge_frame_median": q(torch.where(div < 0, torch.tensor(C.HORIZON + 1), div).float()),
        "diverge_frame_q25_q75": q(
            torch.where(div < 0, torch.tensor(C.HORIZON + 1), div).float(), (0.25, 0.75)
        ),
        "never_diverge": float((div < 0).float().mean()),
        "free_error": {
            f"{s}s": {"ego": q(e_ego[:, int(s * C.FPS)]), "ball": q(e_ball[:, int(s * C.FPS)])}
            for s in (0.5, 1, 2, 3)
        },  # fmt: skip
        # outcome agreement by real outcome: among real contacts, how often the model shows a touch
        "touch_given_real_contact": float(imag_same[real].float().mean()) if real.any() else None,
        "touch_given_real_miss": float(imag_same[~real].float().mean()) if (~real).any() else None,
    }
    # near-miss distance of false positives: real min distance where the model touches, no contact
    fp = imag_same & ~real
    out["same_actions"]["false_positive_real_min_dist"] = (
        q(dist(S_rs, ego)[fp].min(-1).values) if fp.any() else None
    )

    # c. teacher forcing
    P, _ = run_wm(wm, n, actions=A_rs, teacher=S_rs)
    pe, te = ego_pos(P, ego)[:, 1:], ego_pos(S_rs, ego)[:, 1:]
    ve_p, ve_t = ego_vel(P, ego)[:, 1:], ego_vel(S_rs, ego)[:, 1:]
    bp_p, bp_t = P[:, 1:, C.BALL_POS], S_rs[:, 1:, C.BALL_POS]
    bv_p, bv_t = P[:, 1:, C.BALL_VEL], S_rs[:, 1:, C.BALL_VEL]
    bv_prev = S_rs[:, :-1, C.BALL_VEL]
    hit_prev = torch.cat([torch.zeros(n, 1, dtype=torch.bool), H_rs[:, :-1]], 1)
    contact = H_rs & ~hit_prev  # contact within step t -> t+1
    d_prev, d_next = dist(S_rs, ego)[:, :-1], dist(S_rs, ego)[:, 1:]
    cars = car_pos(S_rs)
    ball = S_rs[..., C.BALL_POS]
    far_all = (ball[:, :, None] - cars).norm(dim=-1).min(-1).values > 400
    free = far_all[:, :-1] & far_all[:, 1:] & ~contact
    kin = (d_prev > 400) & (d_next > 400) & ~contact
    dt = 1.0 / C.FPS
    ballistic_v = bv_prev + G * dt
    dv_true = bv_t - bv_prev
    dv_pred = bv_p - bv_prev
    unit = dv_true / dv_true.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    proj = (dv_pred * unit).sum(-1) / dv_true.norm(dim=-1).clamp_min(1e-3)
    pred_touch = (bp_p - pe).norm(dim=-1) < C.TOUCH_UU
    out["one_step"] = {
        "n_steps": {"ego_kinematics": int(kin.sum()), "ball_free": int(free.sum()), "contact": int(contact.sum())},
        "ego_kinematics": {"pos_err": q((pe - te).norm(dim=-1)[kin]), "vel_err": q((ve_p - ve_t).norm(dim=-1)[kin])},
        "ball_free": {"pos_err": q((bp_p - bp_t).norm(dim=-1)[free]), "vel_err": q((bv_p - bv_t).norm(dim=-1)[free]),
                      "ballistic_vel_err": q((ballistic_v - bv_t).norm(dim=-1)[free])},
        "contact": {
            "vel_err": q((bv_p - bv_t).norm(dim=-1)[contact]),
            "ballistic_vel_err": q((ballistic_v - bv_t).norm(dim=-1)[contact]),
            "true_dv": q(dv_true.norm(dim=-1)[contact]),
            "response_ratio_median": q(proj[contact]),
            "no_reaction_frac": float((proj[contact] < 0.25).float().mean()) if contact.any() else None,
            "pos_err": q((bp_p - bp_t).norm(dim=-1)[contact]),
            "touch_predicted_frac": float(pred_touch[contact].float().mean()) if contact.any() else None,
        },
        "all": {"ego_pos_err": q((pe - te).norm(dim=-1)), "ball_pos_err": q((bp_p - bp_t).norm(dim=-1))},
    }  # fmt: skip
    traj = {
        "S_rs": S_rs,
        "A_rs": A_rs,
        "H_rs": H_rs,
        "S_wm": S_wm,
        "A_wm": A_wm,
        "S_rep": S_rep,
        "P": P,
    }
    return out, traj


def sensitivity(rs, wm, n, ego):
    names = {
        "straight_boost": {"throttle": 1, "steer": 0, "boost": 1, "jump": 0},
        "left": {"throttle": 1, "steer": -1, "boost": 0, "jump": 0},
        "right": {"throttle": 1, "steer": 1, "boost": 0, "jump": 0},
        "reverse": {"throttle": -1, "steer": 0, "boost": 0, "jump": 0},
        "none": {"throttle": 0, "steer": 0, "boost": 0, "jump": 0},
    }
    res = {}
    for name, a in names.items():
        ids = torch.full((n, C.HORIZON), C.ACTIONS.index(a))
        S_r, _, _ = run_rs(rs, n, actions=ids)
        S_w, _ = run_wm(wm, n, actions=ids)
        res[name] = (S_r, S_w)
    rot0 = C.quat_to_mat(
        C.ego_block(res["none"][0][:, 0], ego)[:, C.OFF["rotation.x"] : C.OFF["rotation.x"] + 4]
    )

    def local(S, f):  # displacement in the start frame's (forward, right)
        p = ego_pos(S, ego)
        return torch.einsum("bij,bi->bj", rot0, p[:, f] - p[:, 0])[:, :2]

    out = {}
    for sec in (1, 2):
        f = sec * C.FPS
        sep = {
            k: (local(res["left"][k], f)[:, 1] - local(res["right"][k], f)[:, 1]).abs()
            for k in (0, 1)
        }
        fwd = {k: local(res["straight_boost"][k], f)[:, 0] for k in (0, 1)}
        row = {
            "steer_separation_rs": q(sep[0]),
            "steer_separation_wm": q(sep[1]),
            "steer_gain": q(sep[1]) / max(q(sep[0]), 1e-6),
            "forward_rs": q(fwd[0]),
            "forward_wm": q(fwd[1]),
        }
        for name in ("none", "reverse", "left", "right", "straight_boost"):
            S_r, S_w = res[name]
            # car-only pull: ego displacement along the start's ego->ball direction, model minus
            # RocketSim (> 0: the model moves the car toward where the ball was, whatever the keys)
            p_r, p_w = ego_pos(S_r, ego), ego_pos(S_w, ego)
            u0 = S_r[:, 0, C.BALL_POS] - p_r[:, 0]
            u0 = u0 / u0.norm(dim=-1, keepdim=True).clamp_min(1e-3)
            row[f"pull_ego_{name}"] = float(
                (((p_w[:, f] - p_w[:, 0]) - (p_r[:, f] - p_r[:, 0])) * u0).sum(-1).mean()
            )
            dr = dist(S_r, ego)[:, f] - dist(S_r, ego)[:, 0]
            dw = dist(S_w, ego)[:, f] - dist(S_w, ego)[:, 0]
            row[f"pull_{name}"] = float(
                (dw - dr).mean()
            )  # < 0: the model brings the car closer to the ball
            row[f"touch_{name}_rs"] = float(
                (dist(S_r, ego)[:, : f + 1] < C.TOUCH_UU).any(-1).float().mean()
            )
            row[f"touch_{name}_wm"] = float(
                (dist(S_w, ego)[:, : f + 1] < C.TOUCH_UU).any(-1).float().mean()
            )
        out[f"{sec}s"] = row
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--only-sensitivity", action="store_true", help="recompute e. into an existing report"
    )
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    import fig3_transition_ladder

    from physical_world_model.model import PhysicalWorldModel

    device = torch.device("cuda")
    test = torch.load(C.ROOT / "starts_test.pt")
    n = min(args.n, len(test["states"]))
    ego = test["ego_slot"][:n]
    wm_model = PhysicalWorldModel.load_from_checkpoint(
        fig3_transition_ladder.checkpoint(args.width), device=device
    ).eval()
    wm = Env("wm", test, n, device, wm=wm_model)
    wm.env = StepModes(wm_model, compile_mode=None)
    rs = Env("rs", test, n, device)
    if args.only_sensitivity:
        path = OUT / f"w{args.width}.json"
        report = json.loads(path.read_text())
        report["sensitivity"] = sensitivity(rs, wm, n, ego)
        path.write_text(json.dumps(report, indent=1))
        print("updated", path)
        return
    report = {
        "width": args.width,
        "params": sum(p.numel() for p in wm_model.parameters()),
        "n": n,
        "seeds": {},
    }
    for seed in [int(s) for s in args.seeds.split(",")]:
        pol = final_policy(args.width, seed)
        res, traj = analyse_seed(rs, wm, n, load_policy(pol, device), ego)
        res["policy"] = str(pol)
        report["seeds"][seed] = res
        print(args.width, seed, json.dumps(res["confusion"]), flush=True)
        if seed == 0:
            OUT.mkdir(parents=True, exist_ok=True)
            torch.save(
                {k: v for k, v in traj.items()} | {"ego": ego}, OUT / f"w{args.width}_traj.pt"
            )
    # d. policies of known real performance
    bias = {}
    pols = {"scripted": scripted}
    for s in range(3):
        runs = sorted(
            (C.ROOT / "runs" / "rocketsim_long" / f"seed{s}").glob("policy_*.pt"),
            key=lambda p: int(p.stem.split("_")[1]),
        )
        if runs:
            pols[f"rsppo_s{s}"] = load_policy(runs[-1], device)
    for name, act in pols.items():
        S_r, _, H_r = run_rs(rs, n, act)
        S_w, _ = run_wm(wm, n, act)
        bias[name] = {"real_contact": float(H_r[:, -1].float().mean()),
                      "rs_touch": float((dist(S_r, ego) < C.TOUCH_UU).any(-1).float().mean()),
                      "imagined_touch": float((dist(S_w, ego) < C.TOUCH_UU).any(-1).float().mean())}  # fmt: skip
        print(args.width, name, bias[name], flush=True)
    report["bias"] = bias
    report["sensitivity"] = sensitivity(rs, wm, n, ego)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"w{args.width}.json").write_text(json.dumps(report, indent=1))
    print("wrote", OUT / f"w{args.width}.json")


if __name__ == "__main__":
    main()
