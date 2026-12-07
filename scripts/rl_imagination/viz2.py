"""Clips of the world models' failure types, from diagnose.py's saved trajectories (seed 0), in viz.py's
top-down style. Every clip compares RocketSim with the world model under the SAME executed keys
(the RocketSim action sequence replayed open-loop in the model), so what differs is the model:

  false_positive_<M>   the model shows a touch, RocketSim a near miss (its closest approach given)
  no_reaction_<M>      RocketSim's car touches the ball; in the model the ball carries on as if untouched
  pull_<M>             reverse held for 3 s: the model drives the car toward the ball anyway
                       (a fresh open-loop rollout, both envs)

Appends to <ROOT>/viz/index.json.

    python scripts/rl_imagination/viz2.py
"""

from __future__ import annotations

import json

import common as C
import torch
import viz as V

PARAMS = {256: "13M", 512: "51M", 1024: "197M", 2304: "983M"}


def load(w):
    return torch.load(C.ROOT / "diagnose" / f"w{w}_traj.pt")


def touch_frame(S, ego):
    d = V.dist(S, ego)
    return V.first_touch(d)


def contact_frame(H):
    return V.first_hit(H)


def panel(S, A, title, contact):
    return {"states": S, "actions": A, "title": title, "contact": contact}


def pick_best(mask, score):
    cand = torch.nonzero(mask & torch.isfinite(score)).flatten()
    return int(cand[score[cand].argmax()]) if len(cand) else None


def main():
    test = torch.load(C.ROOT / "starts_test.pt")
    ctx_all = test["states"][:, C.N_CONTEXT - V.HISTORY - 1 : C.N_CONTEXT]
    index_path = C.ROOT / "viz" / "index.json"
    meta = json.loads(index_path.read_text())
    meta["clips"] = [c for c in meta["clips"] if not c.get("diagnosis")]
    for w in (256, 1024):
        tr = load(w)
        ego = tr["ego"]
        S_rs, A_rs, H_rs, S_rep = tr["S_rs"], tr["A_rs"], tr["H_rs"], tr["S_rep"]
        n = len(S_rs)
        inside = V._inside(S_rs, ego) & V._inside(S_rep, ego)
        real_c = contact_frame(H_rs)
        rep_t = touch_frame(S_rep, ego)
        dmin_rs = V.dist(S_rs, ego).min(-1).values
        real_title = "RocketSim (true physics)"
        wm_title = f"{PARAMS[w]} world model, same keys"

        # 1. false positive near miss
        fp = (rep_t >= 5) & (real_c < 0) & inside
        i = pick_best(fp, -((dmin_rs - 300).abs()))  # a near miss around 300 uu reads best
        if i is not None:
            name = f"false_positive_{PARAMS[w]}"
            V.render_clip(C.ROOT / "viz" / f"{name}.mp4",
                          [panel(S_rs[i], A_rs[i], real_title, -1), panel(S_rep[i], A_rs[i], wm_title, int(rep_t[i]))],
                          ctx_all[i], ego[i])  # fmt: skip
            meta["clips"].append({"file": f"{name}.mp4", "diagnosis": True, "start_index": i,
                                  "caption": f"Model false positive ({PARAMS[w]}): replaying the keys the policy pressed in "
                                  f"RocketSim, the world model brings the car onto the ball (touch at frame {int(rep_t[i])}); in "
                                  f"RocketSim the closest approach is {float(dmin_rs[i]):.0f} uu, centre to centre, and no contact.",
                                  "shows": "imagined touch, real near miss"})  # fmt: skip
            print("wrote", name, flush=True)

        # 2. the model's ball does not react to a real contact
        bv_rs, bv_rep = S_rs[..., C.BALL_VEL], S_rep[..., C.BALL_VEL]
        score = torch.full((n,), float("nan"))
        for j in torch.nonzero((real_c > 0) & (real_c < C.HORIZON - 3) & inside).flatten().tolist():
            c = int(real_c[j])
            dv_rs = (bv_rs[j, c + 2] - bv_rs[j, c - 1]).norm()
            dv_rep = (bv_rep[j, c + 2] - bv_rep[j, c - 1]).norm()
            if dv_rs > 800 and dv_rep < 0.25 * dv_rs:
                score[j] = float(dv_rs)
        i = pick_best(torch.ones(n, dtype=torch.bool), score)
        if i is not None:
            name = f"no_reaction_{PARAMS[w]}"
            V.render_clip(C.ROOT / "viz" / f"{name}.mp4",
                          [panel(S_rs[i], A_rs[i], real_title, int(real_c[i])), panel(S_rep[i], A_rs[i], wm_title, int(rep_t[i]))],
                          ctx_all[i], ego[i])  # fmt: skip
            meta["clips"].append({"file": f"{name}.mp4", "diagnosis": True, "start_index": i,
                                  "caption": f"Contact response ({PARAMS[w]}): in RocketSim the car hits the ball at frame "
                                  f"{int(real_c[i])} and the ball's velocity changes by {float(score[i]):.0f} uu/s; replaying the "
                                  "same keys, the world model's ball carries on almost unchanged.",
                                  "shows": "the model's ball ignores a real touch"})  # fmt: skip
            print("wrote", name, flush=True)
    index_path.write_text(json.dumps(meta, indent=1))
    pull_clips()


def pull_clips():
    """Reverse held for 3 s from a start with the ball ahead: RocketSim backs away, the small model
    drives toward the ball anyway."""
    import fig3_transition_ladder
    from train import Env
    from wm_env import StepModes

    from physical_world_model.model import PhysicalWorldModel

    device = torch.device("cuda")
    test = torch.load(C.ROOT / "starts_test.pt")
    n = 512
    ego = test["ego_slot"][:n]
    rev = C.ACTIONS.index({"throttle": -1, "steer": 0, "boost": 0, "jump": 0})
    ids = torch.full((n, C.HORIZON), rev)
    rs = Env("rs", test, n, device)
    s = rs.reset(torch.arange(n))
    S_r = [s.cpu()]
    for t in range(C.HORIZON):
        S_r.append(rs.step(ids[:, t].to(device)).cpu())
    S_r = torch.stack(S_r, 1)
    meta = json.loads((C.ROOT / "viz" / "index.json").read_text())
    ctx_all = test["states"][:n, C.N_CONTEXT - V.HISTORY - 1 : C.N_CONTEXT]
    S_w = {}
    for w in (256, 1024):
        model = PhysicalWorldModel.load_from_checkpoint(
            fig3_transition_ladder.checkpoint(w), device=device
        ).eval()
        env = Env("wm", test, n, device, wm=model)
        env.env = StepModes(model, compile_mode=None)
        s = env.reset(torch.arange(n))
        traj = [s.cpu()]
        table = C.ACTION_TABLE.to(device)
        for t in range(C.HORIZON):
            traj.append(env.env.step_keys(table[ids[:, t].to(device)]).cpu())
        S_w[w] = torch.stack(traj, 1)
        del model, env
        torch.cuda.empty_cache()
    # car-only pull at 2 s: ego displacement along the start's ego->ball direction, model - RocketSim
    p_r = V.ego_xyz(S_r, ego)
    u0 = S_r[:, 0, C.BALL_POS] - p_r[:, 0]
    u0 = u0 / u0.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    pull = {
        w: (
            ((V.ego_xyz(S, ego)[:, 20] - V.ego_xyz(S, ego)[:, 0]) - (p_r[:, 20] - p_r[:, 0])) * u0
        ).sum(-1)
        for w, S in S_w.items()
    }
    ok = V._inside(S_r, ego) & V._inside(S_w[256], ego) & V._inside(S_w[1024], ego)
    i = pick_best(
        ok, pull[256] - pull[1024].abs()
    )  # the small model pulls, the larger one does not
    for w in (256, 1024):
        name = f"pull_reverse_{PARAMS[w]}"
        d_r, d_w = V.dist(S_r, ego), V.dist(S_w[w], ego)
        V.render_clip(C.ROOT / "viz" / f"{name}.mp4",
                      [panel(S_r[i], ids[i], "RocketSim, reverse held", int(V.first_touch(d_r[i : i + 1])[0])),
                       panel(S_w[w][i], ids[i], f"{PARAMS[w]} world model, reverse held", int(V.first_touch(d_w[i : i + 1])[0]))],
                      ctx_all[i], ego[i])  # fmt: skip
        meta["clips"].append({"file": f"{name}.mp4", "diagnosis": True, "start_index": i,
                              "caption": f"Action sensitivity ({PARAMS[w]}): the reverse key held for 3 s from the same start "
                              f"(the same start in both the 13M and the 197M clip). After 2 s the model's car is {float(pull[w][i]):.0f} uu "
                              "further toward the ball's starting position than RocketSim's (car displacement along the initial "
                              "car-to-ball direction).", "shows": "the model's pull toward the ball regardless of keys"})  # fmt: skip
        print("wrote", name, flush=True)
    (C.ROOT / "viz" / "index.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
