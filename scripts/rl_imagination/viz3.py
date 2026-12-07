"""Clips of the harder tasks (train2.py policies, 5-s episodes), viz.py's top-down style. The
opponent's goal mouth is the ego team's target (blue attacks +y, orange -y).

  direct_197M_vs_13M   directional hit from one start, RocketSim: the policy learned in the 197M
                       model sends the ball toward the target, the one learned in the 13M model touches
                       it but not in the right direction (or misses)
  power_197M_vs_13M    power shot, same comparison: post-contact ball speed in the caption
  direct_imagination   the 197M policy in RocketSim and in its own model from one start

Appends to <ROOT>/viz/index.json.
"""

from __future__ import annotations

import json

import common as C
import torch

C.HORIZON = 50
import tasks as T  # noqa: E402
import viz as V  # noqa: E402
from train import Env  # noqa: E402
from train2 import Policy, rollout  # noqa: E402

PARAMS = {256: "13M", 1024: "197M"}


def final(arm, seed=0):
    run = C.ROOT / "runs" / arm / f"seed{seed}"
    return sorted(run.glob("policy_*.pt"), key=lambda p: int(p.stem.split("_")[1]))[-1]


def load(task, path, device):
    pol = Policy(C.OBS_DIM + task.extra_obs + 1).to(device)
    pol.load_state_dict(torch.load(path, map_location=device))
    return pol


def main():
    import fig3_transition_ladder

    from physical_world_model.model import PhysicalWorldModel

    device = torch.device("cuda")
    test = torch.load(C.ROOT / "starts_test_h50.pt")
    n = len(test["states"])
    ego = test["ego_slot"]
    ctx = test["states"][:, C.N_CONTEXT - V.HISTORY - 1 : C.N_CONTEXT]
    meta = json.loads((C.ROOT / "viz" / "index.json").read_text())
    meta["clips"] = [c for c in meta["clips"] if not c.get("task")]
    rs = Env("rs", test, n, device)
    for task_name in ("direct", "power"):
        task = T.make(task_name)
        res = {}
        for w in (256, 1024):
            pol = load(task, final(f"{task_name}_w{w}"), device)
            res[w] = rollout(
                rs,
                torch.arange(n),
                pol,
                task,
                torch.Generator(device=device).manual_seed(7),
                keep_states=True,
            )
        ok_big = res[1024]["real_success"].cpu()
        bad_small = ~res[256]["real_success"].cpu()
        inside = V._inside(res[1024]["states"], ego) & V._inside(res[256]["states"], ego)
        val = torch.nan_to_num(res[1024]["real_value"].cpu(), -1e9)
        cand = torch.nonzero(ok_big & bad_small & inside).flatten()
        if len(cand) == 0:
            print("no candidate", task_name)
            continue
        i = int(cand[val[cand].argmax()])

        panels = []
        for w in (256, 1024):
            r = res[w]
            S = r["states"][i]
            d = V.dist(S[None], ego[i : i + 1])
            panels.append({"states": S, "actions": r["actions"][i], "contact": int(V.first_touch(d)[0]),
                           "title": f"RocketSim, policy learned in the {PARAMS[w]} model"})  # fmt: skip
        name = f"{task_name}_197M_vs_13M"
        V.render_clip(C.ROOT / "viz" / f"{name}.mp4", panels, ctx[i], ego[i])
        v_small = float(torch.nan_to_num(res[256]["real_value"].cpu()[i], float("nan")))
        what = "velocity toward the opponent's end" if task_name == "direct" else "speed"
        meta["clips"].append({"file": f"{name}.mp4", "task": task_name, "start_index": i,
                              "caption": f"{'Directional hit' if task_name == 'direct' else 'Power shot'} from one held-out start, in RocketSim: "
                              f"the policy learned in the 197M model hits the ball with a post-contact {what} of {float(val[i]):.0f} uu/s; "
                              f"the policy learned in the 13M model "
                              + (f"reaches {v_small:.0f} uu/s." if v_small == v_small else "does not touch it."),
                              "shows": f"{task_name}: contact quality, small vs mid-size model"})  # fmt: skip
        print("wrote", name, flush=True)
        if task_name == "direct":
            wm_model = PhysicalWorldModel.load_from_checkpoint(
                fig3_transition_ladder.checkpoint(1024), device=device
            ).eval()
            wm = Env("wm", test, 512, device, wm=wm_model)
            wm.env.compile_mode = None
            pol = load(task, final("direct_w1024"), device)
            idx = torch.arange(n)
            parts = [
                rollout(
                    wm,
                    sub,
                    pol,
                    task,
                    torch.Generator(device=device).manual_seed(7),
                    keep_states=True,
                )
                for sub in idx.split(512)
            ]
            S_w = torch.cat([p["states"] for p in parts])
            A_w = torch.cat([p["actions"] for p in parts])
            ok_w = torch.cat([p["success"].cpu() for p in parts])
            cand = torch.nonzero(ok_big & ok_w & inside & V._inside(S_w, ego)).flatten()
            if len(cand):
                j = int(cand[val[cand].argmax()])
                S_r = res[1024]["states"][j]
                panels = [
                    {"states": S_r, "actions": res[1024]["actions"][j], "title": "RocketSim (true physics)",
                     "contact": int(V.first_touch(V.dist(S_r[None], ego[j : j + 1]))[0])},
                    {"states": S_w[j], "actions": A_w[j], "title": "imagined in the 197M world model",
                     "contact": int(V.first_touch(V.dist(S_w[j][None], ego[j : j + 1]))[0])},
                ]  # fmt: skip
                V.render_clip(
                    C.ROOT / "viz" / "direct_imagination_vs_reality_197M.mp4",
                    panels,
                    ctx[j],
                    ego[j],
                )
                meta["clips"].append({"file": "direct_imagination_vs_reality_197M.mp4", "task": "direct", "start_index": j,
                                      "caption": "Directional hit, the 197M-trained policy from one held-out start in RocketSim (left) and in "
                                      "its own world model (right): both send the ball toward the opponent's end.",
                                      "shows": "directional hit: imagination vs reality"})  # fmt: skip
                print("wrote direct_imagination_vs_reality_197M", flush=True)
    (C.ROOT / "viz" / "index.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
