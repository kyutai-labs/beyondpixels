"""Does the imagined ego walk through walls? The scripted nav policy closed loop in each world
model on the held-out nav starts; per step, whether the ego's straight path from the previous frame
crosses one of the map's static blocking lines, the imagined reach rate and the ego's speed. Also
the same for the dataset's own recorded future (real play: the reference rate of the measure,
which counts doors and lines grazed between two 114 ms frames).

    run_gpu.sh scripts/vizdoom_rl/diag_walls.py --checkpoints w256=<ckpt> ... --out <json>
"""

from __future__ import annotations

import argparse
import json

import common as C
import torch
import train as T
from wm_env import load_wm


def crossings(geo, map_id, a, b):
    """(B, 2) from, (B, 2) to -> (B,) the path crosses a blocking line."""
    d = (b - a).norm(dim=-1)
    moved = (d > 1e-3) & (d < 120)  # a jump of > 120 units in one step is a respawn
    return (~geo.los(map_id, a[:, None], b[:, None])[:, 0]) & moved


@torch.no_grad()
def run(env, n, chunk, actor):
    res = {"cross_step": [], "cross_ep": [], "reached": [], "speed": []}
    torch.manual_seed(T.EVAL_SEED)
    for idx in torch.arange(n).split(chunk):
        s = env.reset(idx)
        task = env.task
        geo = task.geo
        prev = C.ego_pose(s)[0]
        ep = torch.zeros(len(idx), dtype=torch.bool, device=s.device)
        for t in range(task.H):
            a = actor(s, task, t)
            s = env.step(a)
            pos = C.ego_pose(s)[0]
            alive = task.alive.clone()
            task.step(s, a)
            x = crossings(geo, task.map_id, prev, pos) & alive & (s[:, C.EGO["dead"]] < 0.5)
            res["cross_step"].append(x[alive].float().cpu())
            res["speed"].append((pos - prev).norm(dim=-1)[alive].cpu())
            ep |= x
            prev = pos
        res["cross_ep"].append(ep.float().cpu())
        res["reached"].append(task.reached.float().cpu())
    return {k: torch.cat(v).mean().item() for k, v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True, help="tag=path")
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    st = torch.load(C.ROOT / "starts/nav_test.pt", weights_only=False)
    geo = C.MapGeometry(dev)
    out = {}
    # the dataset's own play from the same starts (real frames)
    fut = st["future"][: a.n].to(dev)
    s0 = st["context"][: a.n, -1].to(dev)
    mid = st["map_id"][: a.n].to(dev)
    prev = C.ego_pose(s0)[0]
    xs = []
    for t in range(fut.shape[1]):
        pos = C.ego_pose(fut[:, t])[0]
        alive = fut[:, t, C.EGO["dead"]] < 0.5
        xs.append(crossings(geo, mid, prev, pos)[alive].float())
        prev = pos
    out["data"] = {"cross_step": torch.cat(xs).mean().item()}
    print("data", out["data"], flush=True)
    for spec in a.checkpoints:
        tag, ck = spec.split("=", 1)
        wm = load_wm(ck, dev)
        env = T.WMEnv(wm, st, "nav", dev, None)
        out[tag] = {
            "scripted": run(env, a.n, a.chunk, lambda s, tk, t: C.scripted(s, tk, t)),
            "random": run(
                env,
                a.n,
                a.chunk,
                lambda s, tk, t: torch.randint(0, C.N_ACTIONS, (len(s),), device=s.device),
            ),
        }
        print(tag, out[tag], flush=True)
        del env, wm
        torch.cuda.empty_cache()
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
