"""Policies of known real performance, closed loop in a world model (the policy-independent bias):
scripted, random, and the dataset ego's logged keys (open loop), on the held-out starts, plus
optionally saved policies' real-engine action sequences replayed open loop ("same actions").

    run_gpu.sh scripts/vizdoom_rl/baselines_wm.py --checkpoint <ckpt> --tag w1024 --out <json>
"""

from __future__ import annotations

import argparse
import json

import common as C
import torch
import train as T
from wm_env import load_wm


@torch.no_grad()
def open_loop(
    env: T.WMEnv, keys: torch.Tensor, chunk: int = 1024, lengths=None, action_ids=None
) -> dict:
    """(N, H, 11) key vectors replayed open loop from the first N starts. With `lengths`, an
    event only counts within the first lengths[i] steps (the real episode's length)."""
    outs = []
    torch.manual_seed(T.EVAL_SEED)
    for idx in torch.arange(len(keys)).split(chunk):
        env.reset(idx)
        task = env.task
        k = keys[idx].to(env.device).float()
        a_ids = (action_ids[idx].to(env.device) if action_ids is not None
                 else torch.zeros(len(idx), k.shape[1], dtype=torch.long, device=env.device))  # fmt: skip
        L = (lengths[idx] if lengths is not None else torch.full((len(idx),), task.H)).to(
            env.device
        )
        for t in range(task.H):
            s = env.env.step_keys(k[:, t])
            task.alive &= t < L  # past the real episode's end: no more events
            task.step(s, a_ids[:, t])
        outs.append(
            {"success": task.success.cpu(), "reached": task.reached.cpu(), "died": task.died.cpu()}
        )
    return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}


def same_actions(env, real_json: str, n: int, chunk: int = 1024) -> dict:
    """The actions a policy executed in the real engine (eval_real.py), replayed open loop."""
    rj = json.load(open(real_json))
    acts = rj["actions"][:n]
    H = env.task.H
    ids = torch.zeros(len(acts), H, dtype=torch.long)
    lengths = torch.tensor([len(x) for x in acts])
    for i, x in enumerate(acts):
        if x:
            ids[i, : len(x)] = torch.tensor(x)
    keys = C.ACTION_TABLE[ids]
    ol = open_loop(env, keys, chunk=chunk, lengths=lengths, action_ids=ids)
    real = torch.tensor(rj["per_start"]["success"][:n], dtype=torch.bool)
    im = ol["success"]
    return {
        "imagined/success": im.float().mean().item(), "real/success": real.float().mean().item(),
        "both": (im & real).float().mean().item(), "imagined_only": (im & ~real).float().mean().item(),
        "real_only": (~im & real).float().mean().item(), "neither": (~im & ~real).float().mean().item(),
        "imagined/reached": ol["reached"].float().mean().item(),
        "real/reached": float(sum(rj["per_start"]["reached"][:n]) / n) if "reached" in rj["per_start"] else None,
    }  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tasks", nargs="+", default=["nav", "combat"])
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument(
        "--same-actions", nargs="*", default=[], help="<task>:<policy .real.json> pairs"
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    wm = load_wm(a.checkpoint, dev)
    res = {
        "tag": a.tag,
        "checkpoint": a.checkpoint,
        "params": sum(p.numel() for p in wm.parameters()),
    }
    for task in a.tasks:
        st = torch.load(C.ROOT / f"starts/{task}_test.pt", weights_only=False)
        env = T.WMEnv(wm, st, task, dev, None)
        n = min(a.n, len(st["key"]))
        pol = C.Policy().to(dev)
        actors = {
            "scripted": lambda s, tk, t: C.scripted(s, tk, t),
            "random": lambda s, tk, t: torch.randint(0, C.N_ACTIONS, (len(s),), device=s.device),
        }
        for name, actor in actors.items():
            ev = T.evaluate(pol, env, n, a.chunk, actor=actor)
            res[f"{task}/{name}"] = ev
            print(task, name, {k: v for k, v in ev.items() if k != "per_start"}, flush=True)
        ol = open_loop(env, st["future_keys"][:n], chunk=a.chunk)
        res[f"{task}/keys"] = {
            "imagined/success": ol["success"].float().mean().item(),
            "imagined/reached": ol["reached"].float().mean().item(),
            "per_start": {
                "success": ol["success"].int().tolist(),
                "reached": ol["reached"].int().tolist(),
            },
        }
        print(task, "keys", res[f"{task}/keys"]["imagined/success"], flush=True)
        for pair in a.same_actions:
            t_, path = pair.split(":", 1)
            if t_ == task:
                res[f"{task}/same_actions/{path}"] = same_actions(env, path, n, a.chunk)
                print(task, "same actions", path, res[f"{task}/same_actions/{path}"], flush=True)
            # also the real baselines' executed actions
        for pol in ("scripted", "random"):
            p = C.ROOT / f"baselines/{task}_{pol}.real.json"
            if p.exists():
                res[f"{task}/same_actions_{pol}"] = same_actions(env, str(p), n, a.chunk)
        del env
        torch.cuda.empty_cache()
    json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
