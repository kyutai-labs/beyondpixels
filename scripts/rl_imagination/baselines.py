"""Fixed policies on the held-out test starts: in RocketSim, and imagined in every ladder model.

    random     uniform over the 36 actions
    scripted   drive at the ball (steer toward it, boost when facing it; common.scripted_action)

and, with --policies, any trained policy_<it>.pt (cross-evaluation: a policy trained in one model,
imagined in all the others). The gap between a fixed policy's imagined and RocketSim returns is a
model's imagination bias with no optimisation pressure on it; a trained policy's extra gap over
that is exploitation.

    python scripts/rl_imagination/baselines.py --out <ROOT>/baselines.json [--widths 256,...]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import common as C
import torch
from train import Env, Policy, policy_obs, sample

from training.hub import resolve_path

WIDTHS = (256, 384, 512, 704, 1024, 1472, 2048, 2304)


@torch.no_grad()
def run(env: Env, n: int, act, seed: int = 12345, chunk: int = 1024) -> dict:
    """In chunks of `chunk` episodes for a world model (the training batch: a wide model's
    eager prefill does not fit 2048), in one batch for RocketSim."""
    torch.manual_seed(seed)
    gen = torch.Generator(device=env.device).manual_seed(seed)
    step = n if env.kind == "rs" else chunk
    parts = [_run(env, idx, act, gen) for idx in torch.arange(n).split(step)]
    ret = torch.cat([p[0] for p in parts])
    touched = torch.cat([p[1] for p in parts])
    out = {
        "return": ret.mean().item(),
        "return_sd": ret.std().item(),
        "touch": touched.float().mean().item(),
    }
    hit = env.true_hit()
    if hit is not None:
        out["hit"] = hit.float().mean().item()
    return out


def _run(env: Env, idx: torch.Tensor, act, gen):
    n = len(idx)
    s = env.reset(idx)
    ego = env.ego
    d_prev = C.ball_distance(s, ego)
    alive = torch.ones(n, dtype=torch.bool, device=s.device)
    ret = torch.zeros(n, device=s.device)
    for t in range(C.HORIZON):
        a = act(s, ego, t, gen)
        s = env.step(a)
        d = C.ball_distance(s, ego)
        r, touched = C.step_reward(d_prev, d, alive)
        ret += r
        alive &= ~touched
        d_prev = d
    return ret, ~alive


def fixed_policies() -> dict:
    return {
        "random": lambda s, e, t, g: torch.randint(
            0, C.N_ACTIONS, (len(s),), generator=g, device=s.device
        ),
        "scripted": lambda s, e, t, g: C.scripted_action(s, e),
    }


def trained_policy(path: str | Path, device):
    pol = Policy().to(device)
    # a file, or a released one: hf:rl_policies/reach/<file> (training.hub)
    pol.load_state_dict(torch.load(resolve_path(path), map_location=device))
    return lambda s, e, t, g: sample(pol.pi(policy_obs(s, e, t)), g)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-starts", type=Path, default=C.ROOT / "starts_test.pt")
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--widths", default=",".join(map(str, WIDTHS)))
    ap.add_argument(
        "--policies",
        nargs="*",
        default=[],
        help="name=path/to/policy_XXXX.pt (or hf:rl_policies/reach/<file>)",
    )
    ap.add_argument("--no-fixed", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    device = torch.device("cuda")
    test = torch.load(args.test_starts)
    n = min(args.n, len(test["states"]))
    pols = {} if args.no_fixed else fixed_policies()
    for spec in args.policies:
        name, path = spec.split("=", 1)
        pols[name] = trained_policy(path, device)
    report = {"n": n}
    rs = Env("rs", test, n, device)
    for name, pol in pols.items():
        report[f"rocketsim/{name}"] = run(rs, n, pol)
        print(name, report[f"rocketsim/{name}"], flush=True)
    import fig3_transition_ladder

    from physical_world_model.model import PhysicalWorldModel

    for w in [int(x) for x in args.widths.split(",") if x]:
        ckpt = fig3_transition_ladder.checkpoint(w)
        wm = PhysicalWorldModel.load_from_checkpoint(ckpt, device=device).eval()
        env = Env("wm", test, n, device, wm=wm)
        env.env.compile_mode = "reduce-overhead"
        for name, pol in pols.items():
            tic = time.time()
            report[f"w{w}/{name}"] = run(env, n, pol) | {"sec": time.time() - tic}
            print(w, name, report[f"w{w}/{name}"], flush=True)
        del wm, env
        torch.cuda.empty_cache()
        torch._dynamo.reset()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
