"""PPO in a world model or in RocketSim, with a choice of task (tasks.py) and horizon, and
checkpoint/resume. `train.py` produced the step- and compute-matched reach results and is kept
unchanged; this trainer runs the same algorithm (train.ppo_update, identical hyper-parameters) for
the harder tasks and the longer runs:

    --task reach|direct|power     reward and success (tasks.py)
    --horizon N                   episode length in 10 fps frames (start files must hold >= N
                                  recorded future frames for RocketSim's other cars)
    --gpu-hours B                 stop at B hours of training wall-clock (evaluation excluded)
    --eval-every-hours h          evaluate + save the policy on a GPU-hour grid

Resume: the run's state (policy, optimizer, iteration, training clock, RNG states, eval clock) is
written to <out>/ckpt.pt at every evaluation and at least every two minutes; a run started on an
existing <out> continues from it, so the runs can live on short or preemptible allocations.

The policy observes common.observe's 23 features, the task's extra features (the target direction
in the car's frame for direct/power), and the fraction of the episode left.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import common as C
import tasks as T
import torch
from train import Env, ppo_update, sample


class Policy(C.ActorCritic):
    def __init__(self, obs_dim: int):
        super().__init__(obs_dim=obs_dim)


def obs_of(task, s, ego, t):
    left = torch.full((len(s), 1), 1.0 - t / C.HORIZON, device=s.device)
    return torch.cat([C.observe(s, ego), task.extra(s, ego), left], dim=-1)


@torch.no_grad()
def rollout(env: Env, idx, policy, task, gen, record=False, keep_states=False):
    s = env.reset(idx)
    ego = env.ego
    task.reset(s, ego)
    ret = torch.zeros(len(idx), device=s.device)
    buf = {k: [] for k in ("obs", "act", "logp", "val", "rew", "valid", "done")}
    states, acts = [s.cpu()] if keep_states else None, []
    for t in range(C.HORIZON):
        obs = obs_of(task, s, ego, t)
        logits = policy.pi(obs)
        a = sample(logits, gen)
        s = env.step(a)
        r, done, valid = task.step(t, s, ego, env.true_hit())
        if record:
            buf["obs"].append(obs)
            buf["act"].append(a)
            buf["logp"].append(
                torch.log_softmax(logits.float(), -1).gather(-1, a[:, None]).squeeze(-1)
            )
            buf["val"].append(policy.value(obs))
            buf["rew"].append(r)
            buf["valid"].append(valid)
            buf["done"].append(done | (t == C.HORIZON - 1))
        if keep_states:
            states.append(s.cpu())
            acts.append(a.cpu())
        ret += r
    out = {"return": ret, **task.results()}
    if record:
        out["buf"] = {k: torch.stack(v) for k, v in buf.items()}
    if keep_states:
        out["states"] = torch.stack(states, 1)
        out["actions"] = torch.stack(acts, 1)
    return out


def cat_parts(parts):
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0] if k != "buf"}


def evaluate(policy, envs, task, seed, chunk):
    out = {}
    for name, env in envs.items():
        gen = torch.Generator(device=env.device).manual_seed(seed)
        fork = [torch.cuda.current_device()] if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=fork):
            torch.manual_seed(seed)
            step = env.n if env.kind == "rs" else min(env.n, chunk)
            r = cat_parts(
                [rollout(env, i, policy, task, gen) for i in torch.arange(env.n).split(step)]
            )
        out[f"{name}/return"] = r["return"].mean().item()
        out[f"{name}/return_sd"] = r["return"].std().item()
        out[f"{name}/touch"] = r["touch"].float().mean().item()
        out[f"{name}/success"] = r["success"].float().mean().item()
        if env.kind == "rs":
            out[f"{name}/hit"] = r["real_contact"].float().mean().item()
            out[f"{name}/real_success"] = r["real_success"].float().mean().item()
            if "real_value" in r:
                v = r["real_value"]
                for thr in T.THRESHOLDS[task.name]:
                    out[f"{name}/real_success@{thr:g}"] = (
                        (r["real_contact"] & (torch.nan_to_num(v, -1e9) > thr))
                        .float()
                        .mean()
                        .item()
                    )
                if r["real_contact"].any():
                    out[f"{name}/real_value_mean"] = torch.nanmean(v[r["real_contact"]]).item()
        if "value" in r and r["touch"].any():
            out[f"{name}/value_mean"] = torch.nanmean(r["value"][r["touch"]]).item()
    return out


def save_ckpt(path: Path, state: dict):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--env", choices=("wm", "rs"), required=True)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--task", choices=("reach", "direct", "power"), default="reach")
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=1_000_000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=1_000_000)
    ap.add_argument("--eval-every-hours", type=float, default=None)
    ap.add_argument("--gpu-hours", type=float, default=None)
    ap.add_argument("--test-n", type=int, default=2048)
    ap.add_argument("--eval-chunk", type=int, default=512)
    ap.add_argument("--train-starts", type=Path, default=C.ROOT / "starts_train.pt")
    ap.add_argument("--test-starts", type=Path, default=C.ROOT / "starts_test.pt")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    C.HORIZON = args.horizon
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    task = T.make(args.task)
    train = torch.load(args.train_starts)
    test = torch.load(args.test_starts)
    for st in (train, test):
        assert st["states"].shape[1] >= C.N_CONTEXT + args.horizon, (
            "start windows shorter than the horizon"
        )
    test_n = min(args.test_n, len(test["states"]))
    info = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "test_n": test_n,
        "train_n": len(train["states"]),
    }

    wm = None
    if args.env == "wm":
        import fig3_transition_ladder

        from physical_world_model.model import PhysicalWorldModel

        ckpt = fig3_transition_ladder.checkpoint(args.width)
        wm = (
            PhysicalWorldModel.load_from_checkpoint(ckpt, device=device)
            .eval()
            .requires_grad_(False)
        )
        info |= {"checkpoint": ckpt, "wm_params": sum(p.numel() for p in wm.parameters())}
    env = Env(args.env, train, args.batch, device, wm=wm)
    if args.env == "wm":
        env.env.compile_mode = "reduce-overhead"
    eval_envs = {"rocketsim": Env("rs", test, test_n, device)}
    if args.env == "wm":
        eval_envs["imagined"] = Env("wm", test, test_n, device, wm=wm)
        eval_envs["imagined"].env.compile_mode = None

    obs_dim = C.OBS_DIM + task.extra_obs + 1
    policy = Policy(obs_dim).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    torch.manual_seed(args.seed)
    ck_path = args.out / "ckpt.pt"
    st = {
        "it": 0,
        "train_sec": 0.0,
        "steps": 0,
        "next_eval_h": args.eval_every_hours or 0.0,
        "last": None,
    }
    resumed = ck_path.exists()
    if resumed:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        policy.load_state_dict(ck["policy"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"])
        torch.set_rng_state(ck["cpu_rng"])
        if torch.cuda.is_available() and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"])
        st = ck["state"]
        print(f"resumed at iteration {st['it']} ({st['train_sec'] / 3600:.3f} GPU-h)", flush=True)
    else:
        (args.out / "info.json").write_text(json.dumps(info, indent=1))
    mode = "a" if resumed else "w"
    log = open(args.out / "log.jsonl", mode)
    evals = open(args.out / "evals.jsonl", mode)

    def checkpoint():
        save_ckpt(ck_path, {
            "policy": policy.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            "state": st,
        })  # fmt: skip

    def do_eval():
        tic = time.time()
        row = {"iter": st["it"], "env_steps": st["steps"], "train_sec": st["train_sec"],
               **evaluate(policy, eval_envs, task, 12345, args.eval_chunk)}  # fmt: skip
        row["eval_sec"] = time.time() - tic
        evals.write(json.dumps(row) + "\n")
        evals.flush()
        torch.save(policy.state_dict(), args.out / f"policy_{st['it']:05d}.pt")
        print(json.dumps(row), flush=True)
        st["last"] = row
        checkpoint()

    # untimed: CUDA-graph capture happens on the first rollout of a process
    with torch.random.fork_rng(
        devices=[torch.cuda.current_device()] if torch.cuda.is_available() else []
    ):
        rollout(env, torch.arange(args.batch) % len(train["states"]), policy, task,
                torch.Generator(device=device).manual_seed(999))  # fmt: skip
    if not resumed:
        do_eval()
    last_ck = time.time()
    while st["it"] < args.iters:
        if args.gpu_hours is not None and st["train_sec"] >= args.gpu_hours * 3600:
            break
        it = st["it"] + 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        tic = time.time()
        idx = torch.randint(0, len(train["states"]), (args.batch,),
                            generator=torch.Generator().manual_seed(args.seed * 100003 + it))  # fmt: skip
        r = rollout(env, idx, policy, task, gen, record=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_roll = time.time() - tic
        stats = ppo_update(policy, opt, r["buf"], args)
        if device.type == "cuda":
            torch.cuda.synchronize()
        st["train_sec"] += time.time() - tic
        st["steps"] += args.batch * C.HORIZON
        st["it"] = it
        row = {"iter": it, "env_steps": st["steps"], "train_sec": st["train_sec"], "rollout_sec": t_roll,
               "steps_per_sec": args.batch * C.HORIZON / t_roll, "train_return": r["return"].mean().item(),
               "train_success": r["success"].float().mean().item(), **stats}  # fmt: skip
        log.write(json.dumps(row) + "\n")
        log.flush()
        over = args.gpu_hours is not None and st["train_sec"] >= args.gpu_hours * 3600
        on_clock = args.eval_every_hours is not None and st["train_sec"] >= st["next_eval_h"] * 3600
        while args.eval_every_hours is not None and st["train_sec"] >= st["next_eval_h"] * 3600:
            st["next_eval_h"] += args.eval_every_hours
        if it % args.eval_every == 0 or it == args.iters or over or on_clock:
            do_eval()
            last_ck = time.time()
        elif time.time() - last_ck > 120:
            checkpoint()
            last_ck = time.time()
    if st["last"] is None or st["last"]["iter"] != st["it"]:
        do_eval()
    summary = {**info, "final": st["last"], "train_sec": st["train_sec"], "env_steps": st["steps"],
               "gpu_hours": st["train_sec"] / 3600 if device.type == "cuda" else 0.0}  # fmt: skip
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
