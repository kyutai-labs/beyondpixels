"""PPO on a ViZDoom task (common.py) inside a transition model (the Rocket League study's train.py,
same algorithm and hyper-parameters). One process, one GPU.

Every iteration draws `--batch` start windows from the train starts, rolls them out H model steps
in the world model with the current policy, and takes a PPO update (GAE, clipped ratio, entropy
bonus, 4 epochs x 8 minibatches). The training cost is the wall-clock of rollouts + updates (the
process holds one GPU, so GPU-hours = that wall-clock); evaluation is excluded.

The policy is saved on two grids, policy-training GPU-hours (--save-hours) and imagined env steps
(--save-steps), and at the end; at each save it is scored in this model on the held-out test starts
(the imagined return and success, per start, fixed sampling seed). Real-engine scores come later
from eval_real.py on the saved policies (CPU workers), on the same starts and seed.

Resumable: a training state (policy, optimiser, RNG, clocks, logs) is written every few minutes
and at each save; a restart with the same --out continues from it (for preemptible partitions).

    python scripts/vizdoom_rl/train.py --task nav --checkpoint <transition ckpt> --seed 0 \
        --gpu-hours 1.5 --out <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import common as C
import torch


def load_starts(path, device):
    st = torch.load(path, weights_only=False)
    return st


class WMEnv:
    def __init__(self, wm, starts, task: str, device, compile_mode):
        from wm_env import WorldModelEnv

        self.env = WorldModelEnv(wm, compile_mode=compile_mode)
        self.starts, self.device = starts, device
        self.task = C.Task(task, C.MapGeometry(device))
        self.ctx = starts["context"]
        self.keys = starts["context_keys"]

    def reset(self, idx):
        st, d = self.starts, self.device
        s0 = self.env.reset(self.ctx[idx].to(d), self.keys[idx].to(d).float())
        self.task.reset(s0, st["map_id"][idx].to(d), st["target"][idx].to(d))
        return s0

    def step(self, a):
        return self.env.step(a)


@torch.no_grad()
def rollout(env: WMEnv, idx, policy, gen, greedy=False, record=False, actor=None):
    """actor(s, task, t) -> action ids overrides the policy (baselines)."""
    s = env.reset(idx)
    task = env.task
    n = len(idx)
    ret = torch.zeros(n, device=s.device)
    buf = {k: [] for k in ("obs", "act", "logp", "val", "rew", "valid", "done")}
    for t in range(task.H):
        alive = task.alive.clone()
        if actor is not None:
            a = actor(s, task, t)
        else:
            obs = C.observe(s, task, t)
            logits = policy.pi(obs)
            a = C.sample(logits, gen, greedy)
        s = env.step(a)
        r, done = task.step(s, a)
        if record:
            logp = torch.log_softmax(logits.float(), -1).gather(-1, a[:, None]).squeeze(-1)
            buf["obs"].append(obs)
            buf["act"].append(a)
            buf["logp"].append(logp)
            buf["val"].append(policy.value(obs))
            buf["rew"].append(r)
            buf["valid"].append(alive)
            buf["done"].append(done | (t == task.H - 1))
        ret += r
        if not task.alive.any():
            break
    out = {
        "return": ret,
        "success": task.success.clone(),
        "died": task.died.clone(),
        "reached": task.reached.clone(),
        "T": t + 1,
    }
    if record:
        out["buf"] = {k: torch.stack(v) for k, v in buf.items()}
    return out


def rollout_chunked(env, idx, policy, gen, chunk: int, record=False):
    """`rollout` over `idx` in sub-batches of `chunk` episodes, one after the other, concatenated:
    the wide models' prefill of 1024 x 39 frames does not fit one GPU. Same episodes per
    iteration, same algorithm."""
    if chunk >= len(idx):
        r = rollout(env, idx, policy, gen, record=record)
        r["steps"] = len(idx) * r["T"]
        return r
    parts = [rollout(env, sub, policy, gen, record=record) for sub in idx.split(chunk)]
    H = env.task.H
    out = {k: torch.cat([p[k] for p in parts]) for k in parts[0] if k not in ("buf", "T")}
    out["T"] = max(p["T"] for p in parts)
    out["steps"] = sum(len(sub) * p["T"] for sub, p in zip(idx.split(chunk), parts))
    if record:
        bufs = []
        for p in parts:  # pad each chunk's buffers to H (masked: valid False, done True)
            b, T = p["buf"], p["buf"]["rew"].shape[0]
            if T < H:
                pad = {
                    k: torch.zeros((H - T,) + v.shape[1:], dtype=v.dtype, device=v.device)
                    for k, v in b.items()
                }
                pad["done"] = torch.ones_like(pad["done"])
                b = {k: torch.cat([b[k], pad[k]]) for k in b}
            bufs.append(b)
        out["buf"] = {k: torch.cat([b[k] for b in bufs], dim=1) for k in bufs[0]}
    return out


def ppo_update(policy, opt, buf, args):
    H, N = buf["rew"].shape
    adv = torch.zeros(H, N, device=buf["rew"].device)
    last = torch.zeros(N, device=adv.device)
    for t in reversed(range(H)):
        nonterminal = (~buf["done"][t]).float()
        next_v = buf["val"][t + 1] if t + 1 < H else torch.zeros_like(last)
        delta = buf["rew"][t] + args.gamma * next_v * nonterminal - buf["val"][t]
        last = delta + args.gamma * args.lam * nonterminal * last
        adv[t] = last
    ret = adv + buf["val"]
    valid = buf["valid"].reshape(-1)
    flat = lambda x: x.reshape(H * N, *x.shape[2:])[valid]  # noqa: E731
    obs, act, logp_old, adv_f, ret_f = (
        flat(x) for x in (buf["obs"], buf["act"], buf["logp"], adv, ret)
    )
    adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-8)
    m = len(obs)
    stats = []
    for _ in range(args.epochs):
        perm = torch.randperm(m, device=obs.device)
        for mb in perm.split(max(1, m // args.minibatches)):
            logits = policy.pi(obs[mb])
            logp_all = torch.log_softmax(logits, -1)
            logp = logp_all.gather(-1, act[mb][:, None]).squeeze(-1)
            ratio = (logp - logp_old[mb]).exp()
            pg = -torch.min(
                ratio * adv_f[mb], ratio.clamp(1 - args.clip, 1 + args.clip) * adv_f[mb]
            ).mean()
            v_loss = 0.5 * (policy.value(obs[mb]) - ret_f[mb]).pow(2).mean()
            ent = -(logp_all.exp() * logp_all).sum(-1).mean()
            loss = pg + args.vf_coef * v_loss - args.ent_coef * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
            opt.step()
            stats.append([pg.item(), v_loss.item(), ent.item()])
    s = torch.tensor(stats).mean(0).tolist()
    return {"pg_loss": s[0], "v_loss": s[1], "entropy": s[2], "transitions": m}


EVAL_SEED = 12345


def evaluate(policy, env: WMEnv, n: int, chunk: int, actor=None) -> dict:
    """Imagined episodes from the first n test starts, fixed sampling and model-noise seeds."""
    gen = torch.Generator(device=env.device).manual_seed(EVAL_SEED)
    fork = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=fork):
        torch.manual_seed(EVAL_SEED)
        parts = [
            rollout(env, idx, policy, gen, actor=actor) for idx in torch.arange(n).split(chunk)
        ]
    r = {k: torch.cat([p[k] for p in parts]).cpu() for k in parts[0] if k != "T"}
    return {
        "imagined/return": r["return"].mean().item(),
        "imagined/success": r["success"].float().mean().item(),
        "imagined/died": r["died"].float().mean().item(),
        "imagined/reached": r["reached"].float().mean().item(),
        "per_start": {
            "return": r["return"].tolist(),
            "success": r["success"].int().tolist(),
            "reached": r["reached"].int().tolist(),
            "died": r["died"].int().tolist(),
        },
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--task", choices=C.HORIZON, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--seed", type=int, default=0)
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
    ap.add_argument("--gpu-hours", type=float, default=1.5)
    ap.add_argument(
        "--max-steps", type=float, default=None, help="also stop at this many env steps"
    )
    ap.add_argument(
        "--save-hours", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    )
    ap.add_argument(
        "--save-steps",
        type=float,
        nargs="+",
        default=[0.25e6, 0.5e6, 1e6, 2e6, 4e6, 8e6, 16e6, 32e6, 64e6, 128e6],
    )
    ap.add_argument("--test-n", type=int, default=1024)
    ap.add_argument("--train-starts", default=None)
    ap.add_argument("--test-starts", default=None)
    ap.add_argument("--compile-mode", default="reduce-overhead")
    ap.add_argument("--chunk", type=int, default=1024, help="rollout sub-batch (memory only)")
    ap.add_argument(
        "--max-wall-hours",
        type=float,
        default=None,
        help="leave (state saved) after this much wall-clock in this allocation; rerun to resume",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.train_starts = args.train_starts or str(C.ROOT / f"starts/{args.task}_train.pt")
    args.test_starts = args.test_starts or str(C.ROOT / f"starts/{args.task}_test.pt")
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "summary.json").exists():
        print("done already", flush=True)
        return
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    compile_mode = None if args.compile_mode == "none" else args.compile_mode

    from wm_env import load_wm

    wm = load_wm(args.checkpoint, device)
    train = load_starts(args.train_starts, device)
    test = load_starts(args.test_starts, device)
    test_n = min(args.test_n, len(test["key"]))
    info = {
        "args": {k: str(v) for k, v in vars(args).items()}, "test_n": test_n,
        "train_n": len(train["key"]), "checkpoint": args.checkpoint,
        "wm_params": sum(p.numel() for p in wm.parameters()), "hidden_dim": wm.config.hidden_dim,
        "sampler_steps": wm.config.n_diffusion_steps,
    }  # fmt: skip
    env = WMEnv(wm, train, args.task, device, compile_mode)
    eval_env = WMEnv(wm, test, args.task, device, None)  # another batch size: keep the graphs
    policy = C.Policy().to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    (args.out / "info.json").write_text(json.dumps(info, indent=1))

    state_path = args.out / "train_state.pt"
    train_sec, steps, it = 0.0, 0, 0
    saved = set()
    if state_path.exists():
        st = torch.load(state_path, weights_only=False)
        policy.load_state_dict(st["policy"])
        opt.load_state_dict(st["opt"])
        train_sec, steps, it, saved = st["train_sec"], st["steps"], st["it"], set(st["saved"])
        torch.set_rng_state(st["rng"])
        torch.cuda.set_rng_state(st["cuda_rng"])
        gen.set_state(st["gen"])
        print(f"resumed at it {it}, {train_sec / 3600:.3f} GPU-h, {steps} steps", flush=True)

    def checkpoint_state():
        tmp = state_path.with_suffix(".tmp")
        torch.save(
            {
                "policy": policy.state_dict(), "opt": opt.state_dict(), "train_sec": train_sec,
                "steps": steps, "it": it, "saved": sorted(saved), "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(), "gen": gen.get_state(),
            },
            tmp,
        )  # fmt: skip
        os.replace(tmp, state_path)

    def save(tag: str):
        tic = time.time()
        torch.save(policy.state_dict(), args.out / f"policy_{tag}.pt")
        ev = evaluate(policy, eval_env, test_n, chunk=min(args.chunk, 1024))
        per = ev.pop("per_start")
        row = {"tag": tag, "iter": it, "env_steps": steps, "train_sec": train_sec,
               "gpu_hours": train_sec / 3600, **ev, "eval_sec": time.time() - tic}  # fmt: skip
        with open(args.out / "evals.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        (args.out / f"imagined_{tag}.json").write_text(json.dumps(per))
        print(json.dumps(row), flush=True)
        saved.add(tag)
        checkpoint_state()

    # torch.compile / CUDA-graph capture is a one-time cost outside the budget
    rollout(env, torch.arange(min(args.chunk, args.batch)) % len(train["key"]), policy, gen)
    if "h0.000" not in saved:
        save("h0.000")
    log = open(args.out / "log.jsonl", "a")
    last_ckpt = time.time()
    alloc_start = time.time()
    while True:
        torch.cuda.synchronize()
        tic = time.time()
        it += 1
        idx = torch.randint(
            0,
            len(train["key"]),
            (args.batch,),
            generator=torch.Generator().manual_seed(args.seed * 100003 + it),
        )
        r = rollout_chunked(env, idx, policy, gen, args.chunk, record=True)
        torch.cuda.synchronize()
        t_roll = time.time() - tic
        n_steps = r[
            "steps"
        ]  # simulated env steps (finished envs ride along)  # simulated env steps (finished envs ride along)
        stats = ppo_update(policy, opt, r["buf"], args)
        torch.cuda.synchronize()
        train_sec += time.time() - tic
        steps += n_steps
        row = {
            "iter": it, "env_steps": steps, "train_sec": train_sec, "rollout_sec": t_roll,
            "steps_per_sec": n_steps / t_roll, "train_return": r["return"].mean().item(),
            "train_success": r["success"].float().mean().item(), **stats,
        }  # fmt: skip
        log.write(json.dumps(row) + "\n")
        log.flush()
        if it % 10 == 0:
            print(json.dumps(row), flush=True)
        for h in args.save_hours:
            tag = f"h{h:.3f}"
            if train_sec >= h * 3600 and tag not in saved:
                save(tag)
        for s_ in args.save_steps:
            tag = f"s{int(s_)}"
            if steps >= s_ and tag not in saved:
                save(tag)
        if time.time() - last_ckpt > 600:
            checkpoint_state()
            last_ckpt = time.time()
        over = train_sec >= args.gpu_hours * 3600 or (args.max_steps and steps >= args.max_steps)
        if over:
            break
        if args.max_wall_hours and time.time() - alloc_start > args.max_wall_hours * 3600:
            checkpoint_state()
            print("wall budget of this allocation reached; rerun to resume", flush=True)
            return
    save("final")
    summary = {**info, "train_sec": train_sec, "env_steps": steps, "iters": it,
               "gpu_hours": train_sec / 3600, "steps_per_sec": steps / train_sec}  # fmt: skip
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
