"""PPO directly in ViZDoom (the ceiling): train.py's algorithm and hyper-parameters, the same train
starts and task, with rollouts in the real engine (real_env.py worker pool, every episode a replay
reset) instead of a world model. The policy is updated on CPU in this process; workers read the
current policy from a file each iteration. Saved on the same env-step grid as train.py; real-engine
scores of the saved policies come from eval_real.py. Resumable like train.py.

    run_engine.sh scripts/vizdoom_rl/train_real.py --task nav --seed 0 --max-steps 20e6 --procs 200 --out <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import common as C
import real_env as R
import torch
from train import ppo_update


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--task", choices=C.HORIZON, required=True)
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
    ap.add_argument("--max-steps", type=float, required=True)
    ap.add_argument(
        "--max-hours", type=float, default=None, help="stop this allocation after (wall)"
    )
    ap.add_argument(
        "--save-steps",
        type=float,
        nargs="+",
        default=[0.25e6, 0.5e6, 1e6, 2e6, 4e6, 8e6, 16e6, 32e6, 64e6],
    )
    ap.add_argument("--train-starts", default=None)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    train = torch.load(
        args.train_starts or C.ROOT / f"starts/{args.task}_train.pt", weights_only=False
    )
    n_train = len(train["key"])
    policy = C.Policy()
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    state_path = args.out / "train_state.pt"
    wall, steps, it, saved = 0.0, 0, 0, set()
    if state_path.exists():
        st = torch.load(state_path, weights_only=False)
        policy.load_state_dict(st["policy"])
        opt.load_state_dict(st["opt"])
        wall, steps, it, saved = st["wall"], st["steps"], st["it"], set(st["saved"])
        torch.set_rng_state(st["rng"])
        print(f"resumed at it {it}, {steps} steps", flush=True)
    (args.out / "info.json").write_text(
        json.dumps(
            {"args": {k: str(v) for k, v in vars(args).items()}, "train_n": n_train}, indent=1
        )
    )
    pool = R.RealPool(train, args.task, args.procs)
    log = open(args.out / "log.jsonl", "a")
    start_alloc = time.time()

    def save(tag):
        torch.save(policy.state_dict(), args.out / f"policy_{tag}.pt")
        saved.add(tag)
        tmp = state_path.with_suffix(".tmp")
        torch.save({"policy": policy.state_dict(), "opt": opt.state_dict(), "wall": wall, "steps": steps,
                    "it": it, "saved": sorted(saved), "rng": torch.get_rng_state()}, tmp)  # fmt: skip
        os.replace(tmp, state_path)

    if "s0" not in saved:
        save("s0")
    H = C.HORIZON[args.task]
    while steps < args.max_steps:
        tic = time.time()
        it += 1
        g = torch.Generator().manual_seed(args.seed * 100003 + it)
        idx = torch.randint(0, n_train, (args.batch,), generator=g).sort().values  # episode-grouped
        ppath = args.out / f".policy_it{it}.pt"  # a new name per iteration: workers cache by path
        torch.save(policy.state_dict(), ppath)
        old = args.out / f".policy_it{it - 2}.pt"
        if old.exists():
            old.unlink()
        seeds = torch.randint(0, 2**31 - 1, (args.batch,), generator=g)
        res = pool.run(
            [(int(i), str(ppath), int(s), True) for i, s in zip(idx, seeds)], chunksize=2
        )
        t_roll = time.time() - tic
        N = len(res)
        buf = {
            "obs": torch.zeros(H, N, C.OBS_DIM), "act": torch.zeros(H, N, dtype=torch.long),
            "logp": torch.zeros(H, N), "val": torch.zeros(H, N), "rew": torch.zeros(H, N),
            "valid": torch.zeros(H, N, dtype=torch.bool), "done": torch.ones(H, N, dtype=torch.bool),
        }  # fmt: skip
        for j, r in enumerate(res):
            b = r["buf"]
            T = len(b["act"])
            for k in ("obs", "act", "logp", "val", "rew", "done"):
                buf[k][:T, j] = b[k]
            buf["valid"][:T, j] = True
        stats = ppo_update(policy, opt, buf, args)
        wall += time.time() - tic
        n_steps = sum(r["steps"] for r in res)
        steps += args.batch * H  # the same count as train.py (finished envs ride along)
        row = {"iter": it, "env_steps": steps, "real_steps": n_steps, "wall_sec": wall, "rollout_sec": t_roll,
               "train_return": sum(r["ret"] for r in res) / N, "train_success": sum(r["success"] for r in res) / N,
               "reset_err_gt1": sum(r["reset_err"] > 1 for r in res) / N, **stats}  # fmt: skip
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)
        for s_ in args.save_steps:
            if steps >= s_ and f"s{int(s_)}" not in saved:
                save(f"s{int(s_)}")
        if it % 5 == 0:
            tmp = state_path.with_suffix(".tmp")
            torch.save({"policy": policy.state_dict(), "opt": opt.state_dict(), "wall": wall, "steps": steps,
                        "it": it, "saved": sorted(saved), "rng": torch.get_rng_state()}, tmp)  # fmt: skip
            os.replace(tmp, state_path)
        if args.max_hours and time.time() - start_alloc > args.max_hours * 3600:
            print("allocation budget reached; resume later", flush=True)
            break
    if steps >= args.max_steps:
        save("final")
        (args.out / "summary.json").write_text(
            json.dumps({"env_steps": steps, "iters": it, "wall_sec": wall}, indent=1)
        )
    pool.close()


if __name__ == "__main__":
    main()
