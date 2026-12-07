"""PPO on the reach-the-ball task (common.py), inside a world model or directly in RocketSim.

One process, one GPU. Every iteration draws `--batch` start windows from the train split, rolls
them out HORIZON frames in the training env with the current policy, and takes a standard PPO
update (GAE, clipped ratio, entropy bonus, 4 epochs). The same algorithm, hyper-parameters,
iterations and seeds for every env; only `--env` changes:

    --env wm --width W      the fig3_transition_ladder transition model of width W (SCWM)
    --env rs                RocketSim itself (model-free reference: the same env-step budget)

Every `--eval-every` iterations (and at the end) the policy is scored on the held-out test starts
in RocketSim (the "real" env: return, distance-touch and true car-ball contact) and, for a WM, in
that WM from the same starts (the imagined return; their difference is the imagination gap).
Evaluation time is excluded from the training cost, which is the wall-clock of rollouts + updates
(the process holds one GPU throughout, so GPU-hours = that wall-clock).

Writes <out>/log.jsonl (one row per iteration), <out>/evals.jsonl, <out>/policy_<it>.pt and
<out>/summary.json.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import common as C
import torch


def policy_obs(state: torch.Tensor, ego: torch.Tensor, t: int) -> torch.Tensor:
    obs = C.observe(state, ego)
    left = torch.full((len(obs), 1), 1.0 - t / C.HORIZON, device=obs.device)
    return torch.cat([obs, left], dim=-1)


POLICY_OBS_DIM = C.OBS_DIM + 1


class Policy(C.ActorCritic):
    def __init__(self):
        super().__init__(obs_dim=POLICY_OBS_DIM)


def sample(logits: torch.Tensor, gen: torch.Generator | None, greedy: bool = False):
    if greedy:
        return logits.argmax(-1)
    probs = torch.softmax(logits.float(), -1)
    return torch.multinomial(probs, 1, generator=gen).squeeze(-1)


# --- envs ------------------------------------------------------------------------------------
class Env:
    """reset(idx) / step(action ids) on one start set, states on `device`."""

    def __init__(self, kind: str, starts: dict, n: int, device, wm=None, chunk: int = 128):
        self.kind, self.starts, self.n, self.device = kind, starts, n, device
        if kind == "wm":
            from wm_env import WorldModelEnv

            self.env = WorldModelEnv(wm)
        elif kind == "dswm":
            from dswm_env import DSWMEnv

            self.env = DSWMEnv(wm, chunk=chunk)
        else:
            from rs_env import RocketSimBatch

            self.env = RocketSimBatch(n)

    def reset(self, idx: torch.Tensor):
        st = self.starts
        idx = idx.cpu()
        if self.kind == "dswm":  # per-camera starts (dswm_starts.py): the camera car is the ego
            self.ego = st["slot"][idx].to(self.device)
            d = self.device
            return self.env.reset(
                st["latents"][idx].to(d), st["states"][idx].to(d), st["keys"][idx].to(d),
                self.ego, st["map_id"][idx].to(d),
            )  # fmt: skip
        states, actions, ego = st["states"][idx], st["actions"][idx], st["ego_slot"][idx]
        self.ego = ego.to(self.device)
        if self.kind == "wm":
            return self.env.reset(
                states[:, : C.N_CONTEXT].to(self.device),
                actions[:, : C.N_CONTEXT].float().to(self.device),
                self.ego,
            )
        t0 = C.N_CONTEXT - 1
        return self.env.reset(states[:, t0], actions[:, t0:], ego).float().to(self.device)

    def step(self, a: torch.Tensor) -> torch.Tensor:
        if self.kind in ("wm", "dswm"):
            return self.env.step(a)
        keys = [C.KEYS_OF_ACTION[i] for i in a.tolist()]
        return self.env.step(keys).float().to(self.device)

    def true_hit(self) -> torch.Tensor | None:
        if self.kind == "rs":
            return torch.from_numpy(self.env.hit.copy())
        return None


@torch.no_grad()
def rollout(env: Env, idx, policy: Policy, gen, greedy=False, record=False):
    s = env.reset(idx)
    ego = env.ego
    n = len(idx)
    dev = s.device
    d_prev = C.ball_distance(s, ego)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    ret = torch.zeros(n, device=dev)
    buf = {k: [] for k in ("obs", "act", "logp", "val", "rew", "valid", "done")}
    for t in range(C.HORIZON):
        obs = policy_obs(s, ego, t)
        logits = policy.pi(obs)
        a = sample(logits, gen, greedy)
        s = env.step(a)
        d = C.ball_distance(s, ego)
        r, touched = C.step_reward(d_prev, d, alive)
        if record:
            logp = torch.log_softmax(logits.float(), -1).gather(-1, a[:, None]).squeeze(-1)
            buf["obs"].append(obs)
            buf["act"].append(a)
            buf["logp"].append(logp)
            buf["val"].append(policy.value(obs))
            buf["rew"].append(r)
            buf["valid"].append(alive.clone())
            buf["done"].append(touched | (t == C.HORIZON - 1))
        ret += r
        alive &= ~touched
        d_prev = d
    out = {"return": ret, "touched": ~alive}
    hit = env.true_hit()
    if hit is not None:
        out["hit"] = hit
    if record:
        out["buf"] = {k: torch.stack(v) for k, v in buf.items()}  # (H, N, ...)
    return out


def rollout_chunked(env: Env, idx, policy, gen, chunk: int, greedy=False, record=False):
    """`rollout` over `idx` in sub-batches of `chunk` episodes, one after the other (each for its
    whole horizon), concatenated: the DSWM's KV caches for 1024 episodes do not fit one GPU."""
    parts = [rollout(env, sub, policy, gen, greedy, record) for sub in idx.split(chunk)]
    out = {k: torch.cat([p[k] for p in parts]) for k in parts[0] if k != "buf"}
    if record:
        out["buf"] = {k: torch.cat([p["buf"][k] for p in parts], dim=1) for k in parts[0]["buf"]}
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


def evaluate(policy, envs: dict, test_n: int, seed: int, chunk: int = 1024) -> dict:
    out = {}
    for name, env in envs.items():
        gen = torch.Generator(device=env.device).manual_seed(seed)
        fork = [torch.cuda.current_device()] if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=fork):
            torch.manual_seed(seed)  # the WM sampler's noise, fixed per eval
            # world models in chunks of the training batch (a 2304-wide model's eager prefill
            # does not fit 2048 episodes); RocketSim in one batch
            step = env.n if env.kind == "rs" else min(env.n, chunk)
            parts = [rollout(env, idx, policy, gen) for idx in torch.arange(env.n).split(step)]
            r = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        out[f"{name}/return"] = r["return"].mean().item()
        out[f"{name}/return_sd"] = r["return"].std().item()
        out[f"{name}/touch"] = r["touched"].float().mean().item()
        if "hit" in r:
            out[f"{name}/hit"] = r["hit"].float().mean().item()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--env", choices=("wm", "rs", "dswm"), required=True)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument(
        "--checkpoint", default=None, help="a transition-model checkpoint instead of --width"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=100)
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
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument(
        "--eval-every-hours", type=float, default=None,
        help="also evaluate (and save the policy) each time training GPU-hours cross a multiple of "
        "this: the compute-matched ladder's curves are sampled on one GPU-hour grid",
    )  # fmt: skip
    ap.add_argument("--test-n", type=int, default=1024)
    ap.add_argument("--train-starts", type=Path, default=C.ROOT / "starts_train.pt")
    ap.add_argument("--test-starts", type=Path, default=C.ROOT / "starts_test.pt")
    ap.add_argument("--compile-mode", default="reduce-overhead", help="'none' for eager")
    ap.add_argument(
        "--dswm-checkpoint",
        default=os.environ.get("RLIMAG_DSWM_CHECKPOINT"),
        help="the size-matched DSWM's 250k checkpoint (1,158M; sweeps/paper/dswm_size_matched.py)",
    )
    ap.add_argument("--dswm-starts", type=Path, default=C.ROOT / "dswm_starts_train.pt")
    ap.add_argument(
        "--dswm-heldout", type=int, default=512, help="last N DSWM starts: imagined eval only"
    )
    ap.add_argument("--dswm-chunk", type=int, default=128)
    ap.add_argument(
        "--eval-chunk", type=int, default=None,
        help="WM eval sub-batch (default: --batch); smaller only lowers peak memory",
    )  # fmt: skip
    ap.add_argument(
        "--gpu-hours", type=float, default=None,
        help="stop once the training wall-clock reaches this budget (the equal-cost DSWM arm)",
    )  # fmt: skip
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)

    train = torch.load(args.train_starts)
    test = torch.load(args.test_starts)
    test_n = min(args.test_n, len(test["states"]))
    info = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "test_n": test_n,
        "train_n": len(train["states"]),
    }

    wm = None
    if args.env == "wm":
        from physical_world_model.model import PhysicalWorldModel

        ckpt = args.checkpoint
        if ckpt is None:
            import fig3_transition_ladder

            ckpt = fig3_transition_ladder.checkpoint(args.width)
        wm = PhysicalWorldModel.load_from_checkpoint(ckpt, device=device).eval()
        for p in wm.parameters():
            p.requires_grad_(False)
        info["checkpoint"] = ckpt
        info["wm_params"] = sum(p.numel() for p in wm.parameters())
        info["sampler_steps"] = wm.config.n_diffusion_steps
    if args.env == "dswm":
        from dswm_env import load_dswm

        wm = load_dswm(args.dswm_checkpoint, device, compile=args.compile_mode != "none")
        dstarts = torch.load(args.dswm_starts)
        n = len(dstarts["states"]) - args.dswm_heldout
        assert n > 0
        train = {k: (v[:n] if torch.is_tensor(v) else v) for k, v in dstarts.items()}
        heldout = {k: (v[n:] if torch.is_tensor(v) else v) for k, v in dstarts.items()}
        info.update(
            checkpoint=args.dswm_checkpoint, wm_params=sum(p.numel() for p in wm.parameters()),
            sampler_steps=wm.config.n_sampling_steps, train_n=n, dswm_heldout=args.dswm_heldout,
        )  # fmt: skip
    env = Env(args.env, train, args.batch, device, wm=wm, chunk=args.dswm_chunk)
    if args.env == "wm":
        env.env.compile_mode = None if args.compile_mode == "none" else args.compile_mode
    eval_envs = {"rocketsim": Env("rs", test, test_n, device)}
    if args.env == "wm":
        eval_envs["imagined"] = Env("wm", test, test_n, device, wm=wm)
        eval_envs[
            "imagined"
        ].env.compile_mode = None  # a second batch size: keep graphs for training
    if args.env == "dswm":
        # no test-split latents exist: imagined on held-out train-split windows never trained on
        eval_envs["imagined"] = Env(
            "dswm", heldout, args.dswm_heldout, device, wm=wm, chunk=args.dswm_chunk
        )

    policy = Policy().to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    (args.out / "info.json").write_text(json.dumps(info, indent=1))

    log = open(args.out / "log.jsonl", "w")
    evals = open(args.out / "evals.jsonl", "w")
    train_sec, steps = 0.0, 0

    def do_eval(it):
        tic = time.time()
        row = {
            "iter": it,
            "env_steps": steps,
            "train_sec": train_sec,
            **evaluate(
                policy,
                eval_envs,
                test_n,
                seed=12345,
                chunk=args.dswm_chunk if args.env == "dswm" else (args.eval_chunk or args.batch),
            ),
        }
        row["eval_sec"] = time.time() - tic
        evals.write(json.dumps(row) + "\n")
        evals.flush()
        torch.save(policy.state_dict(), args.out / f"policy_{it:04d}.pt")
        print(json.dumps(row), flush=True)
        return row

    # One untimed rollout first: torch.compile / CUDA-graph capture is a one-time cost that
    # does not belong to a training budget.
    if args.env == "wm":
        rollout(env, torch.arange(args.batch) % len(train["states"]), policy, gen)
    if args.env == "dswm":  # one chunk compiles every shape the chunked rollout uses
        rollout(env, torch.arange(args.dswm_chunk), policy, gen)
    do_eval(0)
    next_eval_h = args.eval_every_hours or 0.0
    for it in range(1, args.iters + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        tic = time.time()
        idx = torch.randint(
            0,
            len(train["states"]),
            (args.batch,),
            generator=torch.Generator().manual_seed(args.seed * 100003 + it),
        )
        if args.env == "dswm":
            r = rollout_chunked(env, idx, policy, gen, args.dswm_chunk, record=True)
        else:
            r = rollout(env, idx, policy, gen, record=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_roll = time.time() - tic
        stats = ppo_update(policy, opt, r["buf"], args)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - tic
        train_sec += dt
        steps += args.batch * C.HORIZON
        row = {
            "iter": it, "env_steps": steps, "train_sec": train_sec, "rollout_sec": t_roll,
            "steps_per_sec": args.batch * C.HORIZON / t_roll,
            "train_return": r["return"].mean().item(), "train_touch": r["touched"].float().mean().item(),
            **stats,
        }  # fmt: skip
        if "hit" in r:
            row["train_hit"] = r["hit"].float().mean().item()
        log.write(json.dumps(row) + "\n")
        log.flush()
        if it % 10 == 0:
            print(json.dumps(row), flush=True)
        over = args.gpu_hours is not None and train_sec >= args.gpu_hours * 3600
        on_clock = args.eval_every_hours is not None and train_sec >= next_eval_h * 3600
        if on_clock:
            while train_sec >= next_eval_h * 3600:
                next_eval_h += args.eval_every_hours
        if it % args.eval_every == 0 or it == args.iters or over or on_clock:
            last = do_eval(it)
        if over:
            break
    summary = {**info, "final": last, "train_sec": train_sec, "env_steps": steps,
               "gpu_hours": train_sec / 3600 if device.type == "cuda" else 0.0}  # fmt: skip
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
