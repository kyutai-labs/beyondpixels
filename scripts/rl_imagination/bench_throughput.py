"""Imagined env steps per second of each ladder model as a function of batch size: the steady-state
step of wm_env.WorldModelEnv (CUDA-graphed sampler) plus the policy's forward, as in training,
from real test contexts. Training ran at batch 1024, where the small models are launch-bound; this
prices what they reach when the batch is grown to fill the GPU.

    python scripts/rl_imagination/bench_throughput.py --out <ROOT>/throughput.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import common as C
import torch
from train import Env, Policy, policy_obs, sample

WIDTHS = (256, 384, 512, 704, 1024, 1472, 2048, 2304)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batches", default="1024,4096,16384")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import fig3_transition_ladder

    from physical_world_model.model import PhysicalWorldModel

    device = torch.device("cuda")
    test = torch.load(C.ROOT / "starts_test.pt")
    policy = Policy().to(device)
    gen = torch.Generator(device=device).manual_seed(0)
    out = {}
    for w in WIDTHS:
        wm = PhysicalWorldModel.load_from_checkpoint(
            fig3_transition_ladder.checkpoint(w), device=device
        ).eval()
        params = sum(p.numel() for p in wm.parameters())
        for b in [int(x) for x in args.batches.split(",")]:
            idx = torch.arange(b) % len(test["states"])
            try:
                env = Env("wm", test, b, device, wm=wm)
                env.env.compile_mode = "reduce-overhead"
                with torch.no_grad():
                    s = env.reset(idx)
                    for t in range(3):  # capture
                        s = env.step(sample(policy.pi(policy_obs(s, env.ego, t)), gen))
                    torch.cuda.synchronize()
                    tic = time.time()
                    for t in range(args.steps):
                        s = env.step(sample(policy.pi(policy_obs(s, env.ego, 3 + t % 20)), gen))
                    torch.cuda.synchronize()
                sps = b * args.steps / (time.time() - tic)
                out[f"w{w}/{b}"] = {"params": params, "batch": b, "steps_per_sec": sps,
                                    "peak_gb": torch.cuda.max_memory_allocated() / 2**30}  # fmt: skip
            except torch.OutOfMemoryError:
                out[f"w{w}/{b}"] = {"params": params, "batch": b, "oom": True}
            print(w, b, out[f"w{w}/{b}"], flush=True)
            del env
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        del wm
        torch._dynamo.reset()
        torch.cuda.empty_cache()
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
