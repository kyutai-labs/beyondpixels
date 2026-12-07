"""Score policies in the real engine (real_env.py) on the held-out starts: per-start outcomes
(success, return, death, damage dealt, frags, nav target picked up, the reset check) and a summary,
written next to each policy (<policy>.real.json) or to --out for the baselines.

The sampling seed of start i is EVAL_SEED + i, the same for every policy (the imagined scores in
train.py use one fixed generator instead; both are fixed per start set).

    run_engine.sh scripts/vizdoom_rl/eval_real.py --task nav --policies a.pt b.pt ... --procs 200
    run_engine.sh scripts/vizdoom_rl/eval_real.py --task nav --policies random scripted keys --out-dir <d>
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time

import common as C
import real_env as R
import torch

EVAL_SEED = 12345


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--task", choices=C.HORIZON, required=True)
    ap.add_argument(
        "--policies", nargs="+", required=True, help="paths/globs, or random|scripted|keys"
    )
    ap.add_argument("--starts", default=None)
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--out-dir", default=None, help="for random|scripted|keys")
    ap.add_argument("--skip-done", action="store_true")
    a = ap.parse_args()
    st = torch.load(a.starts or C.ROOT / f"starts/{a.task}_test.pt", weights_only=False)
    n = min(a.n, len(st["key"]))
    specs = []
    for p in a.policies:
        specs += sorted(glob.glob(p)) if p not in ("random", "scripted", "keys") else [p]
    pool = R.RealPool(st, a.task, a.procs)
    for spec in specs:
        if spec in ("random", "scripted", "keys"):
            out = os.path.join(a.out_dir, f"{a.task}_{spec}.real.json")
        else:
            out = spec[: -len(".pt")] + ".real.json"
        if a.skip_done and os.path.exists(out):
            continue
        tic = time.time()
        res = pool.run([(i, spec, EVAL_SEED + i, False) for i in range(n)], chunksize=4)
        summ = R.summarize(res)
        summ["eval_sec"] = time.time() - tic
        per = {
            k: [r[k] for r in res]
            for k in (
                "success",
                "ret",
                "died",
                "reached",
                "damage",
                "frags",
                "picked",
                "reset_err",
                "steps",
            )
        }
        json.dump({"policy": spec, "task": a.task, "summary": summ, "per_start": per,
                   "actions": [r["actions"] for r in res]}, open(out, "w"))  # fmt: skip
        print(json.dumps({"policy": spec, **summ}), flush=True)
    pool.close()


if __name__ == "__main__":
    main()
