"""Time to generate one 300 s RoLeSynth match on one core, per game profile and tick rate.

Each match is timed in two parts: `simulate` (rlsynth.sim.run.generate_run, which also runs the
generator's own frame validation) and `write` (the `game_<seed>.jsonl` and per-slot action
files that generate_many writes, to a scratch dir that is then deleted). The process is pinned to
one core; the CPU model, the core and the machine's load average are recorded with the timings.

Uses whatever `rlsynth` is on PYTHONPATH, so a v7 checkout benches v7.

    python bench_generation.py --out <dir> [--profiles all_normal zoo2_lobby] [--seeds 10]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import tempfile
import time
from pathlib import Path

# (name, fps, sim_fps): the data's native tick, and the 120 Hz tick F.2 records at 20 and 60 fps
RATES = (("20fps", None, None), ("sim120_rec20", 20.0, 120.0), ("sim120_rec60", 60.0, 120.0))


def cpu_model():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def bench(profile, rate, seed, scratch):
    from rlsynth.sim.run import generate_run, write_actions, write_jsonl
    from rlsynth.world_profile import variants

    _, fps, sim_fps = rate
    world = variants.load("ground_truth")
    t0 = time.perf_counter()
    meta, frames, actions = generate_run(
        world, profile, duration_s=300.0, seed=seed, fps=fps, sim_fps=sim_fps
    )
    t1 = time.perf_counter()
    d = tempfile.mkdtemp(dir=scratch)
    write_jsonl(frames, os.path.join(d, "game.jsonl"), meta=meta)
    write_actions(actions, lambda slot: os.path.join(d, f"game.s{slot}.actions.jsonl"))
    t2 = time.perf_counter()
    shutil.rmtree(d)
    return {"simulate_s": t1 - t0, "write_s": t2 - t1, "frames": len(frames)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--profiles", nargs="+", default=["all_normal", "zoo2_lobby", "zoo2_bedlam"])
    ap.add_argument("--seeds", type=int, default=10, help="per cell at 20 fps; half at 120 Hz")
    ap.add_argument("--core", type=int, default=None, help="default: the first allowed core")
    ap.add_argument("--tag", default=platform.node())
    a = ap.parse_args()
    core = a.core if a.core is not None else min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    a.out.mkdir(parents=True, exist_ok=True)
    scratch = tempfile.mkdtemp(dir=a.out)
    res = {
        "host": a.tag,
        "cpu_model": cpu_model(),
        "core": core,
        "n_cpus_visible": os.cpu_count(),
        "loadavg_start": os.getloadavg(),
        "cells": {},
    }
    bench("all_normal", RATES[0], 1, scratch)  # warm-up: imports, profile and game-book loading
    for profile in a.profiles:
        for rate in RATES:
            n = a.seeds if rate[1] is None else max(2, a.seeds // 2)
            runs = [bench(profile, rate, 700001 + s, scratch) for s in range(n)]
            sim = [r["simulate_s"] for r in runs]
            tot = [r["simulate_s"] + r["write_s"] for r in runs]
            q = statistics.quantiles(tot, n=4) if len(tot) > 1 else [tot[0]] * 3
            cell = {
                "n": n,
                "simulate_median_s": statistics.median(sim),
                "write_median_s": statistics.median(r["write_s"] for r in runs),
                "total_median_s": statistics.median(tot),
                "total_iqr_s": [q[0], q[2]],
                "realtime_factor": 300.0 / statistics.median(tot),
                "frames": runs[0]["frames"],
            }
            res["cells"][f"{profile}/{rate[0]}"] = cell
            print(
                f"{profile:12s} {rate[0]:13s} sim {cell['simulate_median_s']:6.2f} s  "
                f"write {cell['write_median_s']:5.2f} s  total {cell['total_median_s']:6.2f} s "
                f"({cell['realtime_factor']:.0f}x)",
                flush=True,
            )
    res["loadavg_end"] = os.getloadavg()
    shutil.rmtree(scratch)
    (a.out / f"bench_generation_{a.tag}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
