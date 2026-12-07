"""Separate 'different constants' from 'different tick rate'.

rlsynth integrates the ball with semi-implicit Euler at 20 Hz; RocketSim at
120 Hz.  Re-running rlsynth's own ball integrator at 120 Hz (sampled back to
20 Hz) isolates how much of the free-flight divergence is the integrator and how
much is the fitted gravity/drag constants.  Also re-runs rlsynth at 20 Hz with
RocketSim's exact constants, which isolates the constants alone.

Ported from the original validation code. Reads the RocketSim "lob" trajectory from
<out>/out_rocketsim.json, writes <out>/out_rate_control.json.
"""

import argparse
import json
import math
import random
from pathlib import Path

from common import rlsynth_profile, write_json

from rlsynth.sim.world import Ball

CASE = ((0.0, 0.0, 300.0), (600.0, 300.0, 1400.0))  # "lob": no contact for ~4 s
G_RS, DRAG_RS, REST_RS = -650.0, -0.03, 0.6


def _run(rng, dt, sub, g, drag, rest, n=120):
    b = Ball(rng)
    b.loc, b.vel = list(CASE[0]), list(CASE[1])
    rows = []
    for _ in range(n):
        for _ in range(sub):
            b.step(dt, g, rest, drag)
        rows.append(list(b.loc))
    return rows


def run(out_dir: Path) -> dict:
    P = rlsynth_profile()
    G_RL, DRAG_RL, REST_RL = P.const("gravity_uu_s2"), P.const("ball_drag_per_s"), 0.575
    rng = random.Random(0)
    rs_rows = [
        r["p"]
        for r in json.loads((Path(out_dir) / "out_rocketsim.json").read_text())["ballistic"]["lob"][
            "rows"
        ]
    ]
    variants = {
        "rlsynth as-shipped (20 Hz, fitted consts)": _run(rng, 0.05, 1, G_RL, DRAG_RL, REST_RL),
        "rlsynth at 120 Hz, fitted consts": _run(rng, 1 / 120, 6, G_RL, DRAG_RL, REST_RL),
        "rlsynth at 20 Hz, RocketSim consts": _run(rng, 0.05, 1, G_RS, DRAG_RS, REST_RS),
        "rlsynth at 120 Hz, RocketSim consts": _run(rng, 1 / 120, 6, G_RS, DRAG_RS, REST_RS),
    }
    print(f"{'variant':<44}{'|dp| @1s':>10}{'@2s':>10}{'@4s':>10}")
    out = {}
    for name, rows in variants.items():
        d = [math.dist(a, b) for a, b in zip(rs_rows, rows)]
        print(f"{name:<44}{d[19]:>10.2f}{d[39]:>10.2f}{d[79]:>10.2f}")
        out[name] = {"dp_1s": d[19], "dp_2s": d[39], "dp_4s": d[79]}
    write_json(out_dir, "out_rate_control.json", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    run(ap.parse_args().out)
