"""Real ball flights replayed from their first frame in each engine: error against the recording.

Seeds are RoSc frames (one perspective per match, live play only). Two regimes:

  free     the ball stays clear for the whole horizon: no live car within 350 uu, z > 130,
           250 uu from the side and back walls and from the ceiling (world_profile.freeflight's
           window, plus the ceiling)
  bounce   no live car within 350 uu, inside |y| < 4500 and |x| + |y| < 7000 (the flat arena has
           no back walls or corners), and the recorded ball bounces off the floor or a side wall
           within 0.5 s; `bounce_wall` if a side-wall bounce happens before the last horizon the
           seed reaches, else `bounce_floor`

A seed is every 10th frame of such a window. Arms (all start from the recorded position, velocity
and spin):

  rlsynth_20hz      the engine's own `Ball.step` at its data tick, with the engine's constants
                    (`gravity`, `ball_drag`, `ball_restitution` of the ground-truth world)
  rlsynth_120hz     the same at RocketSim's tick
  rocketsim_120hz   RocketSim, flat arena, ball only
  no_drag_g660      the first engine: no drag, the coarse gravity -660 (profile
                    `gravity_uu_s2_coarse`), 20 Hz
  no_drag           no drag, the fitted gravity, 20 Hz
  const_velocity    scale reference

plus engine-vs-engine distances (`rlsynth_120hz~rocketsim_120hz`, `rlsynth_20hz~rocketsim_120hz`).
Errors are |p_arm(t0 + h) - p_real(t0 + h)| at h = 0.5, 1, 1.5, 2 s, reported over (i) the seeds
that survive each horizon and (ii) one fixed set, the seeds that survive 2 s. Medians carry 95%
match-bootstrap CIs.

The rlsynth arms import whatever `rlsynth` is on PYTHONPATH, so a v7 checkout measures v7.

    python replay_ball.py --out <dir> --tars '<train>/dataset_*.tar' --every 15
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import physics_table  # noqa: E402

H = (10, 20, 30, 40)
STRIDE = 10
ARMS = (
    "rlsynth_20hz",
    "rlsynth_120hz",
    "rocketsim_120hz",
    "no_drag_g660",
    "no_drag",
    "const_velocity",
)
REGIMES = ("free", "bounce_floor", "bounce_wall")
PAIRS = (("rlsynth_120hz", "rocketsim_120hz"), ("rlsynth_20hz", "rocketsim_120hz"))


def _v(d):
    return (d["x"], d["y"], d["z"])


def _masks(frames):
    b = np.array([_v(f["ball"]["location"]) for f in frames])
    vel = np.array([_v(f["ball"]["velocity"]) for f in frames])
    near = np.full(len(frames), np.inf)
    for i, f in enumerate(frames):
        for c in f["cars"]:
            if not c["is_demolished"]:
                near[i] = min(near[i], math.dist(_v(c["location"]), b[i]))
    far = near >= 350.0
    free = far & (b[:, 2] > 130) & (np.abs(b[:, 0]) < 4096 - 250) & (np.abs(b[:, 1]) < 5120 - 250)
    free &= b[:, 2] < 2044 - 250
    box = far & (np.abs(b[:, 1]) < 4500) & (np.abs(b[:, 0]) + np.abs(b[:, 1]) < 7000)
    floor = np.zeros(len(frames), bool)
    floor[1:] = (vel[:-1, 2] < 0) & (vel[1:, 2] > 0) & (b[1:, 2] < 200)
    wall = np.zeros(len(frames), bool)
    wall[1:] = (np.sign(vel[:-1, 0]) != np.sign(vel[1:, 0])) & (np.abs(b[1:, 0]) > 3600)
    return b, free, box, floor, wall


def _run_len(mask):
    """r[i] = number of consecutive True from i on."""
    r = np.zeros(len(mask) + 1, int)
    for i in range(len(mask) - 1, -1, -1):
        r[i] = r[i + 1] + 1 if mask[i] else 0
    return r[:-1]


def _engines():
    from rlsynth.sim.world import Ball, ball_drag, ball_restitution, gravity
    from rlsynth.world_profile import variants

    prof = variants.load("ground_truth").profile
    return (
        Ball,
        gravity(prof),
        ball_restitution(prof),
        ball_drag(prof),
        prof.const("gravity_uu_s2_coarse"),
    )


def _rlsynth(Ball, f0, n, dt, sub, g, rest, drag):
    b = Ball(random.Random(0))
    b.loc, b.vel = list(_v(f0["location"])), list(_v(f0["velocity"]))
    b.ang = list(_v(f0.get("angular_velocity") or {"x": 0, "y": 0, "z": 0}))
    out = []
    for _ in range(n):
        for _ in range(sub):
            b.step(dt, g, rest, drag)
        out.append(tuple(b.loc))
    return out


def _rocketsim(rs, arena, f0, n):
    s = arena.ball.get_state()
    s.pos, s.vel = rs.Vec(*_v(f0["location"])), rs.Vec(*_v(f0["velocity"]))
    s.ang_vel = rs.Vec(*_v(f0.get("angular_velocity") or {"x": 0, "y": 0, "z": 0}))
    arena.ball.set_state(s)
    out = []
    for _ in range(n):
        arena.step(6)
        p = arena.ball.get_state().pos
        out.append((p.x, p.y, p.z))
    return out


def _shard(args):
    tar, every = args
    Ball, g, rest, drag, g_coarse = _engines()
    rs = physics_table.rocketsim_module()
    arena = rs.Arena(rs.GameMode.SOCCAR)
    res = []
    for m, frames, _ in physics_table.iter_rosc(tar, every):
        err = {r: collections.defaultdict(list) for r in REGIMES}
        for seg in physics_table.split_live(frames):
            seg = [f for f in seg]
            b, free, box, floor, wall = _masks(seg)
            bounce = floor | wall
            # score changes / teleports end a window too
            cont = np.ones(len(seg), bool)
            for i in range(1, len(seg)):
                g0, g1 = seg[i - 1]["game"], seg[i]["game"]
                same = (g0["score_blue"], g0["score_orange"]) == (
                    g1["score_blue"],
                    g1["score_orange"],
                )
                cont[i] = same and math.dist(b[i], b[i - 1]) < 2 * 0.05 * 6000 + 5
            for regime, mask in (("free", free & cont), ("bounce", box & cont)):
                run = _run_len(mask)
                bc, wc = np.cumsum(bounce), np.cumsum(wall)
                for i in range(0, len(seg), STRIDE):
                    if run[i] < H[0] + 1:
                        continue
                    n = min(run[i] - 1, H[-1])
                    if regime == "bounce":
                        if bc[i + H[0]] - bc[i] == 0:
                            continue  # first bounce after 0.5 s or never: not a bounce window
                        regime_i = "bounce_wall" if wc[i + n] - wc[i] else "bounce_floor"
                    else:
                        regime_i = regime
                    f0 = seg[i]["ball"]
                    tr = {
                        "rlsynth_20hz": _rlsynth(Ball, f0, n, 0.05, 1, g, rest, drag),
                        "rlsynth_120hz": _rlsynth(Ball, f0, n, 1 / 120, 6, g, rest, drag),
                        "rocketsim_120hz": _rocketsim(rs, arena, f0, n),
                        "no_drag_g660": _rlsynth(Ball, f0, n, 0.05, 1, g_coarse, rest, 0.0),
                        "no_drag": _rlsynth(Ball, f0, n, 0.05, 1, g, rest, 0.0),
                    }
                    p0, v0 = np.array(_v(f0["location"])), np.array(_v(f0["velocity"]))
                    tr["const_velocity"] = [tuple(p0 + v0 * 0.05 * (k + 1)) for k in range(n)]
                    fixed = n >= H[-1]
                    for h in H:
                        if h > n:
                            break
                        real = b[i + h]
                        for arm in ARMS:
                            e = math.dist(tr[arm][h - 1], real)
                            err[regime_i][(arm, h, "surv")].append(e)
                            if fixed:
                                err[regime_i][(arm, h, "fixed")].append(e)
                        for a1, a2 in PAIRS:
                            e = math.dist(tr[a1][h - 1], tr[a2][h - 1])
                            err[regime_i][(f"{a1}~{a2}", h, "surv")].append(e)
                            if fixed:
                                err[regime_i][(f"{a1}~{a2}", h, "fixed")].append(e)
        res.append((m, {r: dict(v) for r, v in err.items()}))
    return res


def summarize(per_match, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(per_match)
    draws = [rng.multinomial(n, np.full(n, 1 / n)).astype(float) for _ in range(B)]
    out = {}
    for regime in REGIMES:
        keys = sorted({k for _, e in per_match for k in e[regime]}, key=str)
        for arm, h, pop in keys:
            pooled = physics_table.Pooled(
                [np.asarray(e[regime].get((arm, h, pop), []), float) for _, e in per_match]
            )
            w1 = np.ones(n)
            bs = [pooled.quantile(w, 0.5) for w in draws]
            out[f"{regime}/{pop}/{arm}/{h * 0.05:g}s"] = {
                "median": pooled.quantile(w1, 0.5),
                "ci95": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                "p90": pooled.quantile(w1, 0.9),
                "mean": pooled.mean(w1),
                "n_seeds": int(pooled.n(w1)),
                "n_matches": int(sum(1 for _, e in per_match if e[regime].get((arm, h, pop)))),
            }
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tars", nargs="+", required=True)
    ap.add_argument("--every", type=int, default=15)
    ap.add_argument("--procs", type=int, default=min(28, os.cpu_count() or 1))
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()
    run(a.out, a.tars, a.every, a.procs, a.bootstrap)


def run(out, tar_globs, every, procs, B=1000):
    tars = sorted(t for x in tar_globs for t in glob.glob(x))
    with ProcessPoolExecutor(procs) as ex:
        per_match = [r for rr in ex.map(_shard, [(t, every) for t in tars]) for r in rr]
    res = {"n_matches": len(per_match), "every": every, "tars": len(tars)}
    res.update(summarize(per_match, B))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ball_replay.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if isinstance(v, dict) and "/fixed/" in k:
            print(
                f"{k:58s} med {v['median']:8.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]  p90 {v['p90']:8.2f}  n={v['n_seeds']}"
            )


if __name__ == "__main__":
    main()
