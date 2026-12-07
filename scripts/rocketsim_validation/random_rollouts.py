"""Distributional divergence over many random ball-only rollouts.

Same initial state into both engines, 5 s, no inputs.  Reports the distribution
of position divergence at fixed horizons, split by whether the rollout made
contact with a surface -- because the free-flight and post-contact regimes are
qualitatively different and averaging them together hides that.

Both engines are sampled at 20 Hz.  RocketSim runs natively at 120 Hz.  A third
arm steps rlsynth's own integrator at 120 Hz, which separates "different
constants and contact model" from "different tick rate".

Initial ball positions are drawn from |x| < 3000, |y| < 4000, 120 < z < 1800, but
a rollout can still carry the ball outward, so rollouts are *censored* at the
first sample where either ball passes |y| = 5000: the flat arena has no back
walls, so beyond that RocketSim's ball leaves the world while rlsynth's
reflects, and comparing the two would measure the stub configuration rather
than the physics.

Ported from the original validation code. (same seed, same draw order, same 300
rollouts). Writes <out>/out_random_rollouts.json. The paper's headline cells are
`free_t1s` (12.88 uu median at 20 Hz) and `free@120_t1s` (0.43 uu).
"""

import argparse
import json
import math
import random
import statistics
from pathlib import Path

from common import init_flat_arena, rlsynth_profile, write_json

from rlsynth.sim.world import Ball

N, STEPS = 300, 100  # 300 rollouts, 5 s at 20 Hz
SEED = 12345


def draw_initial_state(rng):
    p0 = (rng.uniform(-3000, 3000), rng.uniform(-4000, 4000), rng.uniform(120, 1800))
    sp = rng.uniform(0, 3000)
    th = rng.uniform(0, 2 * math.pi)
    el = rng.uniform(-0.6, 1.2)
    v0 = (sp * math.cos(el) * math.cos(th), sp * math.cos(el) * math.sin(th), sp * math.sin(el))
    return p0, v0


def q(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def run(out_dir: Path, n: int = N) -> dict:
    rs = init_flat_arena(out_dir)
    P = rlsynth_profile()
    G, DRAG = P.const("gravity_uu_s2"), P.const("ball_drag_per_s")
    REST = P.const("bounce_restitution_median")
    RNG = random.Random(SEED)

    def _b():
        return {20: [], 60: [], 100: []}

    free, contact, all_d = _b(), _b(), _b()
    free120, contact120, all120 = _b(), _b(), _b()
    bounce_counts = []
    n_leaked = 0

    for _trial in range(n):
        p0, v0 = draw_initial_state(RNG)

        a = rs.Arena(rs.GameMode.SOCCAR)
        st = a.ball.get_state()
        st.pos, st.vel, st.ang_vel = rs.Vec(*p0), rs.Vec(*v0), rs.Vec(0, 0, 0)
        a.ball.set_state(st)
        rrows = []
        for _ in range(STEPS):
            a.step(6)
            s = a.ball.get_state()
            rrows.append((s.pos.x, s.pos.y, s.pos.z))

        b = Ball(RNG)
        b.loc, b.vel, b.ang = list(p0), list(v0), [0.0, 0.0, 0.0]
        srows, nb, prev_vz = [], 0, v0[2]
        for _ in range(STEPS):
            b.step(0.05, G, REST, DRAG)
            srows.append(list(b.loc))
            if b.vel[2] > 0 and prev_vz < 0 and b.loc[2] < 200:
                nb += 1
            prev_vz = b.vel[2]
        bounce_counts.append(nb)

        # control arm: rlsynth's own integrator at RocketSim's tick rate, sampled
        # back to 20 Hz.  Isolates 'different constants and contact model' from
        # 'different tick rate'.
        b2 = Ball(RNG)
        b2.loc, b2.vel, b2.ang = list(p0), list(v0), [0.0, 0.0, 0.0]
        hrows = []
        for _ in range(STEPS):
            for _ in range(6):
                b2.step(1 / 120, G, REST, DRAG)
            hrows.append(list(b2.loc))

        # First tick at which EITHER engine's ball comes near any surface, with a
        # ball-radius margin.  Classifying on RocketSim alone leaves a tail of
        # rollouts where only the rlsynth ball touched, which then reads as huge
        # "free-flight" divergence when it is really a contact difference.
        def touching(r):
            return r[2] < 250 or r[2] > 1850 or abs(r[0]) > 3900 or abs(r[1]) > 4950

        first_contact = next(
            (i for i, (ra, sa) in enumerate(zip(rrows, srows)) if touching(ra) or touching(sa)),
            10**9,
        )

        # Censoring: the flat arena has no BACK walls (those are meshes in the real
        # soccar arena), so a RocketSim ball that passes |y| = 5120 flies off into
        # the void while the rlsynth ball reflects.  That is an artefact of the
        # configuration, not a physics difference, so drop any rollout from horizon
        # k onwards once either ball has gone past |y| = 5000.
        leak = next(
            (
                i
                for i, (ra, sa) in enumerate(zip(rrows, srows))
                if abs(ra[1]) > 5000 or abs(sa[1]) > 5000
            ),
            10**9,
        )
        n_leaked += leak < STEPS

        for k in (20, 60, 100):
            if leak < k:
                continue
            d = math.dist(rrows[k - 1], srows[k - 1])
            dh = math.dist(rrows[k - 1], hrows[k - 1])
            all_d[k].append(d)
            # "free" == this rollout had not yet touched anything by this horizon
            (free if first_contact >= k else contact)[k].append(d)
            (free120 if first_contact >= k else contact120)[k].append(dh)
            all120[k].append(dh)

    out = {
        "n_rollouts": n,
        "n_censored_back_wall_leak": n_leaked,
        "n_free": len(free[20]),
        "n_contact": len(contact[20]),
        "mean_bounces_5s": statistics.mean(bounce_counts),
    }
    print(f"{'set':<12}{'t':>5}{'n':>6}{'median':>10}{'p90':>10}{'max':>11}")
    for name, d in (
        ("free", free),
        ("contact", contact),
        ("all", all_d),
        ("free@120", free120),
        ("contact@120", contact120),
        ("all@120", all120),
    ):
        for k in (20, 60, 100):
            xs = d[k]
            if not xs:
                continue
            print(
                f"{name:<12}{k * 0.05:>5.0f}{len(xs):>6}{statistics.median(xs):>10.1f}"
                f"{q(xs, 0.9):>10.1f}{max(xs):>11.1f}"
            )
            out[f"{name}_t{int(k * 0.05)}s"] = {
                "n": len(xs),
                "median_uu": statistics.median(xs),
                "p90_uu": q(xs, 0.9),
                "max_uu": max(xs),
            }
    write_json(out_dir, "out_random_rollouts.json", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=N)
    a = ap.parse_args()
    out = run(a.out, a.n)
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}, indent=1))
