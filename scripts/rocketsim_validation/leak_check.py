"""How often does the flat arena's missing back wall contaminate the ensemble?

The stub-mesh arena has analytic floor/ceiling/side-wall planes but no y walls
(those are meshes in the real soccar arena).  rlsynth reflects at |y| = 5120.
So any rollout whose RocketSim ball passes |y| > 5120 is comparing "flew out of
the world" against "bounced", which is an artefact of the configuration, not a
physics difference.  Count them.

Ported from the original validation code. Writes <out>/out_leak_check.json.
"""

import argparse
import random
from pathlib import Path

from common import init_flat_arena, write_json
from random_rollouts import SEED, STEPS, N, draw_initial_state


def run(out_dir: Path, n: int = N) -> dict:
    rs = init_flat_arena(out_dir)
    rng = random.Random(SEED)  # same seed and draw order as random_rollouts.py
    leaked = 0
    leak_by_1s = 0
    for _ in range(n):
        p0, v0 = draw_initial_state(rng)
        a = rs.Arena(rs.GameMode.SOCCAR)
        s = a.ball.get_state()
        s.pos, s.vel, s.ang_vel = rs.Vec(*p0), rs.Vec(*v0), rs.Vec(0, 0, 0)
        a.ball.set_state(s)
        out_at = None
        for i in range(STEPS):
            a.step(6)
            y = a.ball.get_state().pos.y
            if abs(y) > 5120 and out_at is None:
                out_at = i
        if out_at is not None:
            leaked += 1
            if out_at < 20:
                leak_by_1s += 1
        # NB the RNG draw order matches random_rollouts.py exactly: rlsynth's Ball
        # constructor takes an rng but never draws from it, and Ball.step never
        # draws either, so the only consumer in both scripts is the block above.
    out = {"n_rollouts": n, "left_y_5120": leaked, "left_y_5120_within_1s": leak_by_1s}
    print(f"rollouts whose RocketSim ball left |y| = 5120 at some point: {leaked}/{n}")
    print(f"  ... of which within the first 1 s: {leak_by_1s}/{n}")
    write_json(out_dir, "out_leak_check.json", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    run(ap.parse_args().out)
