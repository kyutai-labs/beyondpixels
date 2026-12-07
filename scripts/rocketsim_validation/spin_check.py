"""Does RocketSim's floor-bounce tangential loss depend on incoming spin?

The main probe launched a non-spinning ball, which is the maximally-slipping
case and therefore the maximally-frictional one.  A ball already spinning at the
rolling-without-slipping rate (omega = v_t / r about the horizontal axis
perpendicular to travel) should lose much less.  rlsynth's flat 0.98 coefficient
is spin-independent, so the honest comparison needs both ends of this range.

Ported from the original validation code. Writes <out>/out_spin_check.json.
"""

import argparse
import math
from pathlib import Path

from common import init_flat_arena, write_json

VT, VZ = 800.0, -1000.0


def run(out_dir: Path) -> dict:
    rs = init_flat_arena(out_dir)
    R = rs.RLConst.BALL_COLLISION_RADIUS_SOCCAR
    out = {}
    print(f"{'spin (frac of rolling)':>24}{'omega_y':>10}{'v_t out/in':>12}{'v_z out/in':>12}")
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25):
        a = rs.Arena(rs.GameMode.SOCCAR)
        s = a.ball.get_state()
        s.pos = rs.Vec(0, 0, 400)
        s.vel = rs.Vec(VT, 0, VZ)
        # Travelling +x with contact point at the bottom: no-slip requires
        # v + omega x (0,0,-R) = 0, i.e. omega_y = +v_x / R.  (Getting this sign
        # backwards applies backspin and reads as *more* friction, not less.)
        s.ang_vel = rs.Vec(0, frac * VT / R, 0)
        a.ball.set_state(s)
        pvt, pvz = VT, VZ
        for _ in range(400):
            a.step(1)
            st = a.ball.get_state()
            if st.vel.z > 0 and pvz < 0:
                vt_ratio = math.hypot(st.vel.x, st.vel.y) / pvt
                vz_ratio = -st.vel.z / pvz
                print(f"{frac:>24.2f}{frac * VT / R:>10.2f}{vt_ratio:>12.3f}{vz_ratio:>12.3f}")
                out[str(frac)] = {
                    "omega_y": frac * VT / R,
                    "vt_ratio": vt_ratio,
                    "vz_ratio": vz_ratio,
                }
                break
            pvt, pvz = math.hypot(st.vel.x, st.vel.y), st.vel.z
    write_json(out_dir, "out_spin_check.json", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    run(ap.parse_args().out)
