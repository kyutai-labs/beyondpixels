"""Two follow-ups needed to compare fairly against the 20 fps corpus.

(a) Jump v_z as the corpus would see it.  The corpus reports the first frame on
    which the car is airborne, i.e. up to 50 ms after the jump began, and Rocket
    League applies a sustained force while the button is held.  So sample
    RocketSim the same way instead of at 120 Hz.

(b) Turn rate WITH handbrake.  The corpus's yaw-rate percentiles are taken over
    all grounded non-dodging frames, which includes powerslide turns; the main
    probe held steer only.  Without this the corpus numbers are not comparable
    to either engine's steer-only figure.

Ported from the original validation code. Writes <out>/out_followup.json.
"""

import argparse
import math
from pathlib import Path

from common import init_flat_arena, write_json

TICK = 1 / 120


def run(out_dir: Path) -> dict:
    rs = init_flat_arena(out_dir)
    C = rs.RLConst

    def car(a, speed=0.0):
        c = a.add_car(rs.Team.BLUE)
        s = c.get_state()
        s.pos = rs.Vec(0, 0, C.CAR_SPAWN_REST_Z)
        s.rot_mat = rs.Angle(0, 0, 0).as_rot_mat()
        s.vel = rs.Vec(speed, 0, 0)
        s.boost = 100.0
        c.set_state(s)
        return c

    out = {"jump": {}, "turn": {}}
    print("(a) jump v_z, sampled as the 20 fps corpus would")
    for hold in (True, False):
        a = rs.Arena(rs.GameMode.SOCCAR)
        c = car(a)
        a.step(6)
        first_air_vz, t_air = None, None
        for i in range(1, 30):
            c.set_controls(rs.CarControls(jump=hold or i == 1))
            a.step(1)
            st = c.get_state()
            if not st.is_on_ground and first_air_vz is None:
                first_air_vz = st.vel.z
                t_air = i * TICK
            # what a 20 fps sampler sees: the state 50 ms after the jump input
            if i == 6:
                vz_20fps = c.get_state().vel.z
        print(
            f"   hold={hold!s:<5} first airborne tick: v_z={first_air_vz:7.1f} at "
            f"t={t_air * 1000:.0f} ms   |  v_z at t=50 ms (one 20 fps frame): {vz_20fps:7.1f}"
        )
        out["jump"][f"hold={hold}"] = {
            "first_airborne_vz": first_air_vz,
            "first_airborne_t_s": t_air,
            "vz_at_50ms": vz_20fps,
        }

    print()
    print("(b) turn rate and radius, steer only vs steer+handbrake")
    print(f"{'speed':>7}{'steer deg/s':>13}{'steer R':>10}{'+hb deg/s':>12}{'+hb R':>9}")
    for v in (200, 400, 600, 800, 1000, 1400, 1800, 2300):
        row = [v]
        for hb in (False, True):
            a = rs.Arena(rs.GameMode.SOCCAR)
            c = car(a, speed=v)
            c.set_controls(rs.CarControls(throttle=1.0, steer=1.0, handbrake=hb))
            a.step(24)  # handbrake_val ramps in, so allow longer to settle
            s0 = c.get_state()
            y0 = math.atan2(s0.rot_mat.forward.y, s0.rot_mat.forward.x)
            a.step(12)
            s1 = c.get_state()
            y1 = math.atan2(s1.rot_mat.forward.y, s1.rot_mat.forward.x)
            d = (y1 - y0 + math.pi) % (2 * math.pi) - math.pi
            rate = abs(d) / (12 * TICK)
            vv = math.hypot(s1.vel.x, s1.vel.y)
            row += [math.degrees(rate), vv / rate if rate > 1e-6 else float("nan")]
        print(f"{row[0]:>7}{row[1]:>13.1f}{row[2]:>10.0f}{row[3]:>12.1f}{row[4]:>9.0f}")
        out["turn"][str(v)] = {
            "steer_deg_s": row[1],
            "steer_radius_uu": row[2],
            "handbrake_deg_s": row[3],
            "handbrake_radius_uu": row[4],
        }
    write_json(out_dir, "out_followup.json", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    run(ap.parse_args().out)
