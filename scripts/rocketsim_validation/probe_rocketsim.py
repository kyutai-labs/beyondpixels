"""Physics probes against RocketSim (flat-arena configuration).

Conventions assumed and asserted here:
  * units are Rocket League "uu" and uu/s, identical to the corpus and to rlsynth;
  * +x is the side-wall axis (|x| <= 4096), +y the goal axis (|y| <= 5120), +z up;
  * the car's local forward is +x when its rotation matrix is identity;
  * RocketSim ticks at 120 Hz; rlsynth and the corpus at 20 Hz.  Probes that are
    rate-sensitive are reported at both rates.
  * RocketSim stores boost in [0, 100]; rlsynth and the corpus in [0, 1].  Every
    boost number emitted here is divided by 100 so it is in tank-fractions.

The arena is the stub-mesh "flat arena": analytic floor / ceiling / side-wall
planes, no corner ramps, no back walls, no goals.  All probes stay in the flat
interior.  See common.py.

Ported from the original validation code. (scripts/rocketsim_validation/); the probes are
unchanged, the paths are parameters. Writes <out>/out_rocketsim.json.
"""

import argparse
import json
import math
from pathlib import Path

from common import init_flat_arena, write_json

rs = None  # RocketSim, bound by run()
C = None
TICK = 1.0 / 120.0
OUT = {}


def arena():
    return rs.Arena(rs.GameMode.SOCCAR)


def bs(a, pos, vel=(0, 0, 0), ang=(0, 0, 0)):
    s = a.ball.get_state()
    s.pos = rs.Vec(*pos)
    s.vel = rs.Vec(*vel)
    s.ang_vel = rs.Vec(*ang)
    a.ball.set_state(s)


def bget(a):
    s = a.ball.get_state()
    return (
        (s.pos.x, s.pos.y, s.pos.z),
        (s.vel.x, s.vel.y, s.vel.z),
        (s.ang_vel.x, s.ang_vel.y, s.ang_vel.z),
    )


def norm(v):
    return math.sqrt(sum(c * c for c in v))


# --------------------------------------------------------------- ball probes
def probe_gravity():
    """Free fall, far from every surface.  a_z from a least-squares fit on v_z."""
    a = arena()
    bs(a, (0, 0, 1500), (0, 0, 300))
    ts, vzs = [], []
    for i in range(1, 61):  # 0.5 s
        a.step(1)
        _, v, _ = bget(a)
        ts.append(i * TICK)
        vzs.append(v[2])
    n = len(ts)
    mt, mv = sum(ts) / n, sum(vzs) / n
    slope = sum((t - mt) * (v - mv) for t, v in zip(ts, vzs)) / sum((t - mt) ** 2 for t in ts)
    OUT["gravity_uu_s2"] = slope
    OUT["gravity_const_uu_s2"] = C.GRAVITY_Z


def probe_ball_drag():
    """Horizontal speed decay in free flight.  RocketSim applies BALL_DRAG as a
    fractional per-second loss, so fit k in d|v|/dt = -k|v| on the horizontal
    component (which gravity does not touch)."""
    a = arena()
    bs(a, (0, 0, 1500), (2000, 0, 0))
    ts, ls = [], []
    for i in range(1, 61):
        a.step(1)
        _, v, _ = bget(a)
        ts.append(i * TICK)
        ls.append(math.log(math.hypot(v[0], v[1])))
    n = len(ts)
    mt, mv = sum(ts) / n, sum(ls) / n
    slope = sum((t - mt) * (v - mv) for t, v in zip(ts, ls)) / sum((t - mt) ** 2 for t in ts)
    OUT["ball_drag_per_s"] = slope
    OUT["ball_drag_const"] = C.BALL_DRAG


def probe_floor_restitution():
    """Drop the ball at a range of impact speeds; measure -vz_out / vz_in across
    the contact, and the tangential (horizontal) retention at the same contact.
    At 120 Hz the sub-tick gravity error is <= 5.4 uu/s, so no parabola
    correction is needed; the values are reported per impact speed because
    Rocket League's bounce need not be a constant-restitution model."""
    res, tang = {}, {}
    for vz_in in (-300, -600, -1000, -1500, -2000, -3000):
        a = arena()
        bs(a, (0, 0, 400), (800, 0, vz_in))
        prev_vz, prev_vxy = vz_in, 800.0
        for _ in range(600):
            a.step(1)
            _, v, _ = bget(a)
            if v[2] > 0 and prev_vz < 0:
                res[abs(vz_in)] = -v[2] / prev_vz
                tang[abs(vz_in)] = math.hypot(v[0], v[1]) / prev_vxy
                break
            prev_vz, prev_vxy = v[2], math.hypot(v[0], v[1])
    OUT["floor_restitution_by_impact_speed"] = res
    OUT["floor_tangential_retention_by_impact_speed"] = tang
    OUT["ball_restitution_const"] = C.BALL_RESTITUTION


def probe_wall_restitution():
    """Side wall (x = +/- 4096) only: the flat arena has no back walls, and the
    real arena's y extremes are goals and curved corners anyway.  Started close
    to the wall and high up so the ball reaches it before gravity intervenes."""
    res = {}
    for vx_in in (300, 600, 1000, 1500, 2000, 3000):
        a = arena()
        bs(a, (4096 - 92 - 0.2 * vx_in, 0, 1500), (vx_in, 0, 0))
        prev = vx_in
        for _ in range(900):
            a.step(1)
            p, v, _ = bget(a)
            if p[2] < 300:
                break  # fell to the floor first, discard
            if v[0] < 0 and prev > 0:
                res[vx_in] = -v[0] / prev
                break
            prev = v[0]
    OUT["side_wall_restitution_by_impact_speed"] = res


def probe_ball_caps():
    a = arena()
    bs(a, (0, 0, 1000), (9000, 0, 0), (20, 0, 0))
    a.step(2)
    _, v, w = bget(a)
    OUT["ball_max_speed_uu_s"] = norm(v)
    OUT["ball_max_ang_speed_rad_s"] = norm(w)
    a2 = arena()
    # a nudge, otherwise Bullet deactivates a perfectly-still body and it never falls
    bs(a2, (0, 0, 200), (0, 0, -1.0))
    a2.step(1200)
    p, _, _ = bget(a2)
    OUT["ball_rest_z_uu"] = p[2]
    OUT["ball_collision_radius_uu"] = C.BALL_COLLISION_RADIUS_SOCCAR


def probe_ball_roll_decay():
    """Ball rolling on the floor: horizontal speed decay per second."""
    a = arena()
    bs(a, (0, 0, C.BALL_REST_Z), (1500, 0, 0), (0, 1500 / 91.25, 0))
    a.step(60)
    _, v0, _ = bget(a)
    a.step(120)
    _, v1, _ = bget(a)
    s0, s1 = math.hypot(*v0[:2]), math.hypot(*v1[:2])
    OUT["ball_roll_decay_per_s"] = (s1 - s0) / 1.0 / max(s0, 1e-6)


# ---------------------------------------------------------------- car probes
def make_car(a, speed=0.0, z=None, yaw=0.0):
    c = a.add_car(rs.Team.BLUE)
    s = c.get_state()
    s.pos = rs.Vec(0, 0, z if z is not None else C.CAR_SPAWN_REST_Z)
    s.rot_mat = rs.Angle(yaw, 0, 0).as_rot_mat()
    s.vel = rs.Vec(speed * math.cos(yaw), speed * math.sin(yaw), 0)
    s.ang_vel = rs.Vec(0, 0, 0)
    s.boost = 100.0
    c.set_state(s)
    return c


def probe_accel_curves():
    """Ground acceleration as a function of forward speed, throttle-only and
    throttle+boost.  Measured by holding the input and differencing speed."""
    for label, boost in (("throttle", False), ("boost", True)):
        a = arena()
        c = make_car(a)
        c.set_controls(rs.CarControls(throttle=1.0, boost=boost))
        prev = 0.0
        curve = {}
        for i in range(1, 1200):  # 10 s
            a.step(1)
            st = c.get_state()
            v = math.hypot(st.vel.x, st.vel.y)
            acc = (v - prev) / TICK
            b = int(prev // 100) * 100
            curve.setdefault(b, []).append(acc)
            prev = v
            # The flat arena is only 8192 uu wide; recentre the car every tick so
            # a 10 s run does not end against the side wall.  The interior is
            # translation-invariant, so this changes nothing physical.
            st.pos = rs.Vec(0, 0, st.pos.z)
            st.boost = 100.0  # keep the tank full; drain is measured separately
            c.set_state(st)
        OUT[f"accel_curve_{label}"] = {k: sum(v) / len(v) for k, v in sorted(curve.items())}
        OUT[f"top_speed_{label}_uu_s"] = prev
    # boost drain, in tank-fractions per second
    a = arena()
    c = make_car(a, speed=100.0)
    c.set_controls(rs.CarControls(throttle=1.0, boost=True))
    a.step(24)
    series = []
    for _ in range(120):
        a.step(1)
        st = c.get_state()
        series.append(st.boost)
        st.pos = rs.Vec(0, 0, st.pos.z)
        c.set_state(st)
    OUT["boost_drain_frac_per_s"] = (series[0] - series[-1]) / 100.0 / ((len(series) - 1) * TICK)
    OUT["boost_series_head"] = series[:6]
    OUT["boost_used_per_second_const"] = C.BOOST_USED_PER_SECOND / 100.0


def probe_turn_radius():
    """Instantaneous minimum turn radius at a given ground speed: put the car at
    that speed pointing along its velocity, hold full steer and full throttle,
    and read the yaw rate over the first 0.1 s (speed drifts < 2% over that)."""
    out, sign = {}, {}
    for v in (200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2300):
        a = arena()
        c = make_car(a, speed=v)
        c.set_controls(rs.CarControls(throttle=1.0, steer=1.0))
        a.step(6)  # let the suspension and the steer angle settle
        st0 = c.get_state()
        y0 = math.atan2(st0.rot_mat.forward.y, st0.rot_mat.forward.x)
        a.step(12)
        st1 = c.get_state()
        y1 = math.atan2(st1.rot_mat.forward.y, st1.rot_mat.forward.x)
        dpsi = (y1 - y0 + math.pi) % (2 * math.pi) - math.pi
        rate = dpsi / (12 * TICK)
        vv = math.hypot(st1.vel.x, st1.vel.y)
        out[v] = {
            "yaw_rate_deg_s": math.degrees(abs(rate)),
            "radius_uu": vv / abs(rate) if abs(rate) > 1e-6 else None,
            "speed_at_measure": vv,
        }
        sign[v] = "left(+yaw)" if rate > 0 else "right(-yaw)"
    OUT["turn_by_speed"] = out
    OUT["steer_plus1_sign_convention"] = sign[1000]


def probe_jump_and_flip():
    a = arena()
    c = make_car(a)
    a.step(6)
    c.set_controls(rs.CarControls(jump=True))
    a.step(1)
    OUT["jump_vz_first_tick_uu_s"] = c.get_state().vel.z
    peak = 0.0
    for i in range(240):
        a.step(1)
        st = c.get_state()
        peak = max(peak, st.pos.z)
        if i > 30 and st.is_on_ground:
            break
        # hold the jump for its full duration, as a real full-power jump does
        c.set_controls(rs.CarControls(jump=i < 24))
    OUT["jump_apex_z_uu"] = peak
    # full-power single jump: peak vz reached while the jump accel is applied
    a = arena()
    c = make_car(a)
    a.step(6)
    best = 0.0
    for i in range(40):
        c.set_controls(rs.CarControls(jump=True))
        a.step(1)
        best = max(best, c.get_state().vel.z)
    OUT["jump_peak_vz_uu_s"] = best

    # forward flip (dodge) from a car travelling at 1000 uu/s
    for name, (py, sx) in (
        ("forward", (-1.0, 0.0)),
        ("side", (0.0, 1.0)),
        ("backward", (1.0, 0.0)),
    ):
        a = arena()
        c = make_car(a, speed=1000.0)
        a.step(6)
        c.set_controls(rs.CarControls(jump=True))
        a.step(4)
        c.set_controls(rs.CarControls(jump=False))
        a.step(4)
        before = c.get_state()
        vb = (before.vel.x, before.vel.y, before.vel.z)
        c.set_controls(rs.CarControls(jump=True, pitch=py, roll=sx, yaw=sx))
        a.step(2)
        after = c.get_state()
        va = (after.vel.x, after.vel.y, after.vel.z)
        OUT[f"flip_{name}_dv"] = {
            "dvx": va[0] - vb[0],
            "dvy": va[1] - vb[1],
            "dvz": va[2] - vb[2],
            "dspeed_horiz": math.hypot(va[0], va[1]) - math.hypot(vb[0], vb[1]),
        }


def probe_supersonic():
    """Threshold and hysteresis."""
    a = arena()
    c = make_car(a, speed=2150.0)
    a.step(2)
    OUT["supersonic_at_2150_from_rest"] = c.get_state().is_supersonic
    a = arena()
    c = make_car(a, speed=2250.0)
    a.step(2)
    on = c.get_state().is_supersonic
    st = c.get_state()
    st.vel = rs.Vec(2150, 0, 0)
    c.set_state(st)
    a.step(2)
    OUT["supersonic_2250_then_2150"] = {
        "at_2250": on,
        "after_drop_to_2150": c.get_state().is_supersonic,
    }
    OUT["supersonic_start_speed"] = C.SUPERSONIC_START_SPEED
    OUT["supersonic_maintain_min_speed"] = C.SUPERSONIC_MAINTAIN_MIN_SPEED
    OUT["supersonic_maintain_max_time"] = C.SUPERSONIC_MAINTAIN_MAX_TIME


def probe_ball_car_hit():
    """A car driving straight into a resting ball, centred and with lateral
    offsets.  Reports the ball's departure speed and direction."""
    res = {}
    for speed in (500, 1000, 1500, 2000):
        for off in (0, 40, 80):
            a = arena()
            bs(a, (0, 400, C.BALL_REST_Z), (0, 0, 0))
            c = make_car(a, speed=speed, yaw=math.pi / 2)
            st = c.get_state()
            st.pos = rs.Vec(off, 0, C.CAR_SPAWN_REST_Z)
            c.set_state(st)
            c.set_controls(rs.CarControls(throttle=0.0))
            best = None
            for _ in range(240):
                # hold the approach speed exactly, so the label is the impact speed
                st = c.get_state()
                st.vel = rs.Vec(0, speed, st.vel.z)
                c.set_state(st)
                a.step(1)
                _, v, _ = bget(a)
                if math.hypot(v[0], v[1]) > 20:
                    best = v
                    break
            if best:
                res[f"{speed}@{off}"] = {
                    "ball_speed": norm(best),
                    "vx": best[0],
                    "vy": best[1],
                    "vz": best[2],
                    "elevation_deg": math.degrees(math.asin(best[2] / max(norm(best), 1e-6))),
                }
            else:
                res[f"{speed}@{off}"] = None
    OUT["ball_car_hit"] = res


def probe_ballistic_trajectory():
    """A shared reference rollout for divergence measurement: ball only, launched
    into the flat interior, sampled at 20 Hz for 6 s.  No cars, so nothing here
    depends on the control-model mismatch."""
    trajs = {}
    cases = {
        "lob": ((0.0, 0.0, 300.0), (600.0, 300.0, 1400.0)),
        "flat_bounce": ((0.0, 0.0, 800.0), (1200.0, 0.0, 0.0)),
        "wall_shot": ((0.0, 0.0, 1000.0), (2200.0, 400.0, 200.0)),
        "roller": ((0.0, 0.0, 93.15), (1800.0, 500.0, 0.0)),
    }
    for name, (p0, v0) in cases.items():
        a = arena()
        bs(a, p0, v0)
        rows = []
        for _ in range(120):  # 6 s at 20 Hz
            a.step(6)
            p, v, w = bget(a)
            rows.append({"p": list(p), "v": list(v), "w": list(w)})
        trajs[name] = {"p0": list(p0), "v0": list(v0), "rows": rows}
    OUT["ballistic"] = trajs


def probe_arena():
    OUT["arena"] = {
        "extent_x": C.ARENA_EXTENT_X,
        "extent_y": C.ARENA_EXTENT_Y,
        "height": C.ARENA_HEIGHT,
        "car_spawn_rest_z": C.CAR_SPAWN_REST_Z,
        "ball_radius": C.BALL_COLLISION_RADIUS_SOCCAR,
        "note": "flat-arena stub: no corner ramps, no back walls, no goals",
    }


PROBES = (
    probe_arena,
    probe_gravity,
    probe_ball_drag,
    probe_floor_restitution,
    probe_wall_restitution,
    probe_ball_caps,
    probe_ball_roll_decay,
    probe_accel_curves,
    probe_turn_radius,
    probe_jump_and_flip,
    probe_supersonic,
    probe_ball_car_hit,
    probe_ballistic_trajectory,
)


def run(out_dir: Path) -> dict:
    global rs, C
    rs = init_flat_arena(out_dir)
    C = rs.RLConst
    OUT.clear()
    for fn in PROBES:
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - keep going; a failed probe is reported as such
            OUT[f"ERROR_{fn.__name__}"] = f"{type(e).__name__}: {e}"
    write_json(out_dir, "out_rocketsim.json", OUT)
    return OUT


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    out = run(ap.parse_args().out)
    print(json.dumps({k: v for k, v in out.items() if k != "ballistic"}, indent=1))
