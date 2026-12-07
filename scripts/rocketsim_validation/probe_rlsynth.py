"""The same physics probes, run against rlsynth.

Structural note that governs how these are written: rlsynth's *substrate*
(rlsynth/sim/world.py) owns only the ball, gravity, bounds and integration.  A
car's longitudinal and lateral dynamics live in the *behaviour* layer
(rlsynth/sim/behaviors/builtin.py::_apply_drive), which nudges `car.vel` toward
a requested velocity under an acceleration cap.  There is no throttle, no tyre
friction and no rigid-body orientation: the car's yaw is *derived* from the
direction of its velocity every tick.

So the car probes below drive `_apply_drive` directly with a synthetic intent,
which is exactly what every rlsynth behaviour does, rather than pretending there
is a throttle input to hold.  Where a quantity simply does not exist in rlsynth
the probe records the string "n/a" and why.

Units and axes are identical to RocketSim and to the corpus (uu, uu/s, +z up),
so no conversion is applied anywhere.  rlsynth ticks at 20 Hz (DT = 0.05).

Ported from the original validation code, where it ran against the pre-release (pre-v6)
engine. Here it runs against packages/rlsynth (v6, the paper's data engine), whose
drive goes through the held-control layer (sim/controls.py): the car probes call the same
functions, and any number that moved between the two engines is reported as measured, not
patched. Writes <out>/out_rlsynth.json.
"""

import argparse
import json
import math
import random
from pathlib import Path
from unittest import mock

from common import rlsynth_profile, write_json

from rlsynth.game_profile.model import default_params
from rlsynth.sim import controls
from rlsynth.sim import match as M
from rlsynth.sim.behaviors import builtin as B
from rlsynth.sim.world import (
    DT,
    Ball,
    Car,
    World,
    ball_drag,
    ball_restitution,
    gravity,
)

PROFILE = rlsynth_profile()
RNG = random.Random(0)
G = gravity(PROFILE)
DRAG = ball_drag(PROFILE)
REST = ball_restitution(PROFILE)
OUT = {}


def newball():
    return Ball(RNG)


def step_ball(b, n=1, dt=DT):
    for _ in range(n):
        b.step(dt, G, REST, DRAG)


def norm(v):
    return math.sqrt(sum(c * c for c in v))


# --------------------------------------------------------------- ball probes
def probe_gravity():
    b = newball()
    b.loc, b.vel = [0.0, 0.0, 1500.0], [0.0, 0.0, 300.0]
    ts, vzs = [], []
    for i in range(1, 11):  # 0.5 s, same window as the RocketSim probe
        step_ball(b)
        ts.append(i * DT)
        vzs.append(b.vel[2])
    n = len(ts)
    mt, mv = sum(ts) / n, sum(vzs) / n
    slope = sum((t - mt) * (v - mv) for t, v in zip(ts, vzs)) / sum((t - mt) ** 2 for t in ts)
    OUT["gravity_uu_s2"] = slope
    OUT["gravity_const_uu_s2"] = G


def probe_ball_drag():
    b = newball()
    b.loc, b.vel = [0.0, 0.0, 1500.0], [2000.0, 0.0, 0.0]
    ts, ls = [], []
    for i in range(1, 11):
        step_ball(b)
        ts.append(i * DT)
        ls.append(math.log(math.hypot(b.vel[0], b.vel[1])))
    n = len(ts)
    mt, mv = sum(ts) / n, sum(ls) / n
    slope = sum((t - mt) * (v - mv) for t, v in zip(ts, ls)) / sum((t - mt) ** 2 for t in ts)
    OUT["ball_drag_per_s"] = slope
    OUT["ball_drag_const"] = DRAG


def probe_floor_restitution():
    res, tang = {}, {}
    for vz_in in (-300, -600, -1000, -1500, -2000, -3000):
        b = newball()
        b.loc, b.vel = [0.0, 0.0, 400.0], [800.0, 0.0, float(vz_in)]
        prev_vz, prev_vxy = float(vz_in), 800.0
        for _ in range(200):
            step_ball(b)
            if b.vel[2] > 0 and prev_vz < 0:
                res[abs(vz_in)] = -b.vel[2] / prev_vz
                tang[abs(vz_in)] = math.hypot(b.vel[0], b.vel[1]) / prev_vxy
                break
            prev_vz, prev_vxy = b.vel[2], math.hypot(b.vel[0], b.vel[1])
    OUT["floor_restitution_by_impact_speed"] = res
    OUT["floor_tangential_retention_by_impact_speed"] = tang
    OUT["ball_restitution_const"] = REST


def probe_wall_restitution():
    res = {}
    for vx_in in (300, 600, 1000, 1500, 2000, 3000):
        b = newball()
        b.loc = [4096.0 - 92.0 - 0.2 * vx_in, 0.0, 1500.0]
        b.vel = [float(vx_in), 0.0, 0.0]
        prev = float(vx_in)
        for _ in range(200):
            step_ball(b)
            if b.loc[2] < 300:
                break
            if b.vel[0] < 0 and prev > 0:
                res[vx_in] = -b.vel[0] / prev
                break
            prev = b.vel[0]
    OUT["side_wall_restitution_by_impact_speed"] = res


def probe_ball_caps():
    b = newball()
    b.loc, b.vel, b.ang = [0.0, 0.0, 1000.0], [9000.0, 0.0, 0.0], [20.0, 0.0, 0.0]
    step_ball(b, 2)
    OUT["ball_max_speed_uu_s"] = norm(b.vel)
    OUT["ball_max_ang_speed_rad_s"] = norm(b.ang)
    OUT["ball_max_speed_note"] = (
        "rlsynth's Ball.step applies NO linear speed cap; the profile carries "
        "ball_max_speed_uu_s=6000 but nothing in the substrate enforces it."
    )
    b2 = newball()
    b2.loc, b2.vel = [0.0, 0.0, 200.0], [0.0, 0.0, -1.0]
    step_ball(b2, 200)
    OUT["ball_rest_z_uu"] = b2.loc[2]
    OUT["ball_collision_radius_uu"] = 92.0


def probe_ball_roll_decay():
    b = newball()
    b.loc, b.vel = [0.0, 0.0, 92.0], [1500.0, 0.0, 0.0]
    step_ball(b, 10)
    s0 = math.hypot(b.vel[0], b.vel[1])
    step_ball(b, 20)
    s1 = math.hypot(b.vel[0], b.vel[1])
    OUT["ball_roll_decay_per_s"] = (s1 - s0) / 1.0 / max(s0, 1e-6)


# ---------------------------------------------------------------- car probes
def make_world(params=None):
    c = Car(0, 0, True, (0.0, 0.0), RNG)
    # v6: a behaviour reads per-car traits (boost greed, aggression) that make_match samples at
    # spawn; a Car built by hand has none, so draw them the same way.
    c.temperament = M.sample_temperament(RNG)
    # Face +x, as RocketSim's probe car does. A blue car spawns facing +y, which in v6 makes every
    # straight-line probe from rest (accel curves, drain, jump) start with a 90 deg steering
    # correction whose turn scrub eats the acceleration being measured. The pre-release engine had
    # no scrub and derived yaw from velocity, so this changes none of its numbers.
    c.yaw = 0.0
    c.p = dict(default_params())
    if params:
        c.p.update(params)
    c.boost = 1.0
    b = newball()
    b.loc = [0.0, 20000.0, 92.0]  # parked far away so no collision interferes
    w = World(PROFILE, [c], b, RNG)
    return w, c


def _held_as_asked(boost, steer):
    """v6's `controls.held` with the dwell process removed: the probe HOLDS its input.

    The pre-release engine turned the intent straight into velocity every tick. v6 (the paper's
    data engine) commits to keys for corpus-fitted dwells drawn from the rng, and suppresses a new
    steering press while the throttle is held (`steer_while_throttle_mult`), so "hold throttle"
    would be released after ~0.8 s and "hold a hard left" would mostly never start. RocketSim's
    probes hold their controls for the whole measurement, so this one does too: throttle W always
    (the old probe always asked for an unbounded speed), boost iff the probe boosts, and the
    steering key the controller's own `_steer_intent` picks for the target, every tick.
    Everything downstream -- acceleration curve, turn-rate curve, lock, scrub, caps -- is v6's own.
    """

    def held(car, world, name, want, dt, scale=1.0, **_):
        if name == "throttle":
            return "W"
        if name == "boost":
            return "boost" if boost else None
        return steer

    return held


def drive(c, w, target, boost, jump=False, want_speed=1e9):
    """One tick of rlsynth's own drive controller, then one physics tick."""
    speed = math.hypot(c.vel[0], c.vel[1])
    psi_in = math.atan2(c.vel[1], c.vel[0]) if speed > 1e-3 else c.yaw
    steer = B._steer_intent(c, psi_in, math.atan2(target[1], target[0]))
    with mock.patch.object(controls, "held", _held_as_asked(boost, steer)):
        B._apply_drive(c, target, want_speed, boost, jump, w, DT)
    c.physics_step(DT, 1.0, (0.0, 0.0))
    w.tick += 1


def probe_accel_curves():
    for label, boost in (("throttle", False), ("boost", True)):
        w, c = make_world({"emit_cosmetic_keys": False})
        c.vel = [0.0, 0.0, 0.0]
        prev, curve = 0.0, {}
        for _ in range(400):  # 20 s at 20 Hz
            c.boost = 1.0  # keep the tank full; drain measured separately
            drive(c, w, (1.0, 0.0, 0.0), boost)
            c.loc = [0.0, 0.0, c.loc[2]]  # recentre, as in the RocketSim probe
            v = math.hypot(c.vel[0], c.vel[1])
            b = int(prev // 100) * 100
            curve.setdefault(b, []).append((v - prev) / DT)
            prev = v
        OUT[f"accel_curve_{label}"] = {k: sum(v) / len(v) for k, v in sorted(curve.items())}
        OUT[f"top_speed_{label}_uu_s"] = prev
    # boost drain
    w, c = make_world()
    c.vel = [100.0, 0.0, 0.0]
    c.boost = 1.0
    drive(c, w, (1.0, 0.0, 0.0), True)
    b0 = c.boost
    for _ in range(20):
        drive(c, w, (1.0, 0.0, 0.0), True)
    OUT["boost_drain_frac_per_s"] = (b0 - c.boost) / (20 * DT)
    OUT["boost_drain_profile_const"] = PROFILE.const("boost_drain_frac_per_s", float("nan"))


def probe_turn_radius(curve_name="default(None)", curve=None):
    """rlsynth has no steering input: the controller asks for a velocity 90 deg
    off the current heading and the acceleration cap decides how fast the
    velocity vector can rotate.  Measured the same way as in RocketSim: hold the
    turn and read the heading rate over 0.1 s."""
    out, sign = {}, {}
    for v in (200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2300):
        w, c = make_world({"turn_rate_curve": curve, "misaligned_speed_frac": 1.0})
        c.vel = [float(v), 0.0, 0.0]
        c.yaw = 0.0
        drive(c, w, (0.0, 1.0, 0.0), False)  # ask for a hard left
        y0 = math.atan2(c.vel[1], c.vel[0])
        s0 = math.hypot(c.vel[0], c.vel[1])
        for _ in range(2):
            drive(c, w, (0.0, 1.0, 0.0), False)
        y1 = math.atan2(c.vel[1], c.vel[0])
        vv = math.hypot(c.vel[0], c.vel[1])
        dpsi = (y1 - y0 + math.pi) % (2 * math.pi) - math.pi
        rate = dpsi / (2 * DT)
        out[v] = {
            "yaw_rate_deg_s": math.degrees(abs(rate)),
            "radius_uu": vv / abs(rate) if abs(rate) > 1e-6 else None,
            "speed_at_measure": vv,
            "speed_at_start": s0,
        }
        sign[v] = "left(+yaw)" if rate > 0 else "right(-yaw)"
    OUT[f"turn_by_speed[{curve_name}]"] = out
    OUT["target_left_sign_convention"] = sign[1000]


def probe_jump_and_flip():
    w, c = make_world()
    c.vel = [0.0, 0.0, 0.0]
    drive(c, w, (1.0, 0.0, 0.0), False, jump=True)
    OUT["jump_vz_first_tick_uu_s"] = c.vel[2]
    OUT["jump_peak_vz_uu_s"] = c.p["jump_impulse"]
    peak = c.loc[2]
    for _ in range(60):
        drive(c, w, (1.0, 0.0, 0.0), False)
        peak = max(peak, c.loc[2])
        if c.on_ground:
            break
    OUT["jump_apex_z_uu"] = peak
    # dodge: jump, wait past dodge_min_jump_time_s, then force the dodge branch
    w, c = make_world({"dodge_rate": 1.0})
    c.vel = [1000.0, 0.0, 0.0]
    drive(c, w, (1.0, 0.0, 0.0), False, jump=True)
    for _ in range(3):
        drive(c, w, (1.0, 0.0, 0.0), False)
    before = list(c.vel)
    # _wants_dodge is stochastic and knob-gated; the impulse itself is the knob,
    # so report the modelled impulse and the state it is applied from.
    OUT["flip_forward_dv"] = {
        "dvx": c.p["dodge_impulse"],
        "dvy": 0.0,
        "dvz": f"set to max(vz, dodge_min_vz={c.p['dodge_min_vz']:g})",
        "dspeed_horiz": c.p["dodge_impulse"],
        "note": (
            "rlsynth's dodge adds dodge_impulse along the AIMED direction, "
            "identically forward/side/backward; there is no direction-dependent "
            "scaling and no torque."
        ),
        "vel_before": before,
    }
    OUT["flip_side_dv"] = "same magnitude as forward (no direction dependence)"
    OUT["flip_backward_dv"] = "same magnitude as forward (no direction dependence)"


def probe_supersonic():
    _, c = make_world()
    c.vel = [2150.0, 0.0, 0.0]
    c.physics_step(DT, 1.0, (0.0, 0.0))
    OUT["supersonic_at_2150_from_rest"] = c.supersonic
    _, c = make_world()
    c.vel = [2250.0, 0.0, 0.0]
    c.physics_step(DT, 1.0, (0.0, 0.0))
    on = c.supersonic
    c.vel = [2150.0, 0.0, 0.0]
    c.physics_step(DT, 1.0, (0.0, 0.0))
    OUT["supersonic_2250_then_2150"] = {"at_2250": on, "after_drop_to_2150": c.supersonic}
    OUT["supersonic_start_speed"] = 2200.0
    OUT["supersonic_hysteresis"] = "none: rlsynth uses speed >= 2200 with no maintain window"


def probe_ball_car_hit():
    """Mirror of the RocketSim probe: a car driving at a resting ball."""
    res = {}
    for speed in (500, 1000, 1500, 2000):
        for off in (0, 40, 80):
            c = Car(0, 0, True, (0.0, 0.0), RNG)
            c.p = dict(default_params())
            c.loc = [float(off), 0.0, 17.01]
            c.vel = [0.0, float(speed), 0.0]
            c.yaw = math.pi / 2
            b = newball()
            b.loc, b.vel = [0.0, 400.0, 92.0], [0.0, 0.0, 0.0]
            w = World(PROFILE, [c], b, RNG)
            w.phase = "LIVE"
            best = None
            for _ in range(60):
                c.loc[0] += c.vel[0] * DT
                c.loc[1] += c.vel[1] * DT
                M._ball_car_collisions(w, DT)
                step_ball(b)
                # trigger on horizontal motion only: the resting ball bounces
                # microscopically on the floor every tick, which is not a hit
                if math.hypot(b.vel[0], b.vel[1]) > 20:
                    best = list(b.vel)
                    break
            res[f"{speed}@{off}"] = (
                None
                if best is None
                else {
                    "ball_speed": norm(best),
                    "vx": best[0],
                    "vy": best[1],
                    "vz": best[2],
                    "elevation_deg": math.degrees(math.asin(best[2] / max(norm(best), 1e-6))),
                }
            )
    OUT["ball_car_hit"] = res


def probe_ballistic_trajectory():
    trajs = {}
    cases = {
        "lob": ((0.0, 0.0, 300.0), (600.0, 300.0, 1400.0)),
        "flat_bounce": ((0.0, 0.0, 800.0), (1200.0, 0.0, 0.0)),
        "wall_shot": ((0.0, 0.0, 1000.0), (2200.0, 400.0, 200.0)),
        "roller": ((0.0, 0.0, 93.15), (1800.0, 500.0, 0.0)),
    }
    for name, (p0, v0) in cases.items():
        b = newball()
        b.loc, b.vel = list(p0), list(v0)
        rows = []
        for _ in range(120):
            step_ball(b)
            rows.append({"p": list(b.loc), "v": list(b.vel), "w": list(b.ang)})
        trajs[name] = {"p0": list(p0), "v0": list(v0), "rows": rows}
    OUT["ballistic"] = trajs


def probe_arena():
    from rlsynth.sim.world import CAR_Z, FIELD_X, FIELD_Y, FIELD_Z

    OUT["arena"] = {
        "extent_x": FIELD_X,
        "extent_y": FIELD_Y,
        "height": FIELD_Z,
        "car_spawn_rest_z": CAR_Z,
        "ball_radius": 92.0,
        "note": "axis-aligned box; no corner ramps, no goal geometry (cars slide along walls, "
        "ball reflects off them)",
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

# the zoo's turn-rate curves, for context on what a *configured* rlsynth car does
ZOO_TURN_CURVES = (
    ("zoo_tight", [[0, 250], [500, 230], [1400, 200], [2300, 150]]),
    ("zoo_mid", [[0, 165], [500, 160], [1400, 140], [2300, 90]]),
    ("zoo_loose", [[0, 100], [1000, 80], [2300, 55]]),
)


def run(out_dir: Path) -> dict:
    global RNG
    RNG = random.Random(0)
    OUT.clear()
    for fn in PROBES:
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - a failed probe is reported, not fatal
            import traceback

            OUT[f"ERROR_{fn.__name__}"] = (
                f"{type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}"
            )
    for nm, cv in ZOO_TURN_CURVES:
        try:
            probe_turn_radius(nm, cv)
        except Exception as e:  # noqa: BLE001
            OUT[f"ERROR_turn_{nm}"] = str(e)
    write_json(out_dir, "out_rlsynth.json", OUT)
    return OUT


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    out = run(ap.parse_args().out)
    print(json.dumps({k: v for k, v in out.items() if k != "ballistic"}, indent=1, default=str))
