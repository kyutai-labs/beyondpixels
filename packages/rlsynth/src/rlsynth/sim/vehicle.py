"""Keys become motion: the car's response to the throttle, brake, boost, steering and jump keys.

Every constant is the world profile's (`car_*`, measured on recorded matches by
`scripts/fit_rolesynth_car.py`; engine v7), so a policy-driven car (`behaviors.builtin`) and a
key-driven one (`behaviors.replay_keys`) obey one physics. What stays a behaviour knob is how a
driver USES the car (how far it turns the wheel, `steer_frac`), and two things this point-mass car
needs because it has no chassis: the speed lost to cornering and the air multipliers.

    throttle W   a = a0 (1 - v / fade) up to the throttle top speed (~1,410 uu/s), 0 above it
    boost        + the boost acceleration, up to the 2,300 uu/s cap; drains the tank
    brake S      - the brake deceleration
    no key       - the coast deceleration (on the ground, not boosting)
    steering     the yaw rate closes `car_yaw_response` of its gap to steer_frac x the measured
                 full-lock rate each tick, on pressing and on releasing alike (the recordings: 55%
                 per frame, so a one-frame tap turns at half rate and a car turns on briefly after
                 the key is let go)
"""

from __future__ import annotations

import itertools
import math

from .world import wrap_pi


def curve_at(curve, x: float) -> float:
    """Piecewise-linear lookup on `[[x, y], ...]`, clamped outside its range."""
    if x <= curve[0][0]:
        return curve[0][1]
    for (x0, y0), (x1, y1) in itertools.pairwise(curve):
        if x <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return curve[-1][1]


def turn_limit_deg_s(profile, speed: float) -> float:
    """How fast a car turns at full lock at this ground speed, once the turn has settled, deg/s."""
    return curve_at(profile.const("car_turn_rate_curve"), speed)


def drive(
    car, world, *, throttle, steer, steer_frac, boosting, dt, max_turn_deg_s=None, throttle_gain=1.0
):
    """Apply one tick of held keys to `car.vel`; returns (heading, yaw rate) after the tick.

    `throttle` is "W", "S" or None, `steer` "A", "D" or None, `steer_frac` in [0, 1] how far the
    wheel is turned, and `max_turn_deg_s` an optional behaviour cap on the turn rate (a driver who
    never turns as hard as the car can). `throttle_gain` scales the throttle and brake (only
    `replay_keys`' calibration uses it). Boost drains the tank here; the caller decided the key
    was usable (`car.boost > 0`).
    """
    prof, p = world.profile, car.p
    speed_in = math.hypot(car.vel[0], car.vel[1])
    psi_in = math.atan2(car.vel[1], car.vel[0]) if speed_in > 1e-3 else car.yaw
    on_ground = car.on_ground
    target = 0.0  # deg/s, signed: D turns +atan2, A -atan2 (the arena is left-handed)
    if steer is not None:
        target = turn_limit_deg_s(prof, speed_in)
        if max_turn_deg_s is not None:
            target = min(target, max_turn_deg_s)
        target *= steer_frac * (1.0 if steer == "D" else -1.0)
        if not on_ground:
            target *= p["air_turn_mult"]
    rate = car.state.get("yaw_rate", 0.0)
    rate += prof.const("car_yaw_response") * (target - rate)
    car.state["yaw_rate"] = rate
    psi_rate = math.radians(rate)
    psi = wrap_pi(psi_in + psi_rate * dt)

    accel = 0.0
    if boosting:
        accel += prof.const("car_boost_accel_uu_s2")
        car.boost = max(0.0, car.boost - prof.const("car_boost_drain_per_s") * dt)
    if throttle == "W":
        if speed_in < prof.const("car_throttle_top_speed_uu_s"):
            fade = prof.const("car_throttle_fade_uu_s")
            a0 = prof.const("car_throttle_accel_uu_s2")
            accel += throttle_gain * a0 * max(0.0, 1.0 - speed_in / fade)
    elif throttle == "S":
        accel -= throttle_gain * prof.const("car_brake_decel_uu_s2")
    elif on_ground and not boosting:
        accel -= prof.const("car_coast_decel_uu_s2")
    if not on_ground:
        accel *= p["air_accel_mult"]
    if on_ground:
        # Cornering costs speed: this car has no tyres to scrub, so the loss is a knob.
        accel -= p["turn_scrub_uu_s2_per_rad_s"] * abs(psi_rate)
    # Over the throttle top speed without boost a car keeps its speed (W) or coasts down: there is
    # no snap to a lower cap. The hard cap is the game's 2,300 uu/s.
    speed = min(max(0.0, speed_in + accel * dt), prof.const("max_speed_uu_s"))
    car.vel[0], car.vel[1] = speed * math.cos(psi), speed * math.sin(psi)
    if speed <= 1e-3:
        car.yaw = psi  # a stopped car's heading survives to the next tick only through yaw
    return psi, psi_rate


def jump(car, world) -> None:
    """Leave the ground. The held-jump lift is applied by `Car.physics_step`."""
    car.has_jumped = True
    car.vel[2] = world.profile.const("car_jump_impulse_uu_s")
    car.on_ground = False
    car.jump_time = 0.0


def dodge(car, world, heading: float) -> None:
    """Spend the flip: a horizontal kick along `heading`."""
    car.has_double_jumped = True
    car.is_dodging = True
    car.dodge_time = 0.0
    car.has_flip = False
    kick = world.profile.const("car_dodge_impulse_uu_s")
    car.vel[0] += math.cos(heading) * kick
    car.vel[1] += math.sin(heading) * kick
    car.vel[2] = max(car.vel[2], car.p["dodge_min_vz"])
