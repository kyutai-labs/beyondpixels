"""MAGNET: a car can attract the ball toward itself for exactly one second, then must recharge.

Written purely against the behaviour contract -- nothing in ``world.py`` or ``match.py`` knows
this exists. It is the "override state directly" flavour of the contract: the pull is applied by
writing ``world.ball.vel`` each tick rather than by nudging the car, because "the ball comes to
me" is not expressible as a driving target.

New persistent state (rides along in the output ``.jsonl`` automatically via ``car.extra``):

    car.extra["is_using_magnet"]  bool
    car.extra["magnet_time"]      seconds into the current pull, 0.0 -> 1.0
    car.extra["magnet_cooldown"]  seconds until it can be used again

Design notes worth knowing before tuning this:

* **Gravity is deliberately NOT cancelled.** The pull is simply strong enough (3500 uu/s^2 against
  gravity's 650) to dominate, so an airborne ball arcs in rather than being teleported. Cancelling
  gravity made it read as a tractor beam that had left the physics behind.
* **The perpendicular velocity component is damped**, otherwise a ball with any sideways speed
  orbits the car instead of arriving -- the pull alone is a central force, and central forces
  produce orbits.
* **Two cars can magnet the same ball at once.** Each applies its own impulse in its own
  behaviour call, so the result is a genuine tug-of-war rather than one car winning arbitrarily.
  That is intentional; it is the interesting case. To make it exclusive, gate on
  ``any(c.extra.get("is_using_magnet") for c in world.cars)`` at the trigger.
* Ball speed is clamped to the dataset's 6000 uu/s ceiling so the magnet cannot produce a ball
  faster than the schema allows.
"""

from __future__ import annotations

import math

from .. import actions
from ..world import vlen, vnorm, vsub
from . import register
from .builtin import _apply_drive, _chase_ball

BALL_MAX_SPEED = 6000.0
BALL_RADIUS = 92.75


def _capture_point(car):
    """Just in front of the nose, at ball height -- so a completed pull looks like a dribble
    setup rather than the ball sinking into the chassis."""
    return (
        car.loc[0] + math.cos(car.yaw) * car.p["magnet_hold_dist"],
        car.loc[1] + math.sin(car.yaw) * car.p["magnet_hold_dist"],
        max(BALL_RADIUS, car.loc[2] + 30.0),
    )


def _apply_pull(car, world, dt):
    ball = world.ball
    tgt = _capture_point(car)
    to_tgt = vsub(tgt, tuple(ball.loc))
    d = vlen(to_tgt)
    if d < 1e-3:
        return
    dirn = vnorm(to_tgt)

    # Ease the pull off right at the capture point so the ball settles instead of overshooting
    # through the car and back out the other side.
    strength = car.p["magnet_accel"] * min(1.0, d / 250.0)
    for i in range(3):
        ball.vel[i] += dirn[i] * strength * dt

    # Kill sideways velocity, or the ball orbits rather than arrives.
    v_par = sum(ball.vel[i] * dirn[i] for i in range(3))
    k = min(1.0, car.p["magnet_perp_damp"] * dt)
    for i in range(3):
        perp = ball.vel[i] - dirn[i] * v_par
        ball.vel[i] -= perp * k

    sp = vlen(tuple(ball.vel))
    if sp > BALL_MAX_SPEED:
        for i in range(3):
            ball.vel[i] *= BALL_MAX_SPEED / sp


@register("magnet")
def magnet_chase(car, world, dt):
    """Ball-chase driving, plus the magnet ability layered on top."""
    ex = car.extra
    active = ex.get("is_using_magnet", False)
    cooldown = ex.get("magnet_cooldown", 0.0)

    if not active:
        cooldown = max(0.0, cooldown - dt)
        ex["magnet_cooldown"] = cooldown
        ex["magnet_time"] = 0.0

        dist = vlen(vsub(tuple(world.ball.loc), tuple(car.loc)))
        # Only during live play: firing it during a kickoff freeze or a goal replay would drag the
        # ball around while the match state machine believes the ball is parked.
        # Require enough boost up front to fund the WHOLE second. Checking boost each tick instead
        # let the pull terminate early, which contradicts "for 1 full second" -- measured episodes
        # came out 4-19 ticks long instead of a clean 20.
        if (
            getattr(world, "phase", "LIVE") == "LIVE"
            and cooldown <= 0.0
            and car.boost >= car.p["magnet_boost_drain"] * car.p["magnet_duration_s"] + 0.02
            and car.p["magnet_hold_dist"] * 1.5 < dist < car.p["magnet_range_uu"]
            and world.rng.random() < 0.20 * car.temperament["aggression"]
        ):
            active = True
            ex["is_using_magnet"] = True
            ex["magnet_time"] = 0.0

    if active:
        t = ex.get("magnet_time", 0.0) + dt
        # Release only on the tick AFTER the full second has elapsed. Clearing the flag on the
        # tick where t first reaches 1.0 would serialise that frame as not-magnetising, giving 19
        # active ticks for a 1.0 s ability -- the frame is written after this hook runs.
        if t > car.p["magnet_duration_s"] + 1e-9:
            ex["is_using_magnet"] = False
            ex["magnet_time"] = 0.0
            ex["magnet_cooldown"] = car.p["magnet_cooldown_s"]
        else:
            ex["magnet_time"] = t
            _apply_pull(car, world, dt)
            car.boost = max(0.0, car.boost - car.p["magnet_boost_drain"] * dt)

    # The car still drives normally the whole time -- the magnet is an extra, not a replacement.
    target, spd, boost, jump = _chase_ball(car, world, dt)
    _apply_drive(car, target, spd, boost, jump, world, dt)
    # After the drive, so the ability key JOINS the throttle and steering keys rather than replacing
    # them: a pull happens while driving. Read from the flag rather than the local, because the
    # release branch above clears it on the tick after the last active one, and the frame written
    # for this tick must agree with the keys recorded for it.
    if ex.get("is_using_magnet"):
        actions.press_ability(car, "magnet")
