"""HOVER: a car can fly at a held altitude for a few seconds, as if ignoring gravity, then has to
land and recharge.

A worked example of writing a brand-new action against the behaviour contract: a new persistent
field (``car.extra["is_hovering"]``), a direct override of vertical physics (we control
``car.vel[2]`` ourselves rather than letting gravity have it), and profile-grounded horizontal
speed so the motion doesn't look invented out of thin air.
"""

from __future__ import annotations

from .. import actions
from ..actions import BOOST_KEY
from ..world import vlen, vnorm, vsub
from . import register
from .builtin import _apply_drive, _chase_ball


@register("hover")
def hover_chase(car, world, dt):
    ex = car.extra
    hovering = ex.get("is_hovering", False)
    cooldown = ex.get("hover_cooldown", 0.0)

    if not hovering:
        cooldown = max(0.0, cooldown - dt)
        ex["hover_cooldown"] = cooldown
        dist_to_ball = vlen(vsub(tuple(world.ball.loc), tuple(car.loc)))
        # more aggressive cars are more willing to pop into hover to chase an airborne ball
        if (
            cooldown <= 0
            and car.boost > 0.05
            and world.ball.loc[2] > 120
            and dist_to_ball > 150
            and world.rng.random() < 0.15 * car.temperament["aggression"]
        ):
            hovering = True
            ex["is_hovering"] = True
            ex["hover_time"] = 0.0
            car.on_ground = False

    if hovering:
        t = ex.get("hover_time", 0.0) + dt
        ex["hover_time"] = t
        # A hover holds the car level: without this, an air_roll_dir left over from a normal
        # airborne tick would keep physics_step rolling the car through the whole hover.
        car.state["air_roll_dir"] = 0
        # rise/settle to car.p["hover_height_uu"], then chase the ball's xy at a profile-realistic ground speed
        dz = car.p["hover_height_uu"] - car.loc[2]
        car.vel[2] = max(-400.0, min(400.0, dz * 3.0))
        to_ball = vsub(tuple(world.ball.loc), tuple(car.loc))
        dirn = vnorm((to_ball[0], to_ball[1], 0.0))
        speed = world.profile.sample("car_speed_nonSS", world.rng) * 0.8
        car.vel[0] += (dirn[0] * speed - car.vel[0]) * min(1.0, 3.0 * dt)
        car.vel[1] += (dirn[1] * speed - car.vel[1]) * min(1.0, 3.0 * dt)
        # hovering burns boost faster than driving
        car.boost = max(0.0, car.boost - 0.333 * 1.5 * dt)

        # This branch never reaches _apply_drive, so the press set is written here or the tick
        # records nothing at all. W because the car really is steering toward the ball, and boost
        # because hovering burns it: both are true even on the tick the hover ends.
        car.action = ["W", BOOST_KEY]

        if t >= car.p["hover_duration_s"] or car.boost <= 0:
            ex["is_hovering"] = False
            ex["hover_cooldown"] = car.p["hover_cooldown_s"]
            # falls out of hover naturally -- physics_step's gravity resumes once we stop holding
            # car.vel[2]
        # Pressed only if THIS frame will be serialised as hovering. The release above clears the
        # flag on the same tick it fires, so pressing before that check put the key on 8 frames per
        # run whose state said not-hovering: one per hover episode. The keys recorded for a tick
        # have to agree with the state written for the same tick.
        if ex.get("is_hovering"):
            actions.press_ability(car, "hover")
        return

    # not hovering: fall back to plain ball-chase driving
    target, spd, boost, jump = _chase_ball(car, world, dt)
    _apply_drive(car, target, spd, boost, jump, world, dt)
