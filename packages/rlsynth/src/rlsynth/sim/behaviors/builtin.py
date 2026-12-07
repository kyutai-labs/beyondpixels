"""The built-in behaviours (`normal`, `chaotic`, `derby`) and the drive every behaviour shares:
an intent (target, speed, boost, jump) becomes held keys (`sim/controls.py`), and the keys become
motion. See ``behaviors/__init__.py`` for the behaviour contract.

Every knob is read from `car.p` (`game_profile/defaults.json`). A knob left at its default draws
no randomness, so a profile that does not use a mechanism leaves every seed's rng stream intact.
"""

from __future__ import annotations

import math

from .. import controls, vehicle
from ..actions import record as record_action
from ..actions import record_keys
from ..world import FIELD_X, FIELD_Y, PADS, clamp, gravity, vlen, vnorm, vsub, wrap_pi
from . import register

#: Airborne heading error above which the car air-rolls. Decided here in the drive layer (not at
#: recording time) because the roll input is real physics now: `Car.physics_step` integrates a roll
#: angle from `car.state["air_roll_dir"]`, and `record` emits Q/E from the same value -- one fact,
#: two faithful views of it. Rare in the real data (1.9% / 2.2%), hence the big threshold.
AIR_ROLL_ANGLE_DEG = 55.0
#: Below this ground speed a car may start a throttle hold whatever its heading error.
STOPPED_UU_S = 300.0


def _fires(rate_per_s: float, dt: float, rng) -> bool:
    """Did an event with this per-second rate happen during this tick?

    `1 - exp(-rate*dt)` rather than `rate*dt` so a knob means the same thing at any frame rate --
    which matters now that fps is a parameter. Returns False without drawing when the rate is 0, so
    a profile that leaves the knob alone consumes no randomness.
    """
    if rate_per_s <= 0.0:
        return False
    return rng.random() < 1.0 - math.exp(-rate_per_s * dt)


def _nearest_pad(car):
    """Nearest pad worth detouring to.

    All 34, not just the six big ones: a real player grabs small pads en route rather than crossing
    the field for a full one, and restricting this to big pads was half the reason generated cars
    lived on empty.
    """
    pads = PADS if car.p["pad_detour_all_pads"] else [(x, y) for x, y, *_ in PADS[:6]]
    best = min(pads, key=lambda q: (q[0] - car.loc[0]) ** 2 + (q[1] - car.loc[1]) ** 2)
    return best[0], best[1]


def _pad_on_the_way(car, world, target_dir):
    """Redirect a drive target through a boost pad that is nearly on the way.

    This is the difference between a car that collects and one that starves. The emergency detour
    below only fires once boost is already under `low_boost_threshold`, so a car would burn down to
    the threshold, grab one pad and burn it again: it never reached full, and holding boost is what
    the real bots do 28.7% of the time.

    A pad qualifies if it is ahead, short of the target, within `pad_pickup_corridor_uu` of the
    straight line, and off cooldown. That last one matters: `world.pad_ready_at` is the truth, and
    steering to a pad that has not respawned collects nothing while looking deliberate.

    "Short of the target" is the throughput limit: a car chasing a ball 500 uu away searches a
    500 uu segment and therefore collects nothing, which is why generated cars sit on an empty
    tank for two thirds of the match (P(boost key) plateaus at 0.07 against the recorded 0.29 --
    see `pad_pickup_reach_uu`, the knob that lengthens the segment).

    Deterministic: no rng, so it cannot perturb any seed's stream.
    """
    corridor = car.p["pad_pickup_corridor_uu"]
    if corridor <= 0.0 or car.boost >= car.p["pad_pickup_max_boost"]:
        return target_dir
    # Never during a kickoff. A real player drives straight at the ball off the whistle, and
    # detouring there cost 7% of the measured kickoff commitment for no boost worth having.
    if getattr(world, "phase", "LIVE") == "KICKOFF":
        return target_dir
    dx, dy = target_dir[0], target_dir[1]
    seg = math.hypot(dx, dy)
    if seg < 1.0:
        return target_dir
    # Look this far along the line even when the target is nearer than that, so a car with a
    # close target can still see the pad just past it. 0 keeps the old "short of the target"
    # rule exactly.
    seg = max(seg, car.p["pad_pickup_reach_uu"])
    ux, uy = dx / seg, dy / seg
    best = None
    for i, (px, py, _radius, amount, _respawn) in enumerate(PADS):
        if world.pad_ready_at[i] > world.match_elapsed_s:
            continue
        rx, ry = px - car.loc[0], py - car.loc[1]
        along = rx * ux + ry * uy
        if along <= 0.0 or along > seg:
            continue  # behind the car, or beyond where it is going
        off = abs(rx * uy - ry * ux)
        if off > corridor:
            continue
        # Cheapest detour per unit of boost, so a big pad is worth a longer deviation.
        cost = off / max(amount, 1e-6)
        if best is None or cost < best[0]:
            best = (cost, px, py)
    if best is None:
        return target_dir
    return (best[1] - car.loc[0], best[2] - car.loc[1], target_dir[2])


def _is_closest_to_ball(car, world):
    ball = world.ball
    my_d = (car.loc[0] - ball.loc[0]) ** 2 + (car.loc[1] - ball.loc[1]) ** 2
    return all(
        my_d <= (o.loc[0] - ball.loc[0]) ** 2 + (o.loc[1] - ball.loc[1]) ** 2
        for o in world.cars
        if o is not car and not o.demolished
    )


def _landing_xy(world):
    """Ballistic landing point of the ball (gravity only, drag ~1%/0.3s ignored at this horizon):
    solve z + vz*t - g/2*t^2 = ball_radius for t, then advance x/y linearly."""
    b = world.ball
    g = -gravity(world.profile)  # positive-down magnitude
    z0 = b.loc[2] - 92.0
    vz = b.vel[2]
    disc = vz * vz + 2 * g * z0
    t = (vz + math.sqrt(max(0.0, disc))) / g if g > 1e-6 else 0.0
    return (
        clamp(b.loc[0] + b.vel[0] * t, -FIELD_X, FIELD_X),
        clamp(b.loc[1] + b.vel[1] * t, -FIELD_Y, FIELD_Y),
    )


def _timed_jump(car, world):
    """Jump NOW iff the ball will be jump-touchable ~when the jump peaks -- replaces a
    coin-flip-when-close rule that physically could not connect with any ball hovering above
    ~280uu. Predicts the ball ballistically JUMP_LEAD_S ahead and jumps when the predicted
    position is inside the touch envelope of the jump apex."""
    if not car.on_ground:
        return False
    b = world.ball
    if b.loc[2] < car.p["jump_ground_ball_z"]:  # ground ball: no jump needed
        return False
    g = gravity(world.profile)  # negative
    # Predicting the ball at the wrong horizon makes the jump physically miss -- no special-casing
    # needed, the ballistic predictor below does the work. `jump_lead_bias` is this car's constant
    # timing bias (drawn at spawn); `mistime_jump_prob` adds a per-decision blunder on top.
    t = car.p["jump_lead_s"] + car.state.get("jump_lead_bias", 0.0)
    if car.p["mistime_jump_prob"] > 0.0 and world.rng.random() < car.p["mistime_jump_prob"]:
        off = car.p["mistime_jump_offset_s"]
        t += off if world.rng.random() < 0.5 else -off
    t = max(0.0, t)
    pz = max(92.0, b.loc[2] + b.vel[2] * t + 0.5 * g * t * t)
    px = b.loc[0] + b.vel[0] * t
    py = b.loc[1] + b.vel[1] * t
    # jump apex: car z ~250; touch radius ~182 -> predicted ball z must be under ~430 and the
    # predicted xy must be roughly where the car already is (a car can't steer much mid-jump)
    return (
        pz < car.p["jump_apex_z"]
        and math.hypot(px - car.loc[0], py - car.loc[1]) < car.p["jump_xy_tolerance"]
    )


def _closest_of_team(car, world):
    ball = world.ball
    my_d = (car.loc[0] - ball.loc[0]) ** 2 + (car.loc[1] - ball.loc[1]) ** 2
    return all(
        my_d <= (o.loc[0] - ball.loc[0]) ** 2 + (o.loc[1] - ball.loc[1]) ** 2
        for o in world.cars
        if o is not car and o.team == car.team and not o.demolished
    )


def _support_point(car, world):
    """The goal-side position a car takes when it is not the one challenging.

    Shared with the rotation branch so "hanging back" means one thing in this file. It tracks the
    ball, which is what keeps a car that is not attacking still moving.
    """
    own_goal_y = -FIELD_Y if car.team == 0 else FIELD_Y
    return (
        world.ball.loc[0] * car.p["support_ball_x_frac"],
        own_goal_y * car.p["support_goal_y_frac"]
        + world.ball.loc[1] * car.p["support_ball_y_frac"],
    )


def _hold_target(car, world, point):
    """Drive-to-a-spot intent for a car that is not engaging with the ball.

    `point` is `[x_frac, y_frac]` of the car's OWN half, so the same numbers mirror correctly for
    both teams: `[0, 0.75]` is "three-quarters of the way back toward my own goal, centred".

    A purely fixed point has a failure mode worth knowing about: the car arrives, `want_speed` eases
    to zero and it stands still until something else changes its mind. Over a 45 s opening that is
    four statues, which is what `hold_ball_bias` exists to avoid -- it slides the target toward the
    ball-tracking support point, so the car keeps repositioning as play moves.
    """
    own_goal_y = -FIELD_Y if car.team == 0 else FIELD_Y
    tx = FIELD_X * point[0] * (1.0 if car.team == 0 else -1.0)
    ty = own_goal_y * point[1]
    bias = car.p["hold_ball_bias"]
    if bias > 0.0:
        sx, sy = _support_point(car, world)
        tx += (sx - tx) * bias
        ty += (sy - ty) * bias
    target = (tx - car.loc[0], ty - car.loc[1], 0.0)
    d = math.hypot(target[0], target[1])
    # Ease off on arrival rather than orbiting the spot at full speed.
    want_speed = min(car.p["support_speed_cap"], max(0.0, d * car.p["support_speed_gain"]))
    return target, want_speed, False, False


def _held_decision(car, world, key: str, prob: float, commit_s: float) -> bool:
    """A yes/no decision re-rolled only every `commit_s` seconds, cached on the car.

    A per-tick coin flip at 20 Hz makes a car twitch between two targets several times a second,
    which reads as corrupted data rather than indecision. Committing to the outcome for a while is
    what makes "sometimes engages, sometimes hangs back" look like a player.

    Draws nothing when `prob` is >= 1 or <= 0: the answer is already determined, and an ungated
    draw here would shift the rng stream for every profile that leaves the knob at its default.
    """
    if prob >= 1.0:
        return True
    if prob <= 0.0:
        return False
    until = car.state.get(key + "_until")
    if until is None or world.match_elapsed_s >= until:
        car.state[key] = world.rng.random() < prob
        # A zero commit window would re-roll every tick, defeating the point; floor it at one tick.
        car.state[key + "_until"] = world.match_elapsed_s + max(0.05, commit_s)
    return car.state[key]


def _idling(car, world, dist, dt) -> bool:
    """Whether this car is pausing this tick.

    Gated on the rate being non-zero, so a profile that does not ask for idling draws nothing.
    """
    rate = car.p["idle_rate_per_s"]
    left = car.state.get("idle_left", 0.0)
    if left > 0.0:
        car.state["idle_left"] = left - dt
        return True
    if rate <= 0.0 or world.phase != "LIVE" or dist < car.p["idle_max_ball_dist"]:
        return False
    if _fires(rate, dt, world.rng):
        car.state["idle_left"] = car.p["idle_duration_s"]
        return True
    return False


def _kickoff_committed(car, world) -> bool:
    """Whether this car goes for the ball at the current kickoff.

    Decided once per kickoff (keyed on `world.kickoff_count`) rather than per tick: a car that
    re-rolled every tick would jitter between charging and retreating for the whole countdown.
    Draws nothing at the default of 1.0, which keeps every existing seed intact.
    """
    prob = car.p["kickoff_commit_prob"]
    if prob >= 1.0:
        return True
    if prob <= 0.0:
        return False
    if car.state.get("kickoff_decided_for") != world.kickoff_count:
        car.state["kickoff_commit"] = world.rng.random() < prob
        car.state["kickoff_decided_for"] = world.kickoff_count
    return car.state["kickoff_commit"]


def _boost_greed(car) -> float:
    """This car's boost appetite right now, as a multiplier on any boost probability.

    The third tic the zoo could not reach, and the only one the zoo made WORSE:
    `boost_when_low` (P(boost key | tank under 25%)) 0.064 against the corpus's 0.280, where
    all_normal already managed 0.118. Sampling `low_boost_threshold` wider made more cars spend
    more of their time under their own threshold, and every branch that fires there -- the pad
    detour, the aerial gate -- hands back `want_boost=False`. Widening a knob range cannot fix
    that, because the conserve-on-empty rule is in the controller, not in the knobs.

    Real bots dump their last drops instead of saving them, so this is a knob and not a
    constant: `low_boost_want_mult` above 1 is a spender, below 1 a hoarder, 1.0 (the default)
    is exactly the old behaviour.
    """
    greed = car.temperament["boost_greed"]
    if car.boost < car.p["low_boost_threshold"]:
        greed *= car.p["low_boost_want_mult"]
    return greed


def _chase_ball(car, world, dt, aggression_mult=1.0):
    """Decide (target_dir, want_speed, want_boost, want_jump) for a ball-playing car.

    Public-by-convention: bespoke ability modules layer themselves on top of this rather than
    reimplementing driving. Kept name-compatible with the old ``policies._chase_ball``.
    """
    ball = world.ball
    to_ball = vsub(tuple(ball.loc), tuple(car.loc))
    dist = vlen(to_ball)

    if _idling(car, world, dist, dt):
        # Stand still: the target is where we already are, at zero speed.
        return (0.0, 0.0, 0.0), 0.0, False, False

    # Does this car contest THIS kickoff? Decided once per kickoff, not per tick, so a car that
    # hangs back does so for the whole kickoff. The real bots commit 3.73 of 4 cars every time,
    # which is why early user actions cannot matter in the ground-truth data; lowering this is how
    # a generated dataset gets kickoffs with 0, 1, 2 or 3 committers instead.
    if world.phase == "KICKOFF" and not _kickoff_committed(car, world):
        return _hold_target(car, world, car.p["kickoff_hold_point"])

    # Is this car engaging with the ball at all? Schedule `ball_interest` to build a player that
    # ignores the ball for the opening N seconds and then plays normally. At the default 1.0 this
    # is a comparison and nothing else -- no rng, no state.
    if not _held_decision(
        car, world, "ball_interest", car.p["ball_interest"], car.p["decision_commit_s"]
    ):
        if (
            car.p["hold_collects_boost"]
            and car.p["pad_detour_enabled"]
            and car.boost < car.p["low_boost_threshold"]
        ):
            px, py = _nearest_pad(car)
            return (px - car.loc[0], py - car.loc[1], 0.0), car.p["support_speed_cap"], False, False
        return _hold_target(car, world, car.p["hold_point"])

    # Team rotation (real-match structure, not fit from data): only the teammate closest to the
    # ball challenges; the others fall back toward a support position between their own goal and
    # the ball. Without this every car stacks under every ball -- the measured phantom-overlap
    # fraction was ~3.5x the real-data baseline purely from crowding. Discipline scales how
    # faithfully a car rotates (low-discipline cars cheat forward more, as in real casual play).
    # `rotation_prob_base`/`_discipline_gain` at 0 disables rotation entirely (pack ball-chasing).
    # The `_closest_of_team` test comes FIRST and the draw only happens if it fails -- the original
    # relied on `and` short-circuiting, so evaluating the draw unconditionally would consume rng on
    # ticks where the old engine consumed none and desynchronise every seed.
    rotating = False
    if not _closest_of_team(car, world):
        rotate_prob = (
            car.p["rotation_prob_discipline_gain"] * car.temperament["discipline"]
            + car.p["rotation_prob_base"]
        )
        commit_s = car.p["rotation_commit_s"]
        if commit_s > 0.0:
            rotating = _held_decision(car, world, "rotate", rotate_prob, commit_s)
        else:
            rotating = world.rng.random() < rotate_prob
    if rotating:
        sx, sy = _support_point(car, world)
        target = (sx - car.loc[0], sy - car.loc[1], 0.0)
        d_sup = math.hypot(target[0], target[1])
        want_speed = min(car.p["support_speed_cap"], max(0.0, d_sup * car.p["support_speed_gain"]))
        # Gated on the knob being non-default, so a profile that leaves it alone draws nothing here
        # and its rng stream is untouched.
        want_boost = False
        rate = car.p["support_boost_rate"]
        if rate > 0.0:
            want_boost = world.rng.random() < rate * _boost_greed(car)
        return target, want_speed, want_boost, False

    if (
        car.p["pad_detour_enabled"]
        and car.boost < car.p["low_boost_threshold"]
        and not _is_closest_to_ball(car, world)
    ):
        px, py = _nearest_pad(car)
        target = (px - car.loc[0], py - car.loc[1], 0.0)
        want_speed = world.profile.sample("car_speed_nonSS", world.rng)
        # A player sprinting to a pad on fumes still uses the fumes. Gated on the rate so the
        # default (0.0, the old hard False) draws nothing.
        want_boost = False
        if car.p["pad_detour_boost_rate"] > 0.0:
            want_boost = world.rng.random() < car.p["pad_detour_boost_rate"] * _boost_greed(car)
        return target, want_speed, want_boost, False

    if ball.loc[2] > car.p["jump_reach_ball_z"] and car.on_ground:
        # ball is out of jump reach: drive to where it will land and be there when it arrives.
        # Wait slightly GOAL-SIDE of the landing point rather than exactly beneath the ball --
        # that's how real players set up, and parking directly under the ball was the last big
        # contributor to phantom-overlap time.
        lx, ly = _landing_xy(world)
        own_goal_y = -FIELD_Y if car.team == 0 else FIELD_Y
        offset = car.p["landing_goal_side_offset"]
        ly += offset if own_goal_y > 0 else -offset
        target = (lx - car.loc[0], ly - car.loc[1], 0.0)
        # ease off near the landing spot instead of orbiting it at full speed
        d_land = math.hypot(target[0], target[1])
        want_speed = min(car.p["landing_speed_cap"], max(0.0, d_land * car.p["landing_speed_gain"]))
        return (
            target,
            want_speed,
            d_land > car.p["landing_boost_min_dist"],
            _timed_jump(car, world),
        )

    lead_s = car.p["chase_lead_s"]
    lead = (ball.vel[0] * lead_s, ball.vel[1] * lead_s, 0.0)
    target = (to_ball[0] + lead[0], to_ball[1] + lead[1], 0.0)
    want_speed = world.profile.sample("car_speed_nonSS", world.rng) * (
        car.p["chase_speed_base"]
        + car.p["chase_speed_aggression_gain"] * car.temperament["aggression"] * aggression_mult
    )
    want_boost = dist > car.p["boost_want_min_dist"] and world.rng.random() < car.p[
        "boost_want_rate"
    ] * _boost_greed(car)
    want_jump = _timed_jump(car, world) or _flip_chain(car, world, dt)
    _tick_whiff(car, world, dist, dt)
    return target, want_speed, want_boost, want_jump


def _flip_chain(car, world, dt) -> bool:
    """Jump in order to flip for speed, with no reference to the ball.

    This is how a real car spends 29% of its time airborne without spending boost: repeated dodges
    carry momentum. Gated on the rate being non-zero so a default profile draws nothing.
    """
    if not car.on_ground or not car.has_flip:
        return False
    if math.hypot(car.vel[0], car.vel[1]) < car.p["flip_chain_min_speed"]:
        return False
    return _fires(car.p["flip_chain_rate_per_s"], dt, world.rng)


def _tick_whiff(car, world, dist, dt):
    """Occasionally throw this car's aim off while it is near the ball, so it drives past instead
    of connecting -- the "clipped it and flew by" look that the bots never produce.

    Expressed as a *rate* per second and converted to a per-tick probability, so the knob means the
    same thing regardless of `dt`. Gated on the rate being non-zero, so a default profile draws
    nothing.
    """
    rate = car.p["whiff_rate_per_s"]
    if rate <= 0.0:
        return
    left = car.state.get("whiff_left", 0.0)
    if left > 0.0:
        car.state["whiff_left"] = left - dt
        if car.state["whiff_left"] <= 0.0:
            car.state["whiff_deg"] = 0.0
        return
    if dist > car.p["whiff_range_uu"]:
        return
    if _fires(rate, dt, world.rng):
        car.state["whiff_left"] = car.p["whiff_duration_s"]
        offset = car.p["whiff_offset_deg"]
        car.state["whiff_deg"] = offset if world.rng.random() < 0.5 else -offset


def _aimed_heading(car, world, target_dir, dt):
    """Heading the car *thinks* it wants: the true bearing plus this car's aiming error.

    Rotating the bearing rather than perturbing the vector keeps the magnitude intact, so aiming
    error can never accidentally change the requested distance. The error is an
    Ornstein-Uhlenbeck walk: white noise resampled per tick would average out over 0.05 s and
    produce jitter, whereas a correlated error persists long enough for the car to commit to a
    wrong line and actually miss -- which is the point.

    Returns None when this car has no aiming error at all, so the caller can skip the whole polar
    reformulation and stay bit-identical to the legacy path. No rng is drawn in that case.
    """
    sigma = car.p["aim_error_deg"]
    bias = car.p["aim_bias_deg"]
    whiff = car.state.get("whiff_deg", 0.0)
    if sigma <= 0.0 and bias == 0.0 and whiff == 0.0:
        return None
    err = car.state.get("aim_err", 0.0)
    if sigma > 0.0:
        tau = max(1e-3, car.p["aim_error_tau_s"])
        a = math.exp(-dt / tau)
        err = a * err + world.rng.gauss(0.0, sigma * math.sqrt(max(0.0, 1.0 - a * a)))
        car.state["aim_err"] = err
    return math.atan2(target_dir[1], target_dir[0]) + math.radians(bias + err + whiff)


def _wants_dodge(car, world, want_jump, dt) -> bool:
    """Whether to spend the flip on a dodge this tick.

    `want_jump` alone cannot decide this: for any behaviour that gets it from `_timed_jump` it is
    always False while airborne (that function returns False off the ground), so the dodge branch
    was unreachable and `normal` produced literally zero dodges against 7.5% of real frames. A
    rate-based decision is independent of the ground jump, and converting rate -> per-tick
    probability keeps the knob dt-independent. At the default rate of 0 nothing is drawn and the
    old `want_jump` behaviour is preserved exactly.
    """
    return want_jump or _fires(car.p["dodge_rate_per_s"], dt, world.rng)


def _steer_intent(car, psi_in, psi_des) -> str | None:
    """Which steering key this car WANTS right now: "A", "D" or nothing.

    The deadzone is what is left of zoo2's `_steer_gate`, because it is still the right answer to
    "is this heading error worth a correction at all". What it no longer does is decide how long
    the correction lasts -- `controls.held` does that, from the corpus's own steering hold lengths.
    """
    err = wrap_pi(psi_des - psi_in)
    if abs(math.degrees(err)) < car.p["steer_deadzone_deg"]:
        return None
    # A is the NEGATIVE signed rotation of the forward axis about world z and D the positive one:
    # the arena is Unreal's left-handed frame. Measured on the recorded corpus, 8.7k steering
    # ticks, and confirmed by the action probe's own `data` mode (steer_sign_A = -1). An earlier
    # fix corrected the same sign in the old recording path; this is that fact, applied as a
    # CONTROL rather than read back out of the motion.
    return "D" if err > 0 else "A"


def _throttle_intent(car, speed_in, want_speed, err_rad: float = 0.0) -> str | None:
    """Which throttle key this car WANTS right now: "W", "S" or nothing.

    The requested speed is still drawn per tick by the caller, but it no longer reaches the
    velocity: it only answers "faster or slower than this". A car inside the deadband asks for
    nothing, which is what a coasting driver does.
    """
    # LIFT OFF WHEN POINTING THE WRONG WAY. `misaligned_speed_frac` used to cut the requested
    # speed inside the velocity step; here it cuts the requested speed the throttle KEY is judged
    # against, which is where a driver's foot actually is. It is also the only thing that
    # decorrelates throttle from turning: without it a W-held second rotated so far that the
    # probe read the throttle response as -202 uu/s while the car's SPEED was rising by +259,
    # against a corpus that reads +337 and +285 on the same two numbers.
    frac = car.p["misaligned_speed_frac"]
    if frac < 1.0:
        want_speed *= 1.0 - (1.0 - frac) * min(1.0, abs(err_rad) / math.pi)
    # `max` of the two, not brake_margin alone: a profile that samples a deadband WIDER than the
    # brake margin -- zoo2 draws the deadband up to 300 uu/s against a margin of 250 -- turned
    # every coast into a brake, because the brake test is checked first and fired inside the band
    # the deadband had just declared not worth correcting.
    band = car.p["speed_deadband_uu_s"]
    if speed_in > want_speed + max(band, car.p["brake_margin_uu_s"]):
        return "S"
    if speed_in > want_speed + band:
        return None  # over the target but not by much: lift off and let friction bleed it
    # AT the target counts as throttle. There is rolling friction now (the coast deceleration), so
    # holding a speed REQUIRES holding the throttle; the old "constant speed is the no-key state"
    # was a property of a sim with no drag at all. Treating the deadband as a no-key band instead
    # put W on 47.5% of frames against the corpus's 66.5%.
    return "W"


def _apply_drive(car, target_dir, want_speed, want_boost, want_jump, world, dt):
    """Turn the intent into HELD KEYS, apply those keys to ``car.vel``, and record them.

    This is the inversion described in `sim/controls.py`. The old version stepped the velocity
    toward a desired velocity vector and then read keys back out of the change it had made; the
    keys were therefore true, but they lasted one controller decision -- one tick -- and the
    corpus's holds last 0.8 s. Here the controller commits to a key, the key moves the car, and
    the key is recorded because it was pressed.

    The integration of position is still ``physics_step``'s job. Ground friction is NOT: it
    belongs to the throttle-off state of this control model, and putting it in ``physics_step``
    would also brake the ball and every behaviour that never drives.
    """
    # Applied here rather than in each target-producing branch, so chase, support, hold and landing
    # all pick pads up on the way with one implementation.
    target_dir = _pad_on_the_way(car, world, target_dir)
    speed_in = math.hypot(car.vel[0], car.vel[1])
    psi_in = math.atan2(car.vel[1], car.vel[0]) if speed_in > 1e-3 else car.yaw

    psi_t = _aimed_heading(car, world, target_dir, dt)
    if psi_t is None:
        psi_t = math.atan2(target_dir[1], target_dir[0]) if vlen(target_dir) > 1e-9 else psi_in
    desired = (math.cos(psi_t), math.sin(psi_t), 0.0)

    # --- the three channels ------------------------------------------------------------------
    # ORDER MATTERS: throttle, then boost, then steering. Steering is decided LAST because it is
    # CONDITIONED on the other two, and that conditioning is the whole of fix (1) below.
    scale = car.p["key_hold_scale"]
    err_deg = abs(math.degrees(wrap_pi(psi_t - psi_in)))

    # THE MARGINALS WERE RIGHT AND THE JOINT WAS NOT. Measured on the corpus's own ego streams,
    # the fraction of frames inside a one-second window that carry a steering key:
    #
    #     window        corpus   v5 (independent channels)
    #     nothing held   50.0%        53.4%
    #     W held         25.0%        60.5%
    #     W + boost       5.9%        59.7%
    #
    # A real throttle second is a STRAIGHT LINE and a boosted one is straighter still; three
    # independent renewal processes cannot know that. The consequence was measured by the action
    # probe: a v5 throttle second gained +276 uu/s of SPEED, against the corpus's +285, and still
    # scored -180 uu/s of FORWARD velocity, because the car had rotated 57 degrees out from under
    # its own starting heading. Two couplings fix it, from opposite ends.
    # A driver who never parks: no requested speed goes under `cruise_floor_uu_s` (v7; the
    # recorded bots stand still on 1.8% of live frames, a car easing onto a support spot on 9%).
    want_speed = max(want_speed, car.p["cruise_floor_uu_s"])
    want_thr = _throttle_intent(car, speed_in, want_speed, wrap_pi(psi_t - psi_in))
    # (a) A car commits to a throttle run when it is POINTED the right way. A misaligned car
    #     simply does not start one, so the hold cannot begin with a corner in front of it --
    #     unless it is nearly stopped: a car turns only while it rolls (`vehicle`), so a parked car
    #     that waited to be aligned would wait forever.
    gated = (
        want_thr == "W" and err_deg > car.p["throttle_commit_align_deg"] and speed_in > STOPPED_UU_S
    )
    if gated:
        want_thr = None
    # Throttle and brake are one physical axis but two very different corpus distributions (mean
    # hold 16.6 frames against 3.7), so the axis draws its ON dwell from whichever the intent
    # asked for. The gap histogram is the throttle one, because throttle is what the axis mostly
    # does: W is down on 66.5% of corpus frames and S on 7.5%.
    #
    # THE BRAKE RELEASES WHEN THE BRAKING IS DONE. Without that the key stayed down on a car that
    # had already stopped -- the probe's one-second brake windows had a mean entry speed of 41
    # uu/s and a speed change of +3, so holding the brake did nothing at all, against -1194 before
    # this whole rework. A one-second brake hold now means a genuinely long deceleration.
    braked_enough = car.state.get("ctl_throttle") == "S" and speed_in <= want_speed
    # A GATED WANT IS NOT A GAP. When the gate above is the only thing holding the throttle off,
    # the driver still wants it and gets on it the moment the car is straight, so the channel
    # re-asks every tick instead of waiting out a drawn gap. Without this the gate cost press rate
    # as well as misalignment: the one-second throttle share fell to 7.3% against the corpus's
    # 37.5%, which is the deliverable it was supposed to protect.
    throttle = controls.held(
        car,
        world,
        "throttle",
        want_thr,
        dt,
        scale,
        on_hist=("brake" if want_thr == "S" else "throttle"),
        # A crawling car that wants throttle does not wait out a drawn gap either: coasting on
        # through it is what parked v6's cars (9% idle against the corpus's 1.8%).
        urgent=gated or (want_thr == "W" and speed_in < STOPPED_UU_S),
        release=(
            braked_enough
            or (car.state.get("ctl_throttle") == "W" and err_deg > car.p["throttle_release_deg"])
        ),
    )

    # BOOST IS AN INPUT, NOT A MODIFIER OF A DRIVE. Before this it existed only as a flag on a
    # drive the car already wanted, so "hold boost, no throttle, no steering" could not be
    # expressed and the probe measured boost-alone at -82 uu/s on zoo2: the only source in which
    # boost SLOWS the car. It is now its own channel with its own thrust term below.
    #
    # The behaviour's `want_boost` is a SITUATIONAL wish, and four of its branches hard-code it to
    # False on a low tank -- the boost-hoarding tic `_boost_greed` documents (P(boost | tank under
    # 25%) 0.064 against the corpus's 0.280). Left alone it made the channel ask "shall I boost?"
    # and hear "no" almost every time: LShiftKey came out at 7.6% of frames against the corpus's
    # 31.9%. A driver also reaches for boost simply because they are accelerating, so that is the
    # second way in. The draw is made every tick and only read at a renewal, which costs rng and
    # nothing else.
    want_b = None
    # An empty tank stops the thrust, not necessarily the finger: the recorded bots keep boost
    # held on an empty tank (`boost_on_empty`), which is half of their low-tank boost use.
    reach = car.boost > 0.0 or car.p["boost_on_empty"]
    boost_gated = reach and err_deg > car.p["boost_commit_align_deg"]
    if reach and not boost_gated:
        # Greed is applied gently. Used at full strength it dominated the press rate -- greed is
        # drawn U(0.2, 0.9), so it alone held boost to 7.7% of frames -- and boost diversity
        # already lives in low_boost_threshold, low_boost_want_mult and boost_want_rate.
        p = car.p["boost_press_prob"] * (0.4 + 0.6 * _boost_greed(car))
        if want_boost or world.rng.random() < p:
            want_b = "boost"
    # Same "a gated want is not a gap" rule as the throttle: the alignment gate must cost
    # misaligned boost holds, not the boost press rate.
    boost_key = controls.held(car, world, "boost", want_b, dt, scale, urgent=boost_gated)
    boosting = boost_key is not None and car.boost > 0.0

    # (b) The other end of the same coupling: while a throttle or boost hold is running, the car
    #     is far less likely to START steering. It can still finish a steering hold it already
    #     began, and a car pointed more than `steer_urgent_deg` off its target is exempt, because
    #     a car that cannot correct at all drives off the pitch and stalls.
    #     THE SUPPRESSION IS CONDITIONAL, NOT GLOBAL. The corpus steers TWICE as much off the
    #     throttle as on it -- 50.0% of frames in a quiet second against 25.0% in a throttle
    #     second -- so a flat cut gets the ratio wrong from the other side: at one setting the
    #     quiet second fell to 25.4% and matched the throttle second, which is just as wrong as
    #     the independence it replaced. The urgency threshold is therefore two-level: a car that
    #     is NOT on the throttle reaches for the wheel at a much smaller error.
    on_power = boosting or throttle == "W"
    urgent_deg = car.p["steer_urgent_deg"] if on_power else car.p["steer_urgent_free_deg"]
    want_steer = _steer_intent(car, psi_in, psi_t)
    if want_steer is not None and err_deg <= urgent_deg:
        mult = 1.0
        if boosting:
            mult = car.p["steer_while_boost_mult"]
        elif throttle == "W":
            mult = car.p["steer_while_throttle_mult"]
        if mult < 1.0 and world.rng.random() >= mult:
            want_steer = None
    urgent = err_deg > urgent_deg
    steer = controls.held(
        car,
        world,
        "steer",
        want_steer,
        dt,
        scale,
        urgent=urgent,
        release=err_deg < car.p["steer_release_deg"],
    )

    # --- the keys become motion (sim/vehicle.py: the measured car) ------------------------------
    # HOW FAR THE WHEEL IS TURNED, NOT JUST WHETHER IT IS. Lock scales with the heading error and
    # saturates at `steer_full_lock_deg`, so small corrections are small and hard corners hard.
    lock = 0.0
    if steer is not None:
        err = wrap_pi(psi_t - psi_in)
        lock = min(1.0, abs(err) / math.radians(car.p["steer_full_lock_deg"]))
        # A HELD KEY DOES NOT MEAN A TURNING CAR: once on line the car stops rotating while the key
        # stays down, which is how the corpus pairs a 21% steering press rate with a median turn
        # rate of 28 deg/s. The cap is expressed as a fraction of this tick's full-lock turn.
        full = math.radians(_turn_rate_deg_s(car, world, speed_in)) * dt
        if not car.on_ground:
            full *= car.p["air_turn_mult"]
        if full > 0:
            lock = min(lock, abs(err) / full)
    psi, _psi_rate = vehicle.drive(
        car,
        world,
        throttle=throttle,
        steer=steer,
        steer_frac=lock,
        boosting=boosting,
        dt=dt,
        max_turn_deg_s=_turn_cap(car, speed_in),
    )
    speed = math.hypot(car.vel[0], car.vel[1])

    # Air roll, unchanged: physics integrates it and Q/E are recorded from the same value.
    if car.on_ground:
        car.state["air_roll_dir"] = 0
    else:
        err = wrap_pi(psi_t - psi_in)
        car.state["air_roll_dir"] = (
            (1 if err > 0 else -1) if abs(err) > math.radians(AIR_ROLL_ANGLE_DEG) else 0
        )

    # --- jump and dodge ----------------------------------------------------------------------
    jump_fired = False
    if want_jump and car.on_ground and not car.has_jumped:
        jump_fired = True
        vehicle.jump(car, world)
    elif (
        _wants_dodge(car, world, want_jump, dt)
        and car.has_jumped
        and car.has_flip
        and not car.on_ground
        and car.jump_time > car.p["dodge_min_jump_time_s"]
    ):
        jump_fired = True
        vehicle.dodge(car, world, math.atan2(desired[1], desired[0]))

    # --- the record is the press set, not an estimate of it ----------------------------------
    turn_rate_deg_s = abs(math.degrees(wrap_pi(psi - psi_in))) / dt
    record_keys(
        car,
        throttle=throttle,
        steer=steer,
        boosting=boost_key is not None,  # the key, pressed; the thrust needs fuel as well
        jumped=jump_fired,
        airborne=not car.on_ground,
        air_roll_dir=car.state.get("air_roll_dir", 0),
        turn_rate_deg_s=turn_rate_deg_s,
        speed=speed,
        dt=dt,
        world=world,
    )
    # jump_time/dodge_time bookkeeping intentionally NOT here: physics_step owns it, so
    # behaviours that never call _apply_drive (aerial, hover, bespoke modules) stay correct.


def _turn_cap(car, speed: float) -> float | None:
    """This driver's own cap on the turn rate (`turn_rate_curve`, deg/s by speed), or None: a car
    turns at most as fast as the measured car can (`vehicle.turn_limit_deg_s`), and a profile that
    sets the knob turns at most that fast as well."""
    curve = car.p["turn_rate_curve"]
    return vehicle.curve_at(curve, speed) if curve else None


def _turn_rate_deg_s(car, world, speed: float) -> float:
    """Full-lock yaw rate of this car at this ground speed, in deg/s: the car's limit, under the
    driver's own cap."""
    rate = vehicle.turn_limit_deg_s(world.profile, speed)
    cap = _turn_cap(car, speed)
    return rate if cap is None else min(rate, cap)


# --- aerials ---------------------------------------------------------------------------------
# Not fit from data (aerials are common in real play regardless of what a short clip happens to
# show -- OBSERVATIONS.md #8 flagged this as a known gap rather than leaving it silently missing).
# Every number is a knob; see the `aerial` group of the param spec.


def _predict_intercept(world, lookahead):
    """Where the ball will be if left alone -- ballistic (gravity-only) extrapolation, using the
    same fitted gravity constant the ball itself steps with."""
    b = world.ball
    g = gravity(world.profile)
    return (
        b.loc[0] + b.vel[0] * lookahead,
        b.loc[1] + b.vel[1] * lookahead,
        max(92.0, b.loc[2] + b.vel[2] * lookahead + 0.5 * g * lookahead**2),
    )


def _try_aerial(car, world, dt):
    """Sustained boosted flight toward a predicted airborne-ball intercept point -- holds boost
    while airborne for real 3D thrust, not just a one-off jump impulse. Returns True if this tick
    was spent flying (caller should skip normal ground driving)."""
    ex = car.extra
    launched = False
    if not ex.get("is_aerial", False):
        ball = world.ball
        dist = vlen(vsub(tuple(ball.loc), tuple(car.loc)))
        if not (
            car.p["aerial_enabled"]
            and car.on_ground
            and ball.loc[2] > car.p["aerial_min_ball_z"]
            and dist < car.p["aerial_max_range"]
            and car.boost > car.p["aerial_min_boost"]
        ):
            return False
        # more aggressive cars commit to aerials more readily; this is a design knob, not a
        # measured probability -- the data can't tell us how often real players go for aerials
        if world.rng.random() >= car.p["aerial_entry_rate"] * car.temperament["aggression"]:
            return False
        ex["is_aerial"] = True
        launched = True
        car.has_jumped = True
        car.vel[2] = car.p["aerial_launch_vz"]
        car.on_ground = False

    # end-condition FIRST: applying even one tick of thrust after the car has already landed
    # writes +vz onto a grounded car, which (before world.py derived on_ground from position)
    # caused permanent gravity-free levitation with the ball balanced on the roof.
    dist_now = vlen(vsub(tuple(world.ball.loc), tuple(car.loc)))
    if (
        car.on_ground
        or car.boost <= 0
        or dist_now < car.p["aerial_abort_dist"]
        or world.ball.loc[2] < car.p["aerial_abort_ball_z"]
    ):
        ex["is_aerial"] = False
        return False  # fall through to normal ground driving this tick

    target = _predict_intercept(world, car.p["aerial_lookahead_s"])
    thrust_dir = vnorm(vsub(target, tuple(car.loc)))
    speed_in = vlen(tuple(car.vel))
    psi_in = (
        math.atan2(car.vel[1], car.vel[0]) if math.hypot(car.vel[0], car.vel[1]) > 1e-3 else car.yaw
    )
    thrust = world.profile.const("car_boost_accel_uu_s2") * dt
    car.vel[0] += thrust_dir[0] * thrust
    car.vel[1] += thrust_dir[1] * thrust
    car.vel[2] += thrust_dir[2] * thrust
    car.boost = max(0.0, car.boost - world.profile.const("car_boost_drain_per_s") * dt)
    # This path bypasses _apply_drive, and used to record NOTHING: a whole boosted aerial with an
    # empty key set every tick -- the one uncaused effect the action module exists to forbid. The
    # thrust is boost, the launch is a jump, and the nose steers, so all three are recorded from
    # the applied physics like any other tick. Speed is measured in 3D: an aerial accelerates
    # vertically, and a horizontal-only reading would call the climb a brake. No air roll: the
    # aerial thrusts nose-first, so the input is cleared for physics_step and record alike.
    car.state["air_roll_dir"] = 0
    speed_now = math.hypot(car.vel[0], car.vel[1])
    heading_now = math.atan2(car.vel[1], car.vel[0]) if speed_now > 1e-3 else car.yaw
    record_action(
        car,
        dpsi_rad=wrap_pi(heading_now - psi_in),
        accel_uu_s2=(vlen(tuple(car.vel)) - speed_in) / dt,
        speed=speed_now,
        dt=dt,
        boosting=True,
        jumped=launched,
        airborne=True,
        air_roll_dir=0,
        rng=world.rng,
    )
    return True


@register("normal")
def normal_ball_chase(car, world, dt):
    """Baseline: everyone plays the ball, speed/boost drawn from the fitted profile. Goes airborne
    for a real boosted aerial when the ball is up and reachable, instead of only ever driving.

    Note the split: perception reads through `view_for` (so `reaction_delay_ticks` makes this car
    chase where the ball *was*), while `_apply_drive` writes through the LIVE world, because it
    mutates `car.boost` and draws from `world.rng`. The rule for any new behaviour is: **read
    through the view, write through `car` and the live `world`.**
    """
    view = world.view_for(car)
    if _try_aerial(car, view, dt):
        return
    target, spd, boost, jump = _chase_ball(car, view, dt)
    _apply_drive(car, target, spd, boost, jump, world, dt)


@register("chaotic")
def chaotic(car, world, dt):
    """Smoothed random-walk heading -- unpredictable but still under the same acceleration caps,
    so it reads as an erratic in-game agent, not corrupted data."""
    st = car.extra.setdefault("_chaos_angle", world.rng.uniform(0, 2 * math.pi))
    jitter = car.p["chaos_turn_jitter_rad"]
    st += world.rng.uniform(-jitter, jitter)
    car.extra["_chaos_angle"] = st
    target = (math.cos(st), math.sin(st), 0.0)
    spd = world.rng.uniform(car.p["chaos_speed_lo"], car.p["chaos_speed_hi"])
    boost = world.rng.random() < car.p["chaos_boost_prob"]
    jump = world.rng.random() < car.p["chaos_jump_prob"]
    _apply_drive(car, target, spd, boost, jump, world, dt)


@register("derby")
def derby_attack_nearest(car, world, dt):
    """Ignores the ball; chases and rams the nearest living opponent. Needs boost to ever reach
    supersonic (required for a demolition, see match.py), so a drained car detours to a pad
    first -- without this it burns out after the opening charge and can never demolish again."""
    if car.boost < car.p["low_boost_threshold"]:
        px, py = _nearest_pad(car)
        target = (px - car.loc[0], py - car.loc[1], 0.0)
        _apply_drive(
            car,
            target,
            world.rng.uniform(car.p["derby_speed_lo"], car.p["derby_speed_hi"]),
            False,
            False,
            world,
            dt,
        )
        return
    opps = [o for o in world.cars if o.team != car.team and not o.demolished]
    if not opps:
        return
    tgt = min(opps, key=lambda o: vlen(vsub(tuple(o.loc), tuple(car.loc))))
    to_t = vsub(tuple(tgt.loc), tuple(car.loc))
    dist = vlen(to_t)
    spd = world.rng.uniform(car.p["derby_speed_lo"], car.p["derby_speed_hi"])
    # keep boosting all the way through impact -- cutting boost on approach means arriving at
    # sub-supersonic speed right when a demolition needs supersonic, which was silently
    # neutering this entire mode (see OBSERVATIONS.md #7)
    boost = True
    jump = dist < car.p["derby_jump_dist"] and world.rng.random() < car.p["derby_jump_prob"]
    _apply_drive(car, to_t, spd, boost, jump, world, dt)
