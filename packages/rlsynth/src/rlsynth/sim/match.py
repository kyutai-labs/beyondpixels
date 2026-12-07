"""Match-scale state machine (kickoff -> live -> goal pause -> kickoff -> ... -> overtime -> new
match -> ...), ball/car collisions, boost pads, and per-car temperament sampling.

None of this is fit from data -- OBSERVATIONS.md #4 shows a single 4s clip can never contain a
full goal-to-kickoff cycle, so the timings here (celebration length, kickoff countdown) are Rocket
League domain knowledge, not measurements. What WAS measured (gravity, restitution, speed/boost
distributions) comes from the fitted `Profile` and is threaded through untouched.
"""

from __future__ import annotations

import copy
import math

from ..schema.arena import PADS, pads_near
from .world import (
    BALL_RADIUS,
    CAR_Z,
    FIELD_Y,
    Ball,
    Car,
    World,
    ball_drag,
    ball_restitution,
    gravity,
    vlen,
    vnorm,
    vsub,
)

#: The tick length these contact thresholds were tuned at. They are "swept volume" radii: a car at
#: supersonic covers ~115 uu per 0.05 s tick, so the extra margin above the physical radius exists
#: to stop two closing cars tunnelling past each other between frames. At a different fps that
#: margin has to scale, or a 10 fps run tunnels and a 60 fps run over-triggers.
DT_REF = 0.05
#: (physical radius, swept margin at DT_REF)
CONTACT_BALL = (BALL_RADIUS, 90.0)
CONTACT_DEMO = (105.0, 115.0)
DEMO_FRONT_COS = 0.82
HIT_Z_SCALE = 0.35


#: What a frozen kickoff puts back after the behaviour ran: the car's whole physical state.
FROZEN_BODY = ("loc", "vel", "yaw", "pitch", "roll", "boost", "on_ground", "has_jumped",
               "has_double_jumped", "has_flip", "is_dodging", "jump_time", "dodge_time")  # fmt: skip


def contact_radius(base_and_margin, dt: float) -> float:
    """Physical radius plus a swept margin that scales with the tick length."""
    base, margin = base_and_margin
    return base + margin * (dt / DT_REF)


#: How long the cars sit frozen at a kickoff before they are released (engine v7). The game counts
#: down 3 s, but a recording cuts the goal replay, which covers most of it: on 7,385 kickoffs of
#: 1,000 recorded matches the first car has moved 100 uu a median 1.55 s after the reset, and a
#: released car needs 0.35 s for those 100 uu. v6 had no freeze.
KICKOFF_FREEZE_S = 1.2
#: A kickoff ends at the first touch; this only stops a kickoff nobody contests from stalling the
#: match. v6 ended every kickoff after 3 s, before most cars could reach the ball.
KICKOFF_TIMEOUT_S = 10.0
#: Every tank is reset to this at a kickoff (the game's 33%; the recordings' median on kickoff
#: frames is 0.333, 40 matches).
KICKOFF_BOOST = 0.333
GOAL_CELEBRATION_S = 3.5  # observed freeze extends past every 4s clip (OBSERVATIONS.md #4);
#                               this specific duration is a design choice, not a measurement

#: Rocket League's five kickoff spots for blue: two diagonals, two off-centre, one back-centre.
#: Each kickoff a team gets two distinct spots at random and orange the point mirror of blue's
#: (engine v7: the recordings use all five, diagonal / off-centre / back 42 / 39 / 19% of cars,
#: 1,000 matches; v6 used the diagonals only).
KICKOFF_SPOTS = [(-2048.0, -2560.0), (2048.0, -2560.0), (-256.0, -3840.0), (256.0, -3840.0),
                 (0.0, -4608.0)]  # fmt: skip
#: The 2v2 diagonals, the first kickoff of `kickoff_spawns(4)`.
KICKOFF_SPAWNS_2V2 = {
    0: [(-2048.0, -2560.0), (2048.0, -2560.0)],  # blue kickoff spots
    1: [(-2048.0, 2560.0), (2048.0, 2560.0)],  # orange kickoff spots
}


def kickoff_spawns(n_cars: int) -> dict[int, list[tuple[float, float]]]:
    """Kickoff positions for a roster of `n_cars`, split evenly between the two teams: the measured
    2v2 spots, and otherwise the same corridor spread evenly in x at the same |y|."""
    if n_cars < 2 or n_cars % 2:
        raise ValueError(f"n_cars must be an even number >= 2, got {n_cars}")
    per_team = n_cars // 2
    if per_team == 2:
        return {0: list(KICKOFF_SPAWNS_2V2[0]), 1: list(KICKOFF_SPAWNS_2V2[1])}
    if per_team == 1:
        xs = [0.0]
    else:
        xs = [-2048.0 + 4096.0 * i / (per_team - 1) for i in range(per_team)]
    return {0: [(x, -2560.0) for x in xs], 1: [(x, 2560.0) for x in xs]}


def sample_temperament(rng):
    """A car's fixed-for-the-session personality: how eagerly it challenges, how much it boosts,
    how disciplined its positioning/rotation is. Not fit from data (this is about multi-minute
    strategy, which 4s clips can't show either) -- a deliberate design knob."""
    return {
        "aggression": rng.uniform(0.3, 1.0),
        "boost_greed": rng.uniform(0.2, 0.9),
        "discipline": rng.uniform(0.2, 1.0),
    }


def make_match(
    profile, behaviors_by_slot, rng, end_on_overtime: bool = True, assign: str = "shuffle"
):
    """A fresh match: one car per `SlotSpec` in `behaviors_by_slot` (an even number of them).

    `end_on_overtime` (default True): a match tied at full time ends and a fresh one starts,
    rather than going to sudden death, so a tied match cannot dominate a long run. With False the
    world plays proper sudden death and the next goal ends the match.
    """
    behaviors_by_slot = list(behaviors_by_slot)
    n_cars = len(behaviors_by_slot)
    spawns = kickoff_spawns(n_cars)
    cars = []
    slots = [(t, s) for t in (0, 1) for s in spawns[t]]
    if assign == "shuffle":
        rng.shuffle(slots)
    elif assign != "by_team":
        raise ValueError(f"assign must be 'shuffle' or 'by_team', got {assign!r}")
    # `by_team` keeps roster order: entries 0..n/2-1 are team 0, the rest team 1. That is what makes
    # a game profile like [normal, normal, aggressive, aggressive] mean "two normals AGAINST two
    # aggressives" rather than a random scatter. It skips the shuffle, so it consumes one fewer rng
    # draw than `shuffle` and shares no seeds with it.
    local_idx = rng.randrange(n_cars)
    for i, (team, spawn) in enumerate(slots):
        c = Car(player_id=1000 + i, team=team, is_local=(i == local_idx), spawn=spawn, rng=rng)
        c.temperament = sample_temperament(rng)
        spec = behaviors_by_slot[i]
        c.temperament.update(spec.temperament or {})
        c.behavior = spec.behavior
        c.slot_spec = spec  # rollover rebuilds Cars; params re-resolve from this
        # Params are resolved per car: a profile with a `sample` block is a distribution, so two
        # cars sharing a profile must draw independently. Profiles without one consume no rng.
        c.profile_params = spec.resolve(rng)
        c.p = c.profile_params.static
        cars.append(c)
    ball = Ball(rng)
    w = World(profile, cars, ball, rng)
    w.kickoff_spawns = spawns
    w.end_on_overtime = end_on_overtime
    w.assign = assign  # rollover must rebuild with the same team assignment
    # One history buffer sized for the slowest-reacting car, rather than one per car.
    w.max_delay = max((int(c.p.get("reaction_delay_ticks", 0)) for c in cars), default=0)
    for c in cars:
        c.state["spawned_at_s"] = 0.0
        # This car's constant jump-timing bias: a player who is always slightly early or late.
        # Drawn only when the knob is non-zero, so default profiles consume no rng here.
        jitter = c.p.get("jump_lead_jitter_s", 0.0)
        if jitter:
            c.state["jump_lead_bias"] = rng.uniform(-jitter, jitter)
    _reset_kickoff(w)
    return w


def _draw_spawns(w: World) -> dict[int, list[tuple[float, float]]]:
    """This kickoff's spots: for 2v2, two of the five for blue and their mirror for orange."""
    spawns = getattr(w, "kickoff_spawns", None) or kickoff_spawns(len(w.cars))
    if len(w.cars) != 4:
        return spawns
    blue = w.rng.sample(KICKOFF_SPOTS, 2)
    return {0: blue, 1: [(-x, -y) for x, y in blue]}


def _reset_kickoff(w: World):
    w.ball.loc = [0.0, 0.0, BALL_RADIUS]
    w.ball.vel = [0.0, 0.0, 0.0]
    w.ball.reset_spin()  # a placed ball has no spin; carrying the old rotation over is a teleport
    w.phase, w.phase_timer, w.freeze_left = "KICKOFF", KICKOFF_TIMEOUT_S, KICKOFF_FREEZE_S
    spawns = _draw_spawns(w)
    idx = {0: 0, 1: 0}
    for c in w.cars:
        spots = spawns[c.team]
        spot = spots[idx[c.team] % len(spots)]
        idx[c.team] += 1
        c.loc = [spot[0], spot[1], CAR_Z]
        c.vel = [0.0, 0.0, 0.0]
        c.yaw = math.atan2(-spot[1], -spot[0])  # facing the ball
        c.boost = KICKOFF_BOOST
        c.demolished, c.demo_timer = False, 0.0
        c.on_ground = True
        # on_wall belongs with on_ground: a car sitting on a wall when the goal went in kept
        # on_wall=True through the reset while on_ground flipped to True, which the schema rejects
        # (nothing is on the ground and on a wall at once). Same class of bug as the timers below.
        c.on_wall = False
        c.has_jumped = c.has_double_jumped = c.is_dodging = False
        # The timers must be cleared with the flags they belong to. Clearing only the flags left
        # respawned cars with jump_time > 0 while has_jumped was false -- a causality violation
        # the real data never shows, present in 1.4% of generated car-frames before the schema's
        # invariants surfaced it. See OBSERVATIONS.md #16.
        c.jump_time = c.dodge_time = 0.0
        c.has_flip = True
        # The reset is a teleport for attitude too: level the car and mark the finite-difference
        # angular velocity invalid for one tick, or the yaw snap across the teleport serialises as
        # a spin no car ever performed.
        c.roll = 0.0
        c._prev_att = None
        c.ang_vel = [0.0, 0.0, 0.0]
        c.state.pop("air_roll_dir", None)
        c.state.pop("yaw_rate", None)


def _ball_car_collisions(w: World, dt: float):
    """Proper impulse collision: reflect the ball's velocity RELATIVE TO THE CAR off the contact
    normal (car treated as effectively infinite mass, which for a 30:1-ish mass ratio it nearly
    is). Replaces the first-pass model that overwrote ball velocity with `normal * kick` plus a
    FLAT +250uu/s upward term on every touch -- that upward term made any cluster of cars juggle
    the ball vertically forever. With a reflection model, a car driving into a grounded ball
    pushes it FORWARD along its own motion; pop-ups only happen when geometry actually points up.
    e (restitution car<->ball) ~0.7 from RL feel; direction comes from geometry, nothing is
    injected upward for free."""
    for c in w.cars:
        if c.demolished:
            continue
        d = vsub(tuple(w.ball.loc), tuple(c.loc))
        dist = vlen(d)
        if dist < contact_radius(CONTACT_BALL, dt):
            n = vnorm(d)
            rel = (w.ball.vel[0] - c.vel[0], w.ball.vel[1] - c.vel[1], w.ball.vel[2] - c.vel[2])
            vn = rel[0] * n[0] + rel[1] * n[1] + rel[2] * n[2]
            if vn < 0:  # only if actually closing -- prevents re-kicking while overlapped
                e = 0.7
                j = -(1 + e) * vn
                # The game's hit direction flattens the contact normal's vertical part (x0.35): a
                # centre-to-centre normal launched v6's touches at a median 26 deg against the
                # recordings' 14 deg (RocketSim 13; physics_table.py on paper/measure).
                h = vnorm((n[0], n[1], HIT_Z_SCALE * n[2]))
                w.ball.vel[0] += j * h[0]
                w.ball.vel[1] += j * h[1]
                w.ball.vel[2] += j * h[2]
                # The rub across the contact spins the ball: how a hit was struck (glancing vs
                # square) is what decides the spin, using the PRE-impulse relative velocity --
                # after the impulse the normal component is gone and every hit would look square.
                w.ball.touch_spin(n, rel)
            if n[2] > 0.85:
                # ball resting on the roof: sphere-on-sphere contact is an UNSTABLE equilibrium
                # -- without this, the reflection model lets the ball balance on a car forever
                # while the car chases its own roof-ball (measured 19.6s dribble-locks). Slide
                # it off backward relative to the car's motion (what acceleration does in real
                # RL), or along the contact offset when the car is basically stationary.
                hx, hy = -c.vel[0], -c.vel[1]
                hl = math.hypot(hx, hy)
                if hl < 50:
                    hx, hy, hl = d[0], d[1], math.hypot(d[0], d[1])
                if hl > 1e-6:
                    w.ball.vel[0] += hx / hl * 800 * dt
                    w.ball.vel[1] += hy / hl * 800 * dt
            # de-penetrate so the same contact doesn't fire every tick while touching
            push = BALL_RADIUS + 91 - dist
            w.ball.loc[0] += n[0] * push
            w.ball.loc[1] += n[1] * push
            w.ball.loc[2] += n[2] * push
            if w.phase == "LIVE":
                w.last_toucher = c.player_id


def _car_car_demolitions(w: World):
    """Real RL demolition mechanics (from game knowledge, NOT fit from data -- the sample had 0
    demolitions in 624k car-frames, too sparse to calibrate a rate from at all; see
    OBSERVATIONS.md #1/#7). A hit only demolishes if the attacker is genuinely supersonic AND is
    actually driving INTO the victim, not just incidentally nearby.

    Distance threshold is wider than car size alone would suggest: at supersonic (~2300uu/s) a
    car covers ~115uu per 0.05s tick, so two cars closing head-on cover ~230uu/tick combined --
    a naive car-radius-sized threshold lets them tunnel past each other between frames. 220 is
    chosen to catch that closing-speed case."""
    for a in w.cars:
        for b in w.cars:
            if a is b or a.team == b.team or a.demolished or b.demolished:
                continue
            if not a.p.get("demolition_enabled", True):
                continue
            d = vlen(vsub(tuple(a.loc), tuple(b.loc)))
            if d >= contact_radius(CONTACT_DEMO, w.dt) or not a.supersonic:
                continue
            closing_dir = vnorm(vsub(tuple(b.loc), tuple(a.loc)))
            heading = vnorm(tuple(a.vel))
            # Front-on: the victim within the attacker's bumper, +-35 deg for a car 118 uu long and
            # 84 wide (cos 0.82; v6 used 0.7, +-46 deg, and never fired: it was switched off).
            if closing_dir[0] * heading[0] + closing_dir[1] * heading[1] > DEMO_FRONT_COS:
                b.demolished = True
                b.demo_timer = 3.0
                b.attacker = a.player_id  # sticky -- never reset to -1 (OBSERVATIONS.md #2)


def _boost_pads(w: World):
    """Boost pickups from all 34 pads, with per-pad amounts and respawn delays.

    Respawn matters as much as the layout: without it a car parked on a pad refills every tick, so
    adding the 28 small pads would turn the boost economy into a fountain instead of fixing it.
    """
    for c in w.cars:
        if c.demolished or c.boost > 0.98:
            continue
        for i in pads_near(c.loc[0], c.loc[1]):
            if w.pad_ready_at[i] > w.match_elapsed_s:
                continue
            px, py, radius, amount, respawn = PADS[i]
            if (c.loc[0] - px) ** 2 + (c.loc[1] - py) ** 2 < radius * radius:
                c.boost = min(1.0, c.boost + amount)
                w.pad_ready_at[i] = w.match_elapsed_s + respawn
                break


def _check_goal(w: World):
    """A goal is the whole ball over the line (v7: the ball's centre past FIELD_Y + its radius;
    v6 scored the centre reaching the line, which the wall clamp no longer allows)."""
    bx, by = w.ball.loc[0], w.ball.loc[1]
    line = FIELD_Y + BALL_RADIUS
    if abs(bx) < 893 and by <= -line:
        w.score[1] += 1
        return True
    if abs(bx) < 893 and by >= line:
        w.score[0] += 1
        return True
    return False


def _respawn_point(car):
    return (-1000 if car.team == 0 else 1000, -4000 if car.team == 0 else 4000)


def step(w: World, dt: float):
    # Schedule clocks, advanced before any behaviour reads them. `match_elapsed_s` is the
    # monotonic age of this match; the recursive `step` call in the KICKOFF branch below would
    # double-count it, so that call is made after this and guarded by `_clocks_ticked`.
    if not w.__dict__.pop("_clocks_ticked", False):
        w.match_elapsed_s += dt
        w.since_kickoff_s += dt
        w.push_history()
    if w.phase == "KICKOFF" and w.freeze_left > 0:
        # The countdown: nothing moves, but the drivers already hold their keys (the recorded
        # bots hold W on 95% and boost on 76% of frozen frames). The behaviour runs, so its keys
        # are recorded, and the car is put back exactly where it was.
        w.freeze_left -= dt
        for c in w.cars:
            if c.behavior:
                body = {k: copy.copy(getattr(c, k)) for k in FROZEN_BODY}
                c.p = c.profile_params.tick(c, w)
                c.behavior(c, w, dt)
                for k, v in body.items():
                    setattr(c, k, v)
        return
    if w.phase == "KICKOFF":
        # Real Rocket League ends kickoff the INSTANT someone touches the ball, not on a flat
        # timer. Any car within striking distance ends kickoff immediately and the very same tick
        # runs live physics, so the touch that ends kickoff is also the touch that moves the ball
        # -- no dead frame in between.
        w.phase_timer -= dt
        touched = any(
            vlen(vsub(tuple(w.ball.loc), tuple(c.loc))) < contact_radius(CONTACT_BALL, dt)
            for c in w.cars
        )
        if touched or w.phase_timer <= 0:
            w.phase = "LIVE"
            w.since_kickoff_s = 0.0  # this kickoff is over; the "since kickoff" clock restarts
            w.kickoff_count += 1
            w._clocks_ticked = True  # the replay below is the SAME tick, not a new one
            step(w, dt)  # replay this tick under LIVE rules so the touch actually registers now
            return
        for c in w.cars:
            if c.behavior:
                c.p = c.profile_params.tick(c, w)
                c.behavior(c, w, dt)
            c.physics_step(dt, w.profile, respawn_point=(c.loc[0], c.loc[1]))
        return

    if w.phase == "GOAL_PAUSE":
        # The ball and the clock freeze; the CARS DO NOT (in the corpus the ball moves 0.00
        # uu/tick across the frozen clock while cars move 16-106, OBSERVATIONS.md #15), and an
        # ability's multi-tick state keeps ticking. The freeze is a snapshot/restore, so a
        # behaviour that writes `world.ball.vel` still cannot move a frozen ball.
        w.phase_timer -= dt
        frozen = w.ball.snapshot()
        for c in w.cars:
            if c.behavior:
                c.p = c.profile_params.tick(c, w)
                c.behavior(c, w, dt)
            c.physics_step(dt, w.profile, respawn_point=_respawn_point(c))
        w.ball.restore(frozen)
        if w.phase_timer <= 0:
            if not w.is_overtime:
                w.time_remaining = max(0.0, w.time_remaining)
            _reset_kickoff(w)
        return

    # LIVE
    if not w.is_overtime:
        w.time_remaining = max(0.0, w.time_remaining - dt)
    for c in w.cars:
        if c.behavior:
            c.p = c.profile_params.tick(c, w)
            c.behavior(c, w, dt)
        c.physics_step(dt, w.profile, respawn_point=_respawn_point(c))
    w.ball.step(dt, gravity(w.profile), ball_restitution(w.profile), drag=ball_drag(w.profile))
    _ball_car_collisions(w, dt)
    _car_car_demolitions(w)
    _boost_pads(w)

    if _check_goal(w):
        if w.is_overtime:
            # Sudden death: the goal that ends overtime ends the match. Without this the
            # overtime branch below could never fire again (it is gated on `not is_overtime`),
            # so a tied match ran in overtime forever, scoring goals that decided nothing.
            _roll_new_match(w)
            return
        w.phase = "GOAL_PAUSE"
        w.phase_timer = GOAL_CELEBRATION_S
        return

    if w.time_remaining <= 0 and not w.is_overtime:
        if w.score[0] != w.score[1] or w.end_on_overtime:
            # Decided at full time, or tied but this world does not play overtime: roll straight
            # into a fresh match so the stream never ends.
            _roll_new_match(w)
        else:
            w.is_overtime = True  # sudden death: next goal wins, clock stops counting down


def _roll_new_match(w: World):
    """Replace the world in place with a fresh match, keeping the same roster.

    Every `Car` is rebuilt, so profiles and per-car sampled params are re-resolved from each
    car's `slot_spec` -- see `make_match`.
    """
    fresh = make_match(
        w.profile,
        [c.slot_spec for c in w.cars],
        w.rng,
        end_on_overtime=w.end_on_overtime,
        assign=getattr(w, "assign", "shuffle"),
    )
    w.__dict__.update(fresh.__dict__)


def frame_json(w: World):
    return {
        # `phase` (KICKOFF/LIVE/GOAL_PAUSE) is exposed directly because the engine already knows
        # it exactly -- a viewer would otherwise have to *infer* it from motion (a smoothing-like
        # guess), which is exactly what an accurate-as-possible visualization should avoid.
        "game": {
            "time_remaining": round(w.time_remaining, 2),
            "score_blue": w.score[0],
            "score_orange": w.score[1],
            "is_overtime": w.is_overtime,
            "phase": w.phase,
        },
        "ball": w.ball.to_json(),
        "cars": [c.to_json() for c in w.cars],
    }
