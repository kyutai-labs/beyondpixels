"""The engine substrate: World/Ball/Car state + one physics tick.

Everything behavioural (how a car decides to move, a new ability) lives outside this file as a
*behaviour*, a callable ``(car, world, dt) -> None`` (``rlsynth.sim.behaviors``). The substrate
holds the full state, applies the fitted `Profile`'s physics each tick, and lets behaviours read and
mutate anything before the integration runs.
"""

from __future__ import annotations

import math
from collections import deque, namedtuple

from ..game_profile.model import default_params
from ..schema.arena import PADS

DT = 0.05
FIELD_X, FIELD_Y, FIELD_Z = 4096.0, 5120.0, 2044.0
#: The goal recess behind each back wall. Rocket League's standard net: 1,786 uu wide, 880 uu deep,
#: 642 uu tall. A car inside the mouth may pass the goal line, which is how the recorded corpus
#: reaches +-5,983 uu in y while this sim stopped dead at +-5,120.
GOAL_HALF_X, GOAL_DEPTH, GOAL_Z = 893.0, 880.0, 642.0
#: The ball rests at z = 92.75 in the recordings (v6 used 92.0; engine v7).
BALL_RADIUS, CAR_Z = 92.75, 17.01
#: Share of the ball's horizontal speed kept through a floor bounce: 0.798 measured on recorded
#: bounces, 0.791 in RocketSim (scripts/rocketsim_validation/physics_table.py). v6 kept 0.98.
FLOOR_TANGENTIAL_KEEP = 0.80
#: Below this |vz| a ball on the floor is rolling, not bouncing.
ROLLING_VZ = 50.0
DODGE_MAX = 1.25
#: Angular-velocity caps, in rad/s. Real RL clamps the ball at 6 and a car's tumble tops out
#: around 5.5; anything above these is a teleport artefact, not motion, so it is clamped rather
#: than emitted. The car cap also bounds the spike from zeroing roll on landing.
BALL_ANG_MAX = 6.0
CAR_ANG_MAX = 5.5
#: Air-roll rate while the (behaviour-decided) roll input is held -- see `Car.physics_step`.
#: ~RL's free air-roll rate. The roll DECAYS at the same order once released, and snaps to 0 on
#: the ground: wheels level a car instantly at this fidelity.
AIR_ROLL_RATE = 4.5
#: Ball spin model knobs. Bounce/touch coefficients are fractions of the rolling-consistent spin
#: (|v_t|/r) transferred per event; the decay is slow enough that spin visibly persists in flight.
BALL_SPIN_BOUNCE_FRAC = 0.4
BALL_SPIN_TOUCH_FRAC = 0.25
BALL_SPIN_AIR_DECAY_PER_S = 0.03
BALL_SPIN_ROLL_RATE_PER_S = 4.0


def vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vscale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def vlen(a):
    return math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)


def vnorm(a):
    n = vlen(a)
    return (0.0, 0.0, 0.0) if n < 1e-6 else vscale(a, 1.0 / n)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def quat_mul(a, b):
    return {
        "w": a["w"] * b["w"] - a["x"] * b["x"] - a["y"] * b["y"] - a["z"] * b["z"],
        "x": a["w"] * b["x"] + a["x"] * b["w"] + a["y"] * b["z"] - a["z"] * b["y"],
        "y": a["w"] * b["y"] - a["x"] * b["z"] + a["y"] * b["w"] + a["z"] * b["x"],
        "z": a["w"] * b["z"] + a["x"] * b["y"] - a["y"] * b["x"] + a["z"] * b["w"],
    }


def quat_from_yaw_pitch(yaw, pitch, roll=0.0):
    """Z-Y-X intrinsic rotation. Yaw/pitch make aerial cars visibly pitch nose-up/down; roll is
    what air-rolling actually does, so Q/E presses have a visible consequence in the state."""
    qz = {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2), "w": math.cos(yaw / 2)}
    qy = {"x": 0.0, "y": math.sin(pitch / 2), "z": 0.0, "w": math.cos(pitch / 2)}
    q = quat_mul(qz, qy)
    if roll:
        qx = {"x": math.sin(roll / 2), "y": 0.0, "z": 0.0, "w": math.cos(roll / 2)}
        q = quat_mul(q, qx)
    return q


def wrap_pi(a: float) -> float:
    """Wrap an angle difference into (-pi, pi], so a yaw crossing +/-pi reads as a small turn."""
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---- profile access ---------------------------------------------------------


def gravity(profile) -> float:
    """Ball gravity in uu/s^2 (negative)."""
    return profile.const("gravity_uu_s2")


def ball_drag(profile) -> float:
    """Fractional ball-velocity decay per second (negative). OBSERVATIONS.md #9: a plain ballistic
    model with drag=0 drifts tens of uu off within a second even with no bounces involved."""
    return profile.const("ball_drag_per_s")


def ball_restitution(profile) -> float:
    """Ball<->surface restitution (v7: the measured 0.600 of floor and walls alike; v6 used the
    mean of a bounce histogram contaminated by spin and touches, 0.58)."""
    return profile.const("ball_restitution")


class Ball:
    def __init__(self, rng):
        self.loc = [0.0, 0.0, BALL_RADIUS]
        self.vel = [0.0, 0.0, 0.0]
        self.ang = [0.0, 0.0, 0.0]
        self.rot = {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}

    def step(self, dt, gravity, restitution, drag=0.0):
        """`drag`: fractional velocity decay per second (see OBSERVATIONS.md #9 -- found missing
        entirely by forward-simulating real free-flight windows and comparing to what actually
        happened). Pulled from the profile, not a hardcoded default, so it is always explicit at
        the call site whether real drag is being applied."""
        self.vel[2] += gravity * dt
        for i in range(3):
            self.vel[i] *= 1.0 + drag * dt
        for i in range(3):
            self.loc[i] += self.vel[i] * dt
        # Spin is imparted where friction actually acts: at each surface contact, from the
        # PRE-bounce velocity (the rub happens on the way in). Walls are what give the ball z-spin
        # -- a horizontal scrape along a side wall twists it about the vertical -- which is why
        # `_surface_spin` runs for every surface, not just the floor. Before this, ang was
        # overwritten from velocity each tick: ang.z was identically zero for a whole dataset and
        # rotation carried no history, so a world model could learn nothing from either.
        if self.loc[2] <= BALL_RADIUS and self.vel[2] < 0:
            self._surface_spin((0.0, 0.0, 1.0))
            self.loc[2] = BALL_RADIUS
            # A bounce keeps FLOOR_TANGENTIAL_KEEP of the horizontal speed; a ball rolling on the
            # floor (gravity pulls vz under 0 every tick) keeps v6's 0.98 per tick.
            keep = FLOOR_TANGENTIAL_KEEP if self.vel[2] < -ROLLING_VZ else 0.98
            self.vel[2] = -self.vel[2] * restitution
            self.vel[0] *= keep
            self.vel[1] *= keep
        # Walls and ceiling stop the ball's SURFACE, not its centre (v6 let the centre reach the
        # wall: every wall and ceiling bounce came ~92 uu late; recorded centres stop at 4,003.9 /
        # 1,953.1). Inside the goal mouth the ball goes on into the net, 880 uu deep.
        top = FIELD_Z - BALL_RADIUS
        if self.loc[2] >= top and self.vel[2] > 0:
            self._surface_spin((0.0, 0.0, -1.0))
            self.loc[2] = top
            self.vel[2] = -self.vel[2] * restitution
        side = FIELD_X - BALL_RADIUS
        if abs(self.loc[0]) >= side:
            self._surface_spin((-math.copysign(1.0, self.loc[0]), 0.0, 0.0))
            self.loc[0] = math.copysign(side, self.loc[0])
            self.vel[0] *= -restitution
        mouth = abs(self.loc[0]) < GOAL_HALF_X - BALL_RADIUS and self.loc[2] < GOAL_Z - BALL_RADIUS
        back = FIELD_Y + (GOAL_DEPTH if mouth else 0.0) - BALL_RADIUS
        if abs(self.loc[1]) >= back:
            self._surface_spin((0.0, -math.copysign(1.0, self.loc[1]), 0.0))
            self.loc[1] = math.copysign(back, self.loc[1])
            self.vel[1] *= -restitution
        if self.loc[2] <= BALL_RADIUS + 1.0 and abs(self.vel[2]) < ROLLING_VZ:
            # Resting/rolling on the floor: friction relaxes spin toward rolling without slipping
            # (omega = v_t / r, axis horizontal and perpendicular to travel) and bleeds off z-spin,
            # which has nothing to grip against once the ball rolls.
            k = min(1.0, BALL_SPIN_ROLL_RATE_PER_S * dt)
            self.ang[0] += (self.vel[1] / BALL_RADIUS - self.ang[0]) * k
            self.ang[1] += (-self.vel[0] / BALL_RADIUS - self.ang[1]) * k
            self.ang[2] *= max(0.0, 1.0 - 2.0 * dt)
        else:
            decay = max(0.0, 1.0 - BALL_SPIN_AIR_DECAY_PER_S * dt)
            for i in range(3):
                self.ang[i] *= decay
        self._clamp_spin()
        self._integrate_rot(dt)

    def _surface_spin(self, n):
        """Friction at a bounce: transfer a fraction of the rolling-consistent spin, (v_t x n)/r,
        where v_t is the tangential part of the incoming velocity and n the surface normal
        (pointing into the field). For the floor this is classic back/topspin; for a wall the
        cross product has a z component, which is where sidespin comes from."""
        vn = self.vel[0] * n[0] + self.vel[1] * n[1] + self.vel[2] * n[2]
        vt = (self.vel[0] - vn * n[0], self.vel[1] - vn * n[1], self.vel[2] - vn * n[2])
        c = BALL_SPIN_BOUNCE_FRAC / BALL_RADIUS
        self.ang[0] += c * (vt[1] * n[2] - vt[2] * n[1])
        self.ang[1] += c * (vt[2] * n[0] - vt[0] * n[2])
        self.ang[2] += c * (vt[0] * n[1] - vt[1] * n[0])

    def touch_spin(self, n, rel_vel):
        """Spin from a car touch: the ball rubs along the car with relative velocity `rel_vel`
        across contact normal `n` (car -> ball). Called by match._ball_car_collisions -- the one
        source of spin that is not a wall or the floor, and the one that makes ang respond to how
        a hit was struck rather than only to where the ball flies."""
        c = BALL_SPIN_TOUCH_FRAC / BALL_RADIUS
        self.ang[0] += c * (n[1] * rel_vel[2] - n[2] * rel_vel[1])
        self.ang[1] += c * (n[2] * rel_vel[0] - n[0] * rel_vel[2])
        self.ang[2] += c * (n[0] * rel_vel[1] - n[1] * rel_vel[0])
        self._clamp_spin()

    def _clamp_spin(self):
        s = vlen(tuple(self.ang))
        if s > BALL_ANG_MAX:
            for i in range(3):
                self.ang[i] *= BALL_ANG_MAX / s

    def _integrate_rot(self, dt):
        """q <- dq(omega*dt) * q, renormalized: the orientation actually turns with the spin, so
        `rotation` carries history instead of sitting at identity forever."""
        w = vlen(tuple(self.ang))
        if w < 1e-8:
            return
        half = 0.5 * w * dt
        s = math.sin(half) / w
        dq = {"w": math.cos(half), "x": self.ang[0] * s, "y": self.ang[1] * s, "z": self.ang[2] * s}
        q = quat_mul(dq, self.rot)
        n = math.sqrt(q["w"] ** 2 + q["x"] ** 2 + q["y"] ** 2 + q["z"] ** 2)
        self.rot = {k: v / n for k, v in q.items()}

    def reset_spin(self):
        """Kickoff placement: a freshly placed ball has no spin and no accumulated orientation."""
        self.ang = [0.0, 0.0, 0.0]
        self.rot = {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}

    def snapshot(self):
        """Full dynamic state, for freezing the ball across the goal celebration."""
        return (list(self.loc), list(self.vel), list(self.ang), dict(self.rot))

    def restore(self, snap):
        loc, vel, ang, rot = snap
        self.loc = list(loc)
        self.vel = list(vel)
        self.ang = list(ang)
        self.rot = dict(rot)

    def to_json(self):
        return {
            "location": {"x": self.loc[0], "y": self.loc[1], "z": self.loc[2]},
            "velocity": {"x": self.vel[0], "y": self.vel[1], "z": self.vel[2]},
            "rotation": self.rot,
            "angular_velocity": {"x": self.ang[0], "y": self.ang[1], "z": self.ang[2]},
        }


class Car:
    """Deliberately just a dict-like bag of fields (`extra`) beyond the base schema, so a new
    behaviour can attach whatever new state it needs (e.g. `is_using_magnet`) without touching
    this class, the schema, or the writer."""

    def __init__(self, player_id, team, is_local, spawn, rng):
        self.player_id = player_id
        self.team = team
        self.is_local = is_local
        self.loc = [spawn[0], spawn[1], CAR_Z]
        self.vel = [0.0, 0.0, 0.0]
        self.yaw = math.pi / 2 if team == 0 else -math.pi / 2
        self.pitch = 0.0
        self.roll = 0.0
        # Attitude one tick ago, for the angular velocity emitted in to_json. None marks "just
        # teleported" (spawn, kickoff reset, demolition respawn): the first tick after a teleport
        # emits zero rather than the multi-hundred-rad/s spike a finite difference across it implies.
        self._prev_att = None
        self.ang_vel = [0.0, 0.0, 0.0]
        self.boost = rng.uniform(0.3, 1.0)
        self.on_ground = True
        self.supersonic = False
        self.demolished = False
        self.demo_timer = 0.0
        self.has_jumped = False
        self.has_double_jumped = False
        self.has_flip = True
        self.is_dodging = False
        self.jump_time = 0.0
        self.dodge_time = 0.0
        self.on_wall = False
        # sticky, per OBSERVATIONS.md #2 -- behaviours should NOT reset this to -1 themselves
        self.attacker = -1
        self.temperament = {}  # per-car sampled traits, set once at spawn by match.py
        self.behavior = None  # callable(car, world, dt)
        self.extra = {}  # free-form bag for new-action fields (e.g. magnet)
        # Behaviour knobs. `profile_params` is resolved once at spawn; `p` is this tick's flat
        # snapshot, refreshed by match.py right before the behaviour runs, so a behaviour can read
        # car.p["knob"] unconditionally. Defaults here so a Car built outside make_match still has
        # every knob rather than raising KeyError deep inside a behaviour.
        self.profile_params = None
        self.p = default_params()
        self.slot_spec = None  # rebuilt cars (match rollover) re-resolve from this
        # Internal per-car scratch: aim-error walk, decision timers, commitment flags. Unlike
        # `extra` this is NOT serialised into the output frames -- it is machinery, not state a
        # consumer of the dataset should see.
        self.state = {}

    def speed(self):
        return vlen(tuple(self.vel))

    def physics_step(self, dt, profile, respawn_point):
        """Integrate one tick. The car falls under the world's gravity (the ball's, fitted), rises
        with a held jump for `car_jump_hold_s`, and is capped at `max_speed_uu_s`."""
        if self.demolished:
            self.demo_timer -= dt
            self.vel = [0.0, 0.0, 0.0]
            self.ang_vel = [0.0, 0.0, 0.0]
            if self.demo_timer <= 0:
                self.demolished = False
                self.loc = [respawn_point[0], respawn_point[1], CAR_Z]
                self.roll = 0.0
                self._prev_att = None  # respawn is a teleport: no angular velocity across it
            return
        if not self.on_ground:
            self.vel[2] += gravity(profile) * dt
            if (
                self.has_jumped
                and not self.is_dodging
                and self.jump_time < profile.const("car_jump_hold_s")
            ):
                self.vel[2] += profile.const("car_jump_hold_accel_uu_s2") * dt
        for i in range(3):
            self.loc[i] += self.vel[i] * dt
        if self.loc[2] <= CAR_Z:
            self.loc[2] = CAR_Z
            self.vel[2] = 0.0
            self.on_ground = True
            self.on_wall = False
            if self.has_jumped and self.jump_time > 0.1:
                self.has_jumped = self.has_double_jumped = self.is_dodging = False
                self.has_flip = True
                self.jump_time = self.dodge_time = 0.0
        else:
            # on_ground is DERIVED from position, never trusted stale: a behaviour writing +vz on
            # a grounded car (e.g. one tick of aerial thrust after landing) used to leave
            # on_ground=True while z rose -- and since gravity is gated on this flag, the car
            # levitated at constant velocity forever, with the ball balancing on its roof.
            self.on_ground = False
            self.on_wall = abs(self.loc[0]) > FIELD_X - 40 or abs(self.loc[1]) > FIELD_Y - 40
        # jump/dodge timers live HERE (not in any behaviour helper) so every behaviour path --
        # including ones that skip _apply_drive entirely, like aerials/hover -- keeps them
        # ticking; a jump_time frozen at 0 used to block the landing reset above forever.
        if self.has_jumped and not self.on_ground:
            self.jump_time += dt
        if self.is_dodging:
            self.dodge_time += dt
            if self.dodge_time >= 0.5:
                self.is_dodging = False
        # Wall response. Clamping the position alone left the velocity pointing into the wall, so a
        # car that arrived at one stayed pinned against it, and because yaw is derived from velocity
        # it kept facing into the wall too, until the behaviour's target swung far enough round. It
        # read as cars bumping into walls, for up to 1.8 s at a time.
        #
        # Killing the normal component and keeping the tangential one makes the car slide along the
        # wall instead. It does not bounce, unlike the ball: a car scrapes along a wall, and there
        # is no wall-driving model here to hand it off to.
        # The goal mouth is part of the play volume. Cars reach +-5,983 uu in the recorded corpus
        # against this sim's +-5,120, because a car that scores or defends drives INTO the net and
        # the back wall is 880 uu behind the goal line. Clamping at FIELD_Y put 27 of 133 state
        # columns outside rlsynth's range for no reason other than a missing recess.
        #
        # v7: the slide keeps the car's speed. Killing only the normal component stopped a car that
        # met a wall head-on dead, and one whose target lay past the wall (a ball against it) then
        # pushed into it at 0 uu/s for seconds: 4% of all live frames idle, where a real car would
        # have driven up the wall.
        in_goal = abs(self.loc[0]) < GOAL_HALF_X and self.loc[2] < GOAL_Z
        for axis, bound in ((0, FIELD_X), (1, FIELD_Y + (GOAL_DEPTH if in_goal else 0.0))):
            if abs(self.loc[axis]) > bound:
                side = math.copysign(1.0, self.loc[axis])
                self.loc[axis] = side * bound
                if self.vel[axis] * side > 0:
                    other = 1 - axis
                    speed = math.hypot(self.vel[0], self.vel[1])
                    self.vel[axis] = 0.0
                    along = self.vel[other] or -self.loc[other] or 1.0  # head-on: toward the middle
                    self.vel[other] = math.copysign(speed, along)
        speed = self.speed()
        cap = profile.const("max_speed_uu_s")
        if speed > cap:
            self.vel = [v * cap / speed for v in self.vel]
            speed = cap
        self.supersonic = speed >= profile.const("supersonic_threshold_uu_s")
        if speed > 1e-3:
            self.yaw = math.atan2(self.vel[1], self.vel[0])
        if self.on_ground:
            self.pitch = 0.0
        else:
            horiz = math.hypot(self.vel[0], self.vel[1])
            if horiz > 1e-3 or abs(self.vel[2]) > 1e-3:
                self.pitch = math.atan2(self.vel[2], horiz)  # nose up climbing, down falling
        # Roll: integrated HERE, in physics, from the behaviour layer's air-roll input -- so a
        # recorded Q/E press and a rolling car are the same fact, not two estimates of it. On the
        # ground the wheels level the car instantly; airborne with no input it settles back upright.
        air_roll = self.state.get("air_roll_dir", 0)
        if self.on_ground:
            self.roll = 0.0
        elif air_roll:
            self.roll = wrap_pi(self.roll + air_roll * AIR_ROLL_RATE * dt)
        else:
            self.roll -= self.roll * min(1.0, 6.0 * dt)
        # Angular velocity from the attitude change this tick: omega = yaw_rate*z_hat
        # + pitch_rate*(R_z(yaw) y_hat) + roll_rate*(body x axis). Emitted per-axis-clamped: the
        # residual spikes (yaw snapping with velocity at low speed, roll zeroing on landing) are
        # attitude corrections, not motion the ball or an opponent ever saw.
        if self._prev_att is None:
            self.ang_vel = [0.0, 0.0, 0.0]
        else:
            yr = wrap_pi(self.yaw - self._prev_att[0]) / dt
            pr = (self.pitch - self._prev_att[1]) / dt
            rr = wrap_pi(self.roll - self._prev_att[2]) / dt
            cy, sy = math.cos(self.yaw), math.sin(self.yaw)
            cp, sp = math.cos(self.pitch), math.sin(self.pitch)
            self.ang_vel = [
                clamp(-sy * pr + cy * cp * rr, -CAR_ANG_MAX, CAR_ANG_MAX),
                clamp(cy * pr + sy * cp * rr, -CAR_ANG_MAX, CAR_ANG_MAX),
                clamp(yr - sp * rr, -CAR_ANG_MAX, CAR_ANG_MAX),
            ]
        self._prev_att = (self.yaw, self.pitch, self.roll)

    def to_json(self):
        base = {
            "player_id": self.player_id,
            "team": self.team,
            "is_local": self.is_local,
            "location": {"x": self.loc[0], "y": self.loc[1], "z": self.loc[2]},
            "velocity": {"x": self.vel[0], "y": self.vel[1], "z": self.vel[2]},
            "rotation": quat_from_yaw_pitch(self.yaw, self.pitch, self.roll),
            "angular_velocity": {"x": self.ang_vel[0], "y": self.ang_vel[1], "z": self.ang_vel[2]},
            "boost_amount": self.boost,
            "is_on_ground": self.on_ground,
            "is_supersonic": self.supersonic,
            "is_demolished": self.demolished,
            "has_jumped": self.has_jumped,
            "has_double_jumped": self.has_double_jumped,
            "has_flip": self.has_flip,
            "is_dodging": self.is_dodging,
            "jump_time": self.jump_time,
            "dodge_time": self.dodge_time,
            "max_dodge_time": DODGE_MAX,
            "is_on_wall": self.on_wall,
            "attacker_player_id": self.attacker,
        }
        # `extra` is the whole new-ability mechanism: anything a behaviour parks there is written
        # to the output JSON with no schema edit anywhere. Do not "clean" this.
        base.update(self.extra)
        return base


#: A frozen, cheap view of one tick, for reaction delay. Tuples of floats: immutable, so a reader
#: cannot corrupt history, and no copying is needed on read.
Snap = namedtuple("Snap", "ball_loc ball_vel cars")
CarSnap = namedtuple("CarSnap", "player_id team demolished loc vel on_ground boost")


class _SnapBall:
    """The ball as it was N ticks ago. Only `.loc`/`.vel` are exposed: those are what behaviours
    read through a delayed view, and anything else would be a silent lie about a stale value."""

    __slots__ = ("loc", "vel")

    def __init__(self, loc, vel):
        self.loc = loc
        self.vel = vel


class DelayedView:
    """`world` as a car perceived it `delay` ticks ago -- except for the car itself.

    The observing car's own entry is the LIVE object, deliberately. Reaction delay models "I
    noticed the ball late", not "I do not know whether I am airborne". Feeding a stale
    `on_ground`/`boost`/`jump_time` back into `_timed_jump` and `_try_aerial` would fire them on a
    car that has already landed, which is exactly the levitation/jump-spam bug class that
    `world.py` deriving `on_ground` from position exists to prevent.

    Everything not about perception (profile, rng, phase, clocks, score) delegates to the live
    world, so a behaviour reading through a view still steps the same simulation.
    """

    __slots__ = ("_w", "ball", "cars")

    def __init__(self, world, snap: Snap, observer):
        self._w = world
        self.ball = _SnapBall(snap.ball_loc, snap.ball_vel)
        live = {c.player_id: c for c in world.cars}
        self.cars = tuple(
            live[s.player_id] if s.player_id == observer.player_id else s for s in snap.cars
        )

    def __getattr__(self, name):
        return getattr(self._w, name)


class World:
    """Everything a behaviour hook needs: full mutable state + the fitted Profile + an rng."""

    def __init__(self, profile, cars, ball, rng):
        self.profile = profile
        self.cars = cars
        self.ball = ball
        self.rng = rng
        self.tick = 0
        self.phase = "KICKOFF"  # KICKOFF | LIVE | GOAL_PAUSE
        self.phase_timer = 0.0
        self.freeze_left = 0.0  # the kickoff countdown still to run, in s (cars frozen)
        self.score = {0: 0, 1: 0}
        self.time_remaining = 300.0
        self.is_overtime = False
        # Clocks that schedules read (see game_profile.model.CLOCKS). `match_elapsed_s` counts up
        # from the start of THIS match, so it survives the clock stopping in overtime and is reset
        # by the rollover that builds a fresh World. `since_kickoff_s` is zeroed at every
        # KICKOFF->LIVE transition, which is what "hold back for N seconds after each kickoff"
        # needs -- `match_elapsed_s` would only work for the opening kickoff.
        #: Tick length. Contact thresholds scale with it, so it must be the dt actually stepped.
        self.dt = DT
        self.match_elapsed_s = 0.0
        #: Wall-clock (match time) at which each pad becomes collectable again.
        self.pad_ready_at = [0.0] * len(PADS)
        self.since_kickoff_s = 0.0
        self.kickoff_count = 0
        # Reaction delay. `max_delay` is derived from the roster in `make_match`; at 0 (every
        # profile's default) no history is kept, nothing is pushed, and `view_for` returns the live
        # world by identity -- so the feature costs literally nothing when unused.
        self.max_delay = 0
        self.history: deque | None = None
        self._view_cache: dict = {}
        # A match tied at full time ends and a fresh one starts, instead of playing sudden death.
        # `make_match` sets this from its argument; defaulted here so a directly-built World still
        # terminates its matches. See `match.step`.
        self.end_on_overtime = True
        self.last_toucher = None

    def push_history(self) -> None:
        """Record this tick, if any car needs a delayed view. Called once per tick by `match.step`
        before any behaviour runs, so `history[-1]` is always "the world as it is right now"."""
        if not self.max_delay:
            return
        if self.history is None:
            self.history = deque(maxlen=self.max_delay + 1)
        self.history.append(
            Snap(
                ball_loc=tuple(self.ball.loc),
                ball_vel=tuple(self.ball.vel),
                cars=tuple(
                    CarSnap(
                        c.player_id,
                        c.team,
                        c.demolished,
                        tuple(c.loc),
                        tuple(c.vel),
                        c.on_ground,
                        c.boost,
                    )
                    for c in self.cars
                ),
            )
        )
        self._view_cache.clear()

    def view_for(self, car):
        """The world as `car` perceives it: itself live, everything else `reaction_delay_ticks` old.

        Returns `self` when the car has no delay, so the overwhelmingly common case is one dict
        lookup and an integer test. Views are memoised per (delay, observer) within a tick, so four
        cars sharing a delay build at most four small objects and the ball snapshot is shared.
        """
        delay = car.p.get("reaction_delay_ticks", 0)
        if not delay or not self.history:
            return self
        key = (delay, car.player_id)
        view = self._view_cache.get(key)
        if view is None:
            # During the opening ticks there is less history than the delay asks for; the oldest
            # available frame is the honest answer (a player who just spawned has seen nothing
            # older than the spawn).
            snap = self.history[max(0, len(self.history) - 1 - int(delay))]
            view = DelayedView(self, snap, car)
            self._view_cache[key] = view
        return view
