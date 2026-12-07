"""Drive a car FROM a key stream: rlsynth as a world model ``(s_t, a_t) -> s_{t+1}``.

rlsynth was built as a *generator*: a behaviour decides what the car does and the keys are a record
of it. Since v6 the record is the press set the drive committed to (`sim/controls.py`), but the
*decision* is still the behaviour's -- nothing in the engine takes an externally given key set and
says what the car does with it. This module is that missing direction, so the engine can be pushed
through the same evaluation as a learned transition model (`scripts/eval_rlsynth_as_wm.py`,
paper App. G.4). It is a *decoder*, and writing it is a modelling choice, not a measurement:

* The recorded keys are **binary**. "A is held" does not say how far the wheel is turned, so a
  held steering key turns at ``steer_gain`` x the car's measured turn limit (`sim/vehicle.py`);
  a held W or S accelerates or brakes at ``throttle_gain`` x the measured response. Both default
  to 1.0 (keyboard bots steer at full lock); `--calibrate` in the eval fits them on the **train**
  split, so the engine gets its best shot before it is scored on test.
* Everything else is `sim/vehicle.py`, the same keys-to-motion code the policies drive with:
  the coast deceleration with no key held, boost thrust and drain, `air_turn_mult` /
  `air_accel_mult`, the cornering scrub, the speed caps, the jump, the dodge along the current
  heading. The substrate (`physics_step`) is untouched, so a key-driven car obeys the identical
  physics a policy-driven one does.
* Signs are pinned to the recording convention (`actions.record`, `builtin._steer_intent`): D is a
  *positive* change of ``atan2(vy, vx)`` and A a negative one (the arena frame is Unreal's,
  left-handed). That is the convention of the v6 data and of the recorded corpus (measured: A turns
  the ego car -3.5 deg/frame). A shard recorded with the opposite convention (older shards,
  recorded before the sign fix) is handled by a negative `steer_gain`, which the calibration grid includes.

Keys with no physics behind them in this engine are ignored rather than faked: `LControlKey`
(powerslide -- recorded as a consequence of a sharp turn, there is no handbrake in the substrate),
the two ability keys (`MagnetKey`, `HoverKey`: their effect lives in the `magnet` / `hover`
behaviours, which a replayed car does not run, and the corpus never presses them), and every
UI/mouse key. W/S in the air are pitch in the real game; this engine derives pitch from velocity,
so off the ground they only feed v6's reduced air acceleration, as in the drive.
"""

from __future__ import annotations

from .. import vehicle
from ..actions import BOOST_KEY, JUMP_KEY
from . import register

#: The keys this decoder acts on; everything else in the vocabulary is ignored (module docstring).
DRIVING_KEYS: tuple[str, ...] = ("W", "A", "S", "D", "Q", "E", JUMP_KEY, BOOST_KEY)


def set_keys(car, keys) -> None:
    """Install the key set this car is to be driven with on the next tick."""
    car.state["replay_keys"] = frozenset(keys)


def set_gains(car, steer_gain: float = 1.0, throttle_gain: float = 1.0) -> None:
    """The decoder's two magnitudes for this car (see the module docstring)."""
    car.state["replay_steer_gain"] = float(steer_gain)
    car.state["replay_throttle_gain"] = float(throttle_gain)


@register("replay_keys")
def replay_keys(car, world, dt) -> None:
    """Apply `car.state["replay_keys"]` to the car, under the profile's own physics knobs."""
    keys = car.state.get("replay_keys") or frozenset()
    if car.demolished:
        return
    steer_gain = car.state.get("replay_steer_gain", 1.0)
    throttle_gain = car.state.get("replay_throttle_gain", 1.0)

    w, s = "W" in keys, "S" in keys
    throttle = "W" if w and not s else "S" if s and not w else None
    left, right = "A" in keys, "D" in keys
    steer = "D" if right and not left else "A" if left and not right else None
    boosting = BOOST_KEY in keys and car.boost > 0.0
    # A negative steer gain is a mirrored steering convention: swap the key.
    if steer is not None and steer_gain < 0:
        steer = "A" if steer == "D" else "D"
    psi, _ = vehicle.drive(car, world, throttle=throttle, steer=steer, steer_frac=abs(steer_gain),
                           boosting=boosting, dt=dt, throttle_gain=throttle_gain)  # fmt: skip
    on_ground = car.on_ground

    # --- air roll, straight through: the record writes Q for air_roll_dir > 0 and E for < 0 ----
    q, e = "Q" in keys, "E" in keys
    car.state["air_roll_dir"] = 0 if on_ground or q == e else (1 if q else -1)

    # --- jump / dodge, on the rising edge of the jump key: a player HOLDS jump, so a held key
    # must not re-fire every tick.
    held = JUMP_KEY in keys
    rising = held and not car.state.get("replay_jump_held", False)
    car.state["replay_jump_held"] = held
    if rising:
        if car.on_ground and not car.has_jumped:
            vehicle.jump(car, world)
        elif (
            car.has_jumped
            and car.has_flip
            and not car.on_ground
            and car.jump_time > car.p["dodge_min_jump_time_s"]
        ):
            vehicle.dodge(car, world, psi)

    # The action of this tick IS the key set it was handed: this behaviour consumes actions.
    car.action = sorted(k for k in keys if k in DRIVING_KEYS)
