"""Synthetic action streams, in exactly the action space of the real dataset.

The world model is action-conditioned ("a_t applied at frame t leads to frame t+1"), so every
perspective needs an action stream in the 19-key vocabulary the recordings use
(`packages/training/config/actions/rocket_league_v2.yaml`), and the stream must be the CAUSE of
the motion. The ground/air drive records the keys it committed to (`record_keys`, see
`sim/controls.py`); the paths that move a car directly (aerial thrust) read keys off the realized
motion instead (`record`).

On-disk facts that shape this file:

* The loader (`physical_world_model.dataset._parse_actions`) reads **only** the `keys` list; the
  mouse-button booleans are mirrored from it so a record is internally consistent.
* Mouse deltas stay zero: in ball-cam Rocket League the mouse aims the camera, which the state
  does not carry, so inventing mouse motion would fabricate an input with no effect.
"""

from __future__ import annotations

import json
import math

from . import controls

#: The 19 keys of `rocket_league_v2`, in that file's order, with what each one does in game.
KEYS: tuple[str, ...] = (
    "W",  # throttle / forward (ground), pitch down (air)
    "A",  # steer left (ground), yaw left (air)
    "S",  # reverse / brake (ground), pitch up (air)
    "D",  # steer right (ground), yaw right (air)
    "Q",  # air roll left
    "E",  # air roll right
    "Space",  # ball cam toggle
    "LShiftKey",  # powerslide (handbrake)
    "LControlKey",  # no default RL binding
    "LButton",  # boost
    "RButton",  # jump
    "Tab",  # scoreboard (hold)
    "XButton2",  # camera swivel
    "MButton",  # rear view
    "Back",  # no default binding
    "D1",  # quick chat 1
    "XButton1",  # camera swivel
    "C",  # no default binding
    "D2",  # quick chat 2
)

#: The bots' keyboard bindings, inferred from the corpus's press rates (`role_multi_260605`, 28k
#: frames): the bots never touch a mouse, so boost and jump are not LButton/RButton but the
#: keyboard keys held on ~29% and ~11% of frames; powerslide sits on the remaining modifier.
BOOST_KEY = "LShiftKey"
JUMP_KEY = "Space"
POWERSLIDE_KEY = "LControlKey"

#: Keys invented for the abilities, which real Rocket League has no input for.
#:
#: Without them an ability's effect (a hovering car, a ball bending toward a car) would have no
#: cause in the input. The names follow the corpus's `*Key` convention but name no real keyboard
#: key, so the real export can never contain them. `rocket_league_v3_abilities` declares them;
#: under `rocket_league_v2` a loader drops them.
ABILITY_KEYS: dict[str, str] = {
    "magnet": "MagnetKey",
    "hover": "HoverKey",
}


def press_ability(car, ability: str) -> None:
    """Add an ability's key to whatever this tick has already recorded.

    Additive on purpose: a magnet pull happens WHILE driving, so the throttle and steering keys
    `_apply_drive` wrote are still true and the ability key joins them. Call it after the drive,
    or on a tick that has no drive at all, as `hover` does.
    """
    key = ABILITY_KEYS.get(ability)
    if key is None:
        return
    keys = list(getattr(car, "action", None) or [])
    if key not in keys:
        keys.append(key)
    car.action = keys


# `record` maps REALIZED motion onto key presses (heading change, longitudinal acceleration). It
# only observes the simulation: no threshold here can change a trajectory.
#: Heading change below this rate is integration residue, not steering (real turns run 30-190 deg/s).
STEER_RATE_MIN_DEG_S = 10.0
#: Longitudinal acceleration below this is holding speed, which in this sim needs no key: with no
#: rolling drag, "no throttle" coasts at constant velocity, so constant speed IS the no-key state.
ACCEL_MIN_UU_S2 = 40.0
#: Powerslide accompanies genuinely sharp turning at speed; the corpus's turn-rate p99 is 188 deg/s.
#: Lower thresholds fire on ordinary cornering under the key-driven drive (LControlKey on 23.9% of
#: frames against the corpus's 14.8%).
POWERSLIDE_RATE_DEG_S = 125.0
POWERSLIDE_MIN_SPEED = 1150.0


def record(
    car,
    *,
    dpsi_rad: float,
    accel_uu_s2: float,
    speed: float,
    dt: float,
    boosting: bool,
    jumped: bool,
    airborne: bool,
    air_roll_dir: int,
    rng,
) -> None:
    """Write this tick's keys onto `car.action`, derived from what the tick DID.

    `dpsi_rad` is the realized heading change and `accel_uu_s2` the realized longitudinal
    acceleration, both measured by the caller across the velocity update it just applied;
    `air_roll_dir` is the roll input physics is integrating this tick (+1 rolls left / Q,
    -1 right / E, 0 none). Because every one of these describes motion that actually happened,
    a key press and its physical consequence can no longer disagree.
    """
    keys: list[str] = []
    turn_rate_deg_s = math.degrees(abs(dpsi_rad)) / dt

    if accel_uu_s2 > ACCEL_MIN_UU_S2:
        keys.append("W")
    elif accel_uu_s2 < -ACCEL_MIN_UU_S2:
        keys.append("S")  # braking: the tick genuinely shed speed

    if turn_rate_deg_s > STEER_RATE_MIN_DEG_S:
        # A steers LEFT, and a driver's left is *decreasing* atan2(vy, vx): the arena frame is
        # left-handed (Unreal's, z up). Measured on the recorded corpus (role_multi_260605, 8.7k
        # steering ticks): while A is held the ego car turns -3.54 deg/frame on average, negative
        # in 94% of frames, and D gives +3.04. The action-following metric is contrastive and so
        # sign-agnostic: it cannot catch this sign being swapped.
        keys.append("D" if dpsi_rad > 0 else "A")
        if turn_rate_deg_s > POWERSLIDE_RATE_DEG_S and speed > POWERSLIDE_MIN_SPEED:
            keys.append(POWERSLIDE_KEY)

    if boosting:
        keys.append(BOOST_KEY)
    # The same jump-hold distribution the key-driven drive uses.
    if controls.jump_hold(car, rng, jumped, dt):
        keys.append(JUMP_KEY)
    if airborne and air_roll_dir:
        # NOT flipped, unlike the steering pair: over the corpus E rolls -5.6 deg/frame (negative
        # in 81% of airborne E frames) against Q's +3.2, and this sim rolls +4.5 rad/s for
        # air_roll_dir=+1, so both put Q on positive roll.
        keys.append("Q" if air_roll_dir > 0 else "E")

    car.action = keys


def record_keys(
    car,
    *,
    throttle,
    steer,
    boosting: bool,
    jumped: bool,
    airborne: bool,
    air_roll_dir: int,
    turn_rate_deg_s: float,
    speed: float,
    dt: float,
    world,
) -> None:
    """Write this tick's keys onto `car.action` from the keys the drive committed to before the
    motion happened (see `sim/controls.py`)."""

    keys: list[str] = []
    if throttle:
        keys.append(throttle)
    if steer:
        keys.append(steer)
        # Powerslide accompanies genuinely sharp turning at speed, as before. It rides the steering
        # hold rather than carrying its own, which puts its run length at the steering channel's
        # 4.4 frames against the corpus's 3.3 -- close, and one fewer invented process.
        if turn_rate_deg_s > POWERSLIDE_RATE_DEG_S and speed > POWERSLIDE_MIN_SPEED:
            keys.append(POWERSLIDE_KEY)
    if boosting:
        keys.append(BOOST_KEY)
    if controls.jump_hold(car, world.rng, jumped, dt):
        keys.append(JUMP_KEY)
    if airborne and air_roll_dir:
        keys.append("Q" if air_roll_dir > 0 else "E")
    car.action = keys


def to_event(keys: list[str], timestamp: float | None = None) -> dict:
    """One `ActionEvent`-shaped record. Mouse stays zero; see the module docstring."""
    return {
        "timestamp": timestamp,
        "keys": list(keys),
        "x": 0,
        "y": 0,
        "raw_delta_x": 0,
        "raw_delta_y": 0,
        "wheel_delta": 0,
        "h_wheel_delta": 0,
        # Redundant with the keys list (the loader ignores these), but kept consistent so any other
        # reader of the record sees the same thing the keys say.
        "left_button": "LButton" in keys,
        "right_button": "RButton" in keys,
        "middle_button": "MButton" in keys,
        "x_button_1": "XButton1" in keys,
        "x_button_2": "XButton2" in keys,
    }


def write_actions(streams: dict[int, list[list[str]]], path_for_slot) -> list[str]:
    """Write one `.jsonl` action stream per canonical car slot.

    `path_for_slot(slot) -> path`. One file per slot because the real dataset has one recording per
    player perspective, each with that player's own actions -- so a synthetic match needs four.
    """
    written = []
    for slot, frames in sorted(streams.items()):
        path = path_for_slot(slot)
        with open(path, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(to_event(keys)) + "\n" for keys in frames)
        written.append(path)
    return written
