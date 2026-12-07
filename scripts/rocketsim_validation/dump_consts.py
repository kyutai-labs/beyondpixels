"""RocketSim's own constants (RLConst), for the per-quantity tables.

Ported from the original validation code. Writes <out>/out_consts.json.
"""

import argparse
from pathlib import Path

from common import init_flat_arena, write_json

NAMES = [
    "ARENA_EXTENT_X",
    "ARENA_EXTENT_Y",
    "ARENA_HEIGHT",
    "BALL_COLLISION_RADIUS_SOCCAR",
    "BALL_REST_Z",
    "BALL_MASS_BT",
    "CAR_MASS_BT",
    "BALL_DRAG",
    "BALL_FRICTION",
    "BALL_RESTITUTION",
    "BALL_MAX_SPEED",
    "BALL_MAX_ANG_SPEED",
    "GRAVITY_Z",
    "CAR_MAX_SPEED",
    "CAR_MAX_ANG_SPEED",
    "SUPERSONIC_START_SPEED",
    "SUPERSONIC_MAINTAIN_MIN_SPEED",
    "SUPERSONIC_MAINTAIN_MAX_TIME",
    "BOOST_ACCEL_GROUND",
    "BOOST_ACCEL_AIR",
    "BOOST_MAX",
    "BOOST_USED_PER_SECOND",
    "BOOST_MIN_TIME",
    "BOOST_SPAWN_AMOUNT",
    "THROTTLE_TORQUE_AMOUNT",
    "BRAKE_TORQUE_AMOUNT",
    "THROTTLE_AIR_ACCEL",
    "STOPPING_FORWARD_VEL",
    "COASTING_BRAKE_FACTOR",
    "THROTTLE_DEADZONE",
    "BRAKING_NO_THROTTLE_SPEED_THRESH",
    "JUMP_ACCEL",
    "JUMP_IMMEDIATE_FORCE",
    "JUMP_MIN_TIME",
    "JUMP_MAX_TIME",
    "DOUBLEJUMP_MAX_DELAY",
    "FLIP_TORQUE_X",
    "FLIP_TORQUE_Y",
    "FLIP_TORQUE_TIME",
    "FLIP_INITIAL_VEL_SCALE",
    "FLIP_FORWARD_IMPULSE_MAX_SPEED_SCALE",
    "FLIP_SIDE_IMPULSE_MAX_SPEED_SCALE",
    "FLIP_BACKWARD_IMPULSE_MAX_SPEED_SCALE",
    "FLIP_BACKWARD_IMPULSE_SCALE_X",
    "CAR_AIR_CONTROL_TORQUE",
    "CAR_AIR_CONTROL_DAMPING",
    "CAR_TORQUE_SCALE",
    "CARBALL_COLLISION_FRICTION",
    "CARBALL_COLLISION_RESTITUTION",
    "CARWORLD_COLLISION_FRICTION",
    "CARWORLD_COLLISION_RESTITUTION",
    "BALL_CAR_EXTRA_IMPULSE_FORWARD_SCALE",
    "BALL_CAR_EXTRA_IMPULSE_MAXDELTAVEL_UU",
    "BALL_CAR_EXTRA_IMPULSE_Z_SCALE",
    "STEER_ANGLE_FROM_SPEED_CURVE",
    "POWERSLIDE_STEER_ANGLE_FROM_SPEED_CURVE",
    "DRIVE_SPEED_TORQUE_FACTOR_CURVE",
    "LAT_FRICTION_CURVE",
    "LONG_FRICTION_CURVE",
    "NON_STICKY_FRICTION_FACTOR_CURVE",
    "CAR_SPAWN_REST_Z",
]


def run(out_dir: Path) -> dict:
    rs = init_flat_arena(out_dir)
    C = rs.RLConst
    out = {}
    for n in NAMES:
        try:
            v = getattr(C, n)
        except AttributeError:
            v = "<missing>"
        print(f"{n} = {v}")
        out[n] = v if isinstance(v, (int, float, str)) else repr(v)
    write_json(out_dir, "out_consts.json", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    run(ap.parse_args().out)
