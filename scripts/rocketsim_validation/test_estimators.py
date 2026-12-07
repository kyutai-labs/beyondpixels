"""The Table 11 estimators recover the constants of a toy world they were not tuned on.

    cd <repo> && PYTHONPATH=scripts/rocketsim_validation:packages/rlsynth/src \
        python -m pytest scripts/rocketsim_validation/test_estimators.py
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rocketsim_replay
import validate_estimators

# relative tolerance per estimator; `gravity` (the paper's, no drag term) is the known-biased one
TOL = {
    "gravity_dragcorr": 0.005, "air_drag": 0.01, "floor_restitution": 0.01,
    "wall_restitution": 0.01, "boost_accel": 0.01, "throttle_top_speed": 0.005,
    "jump_vz": 0.01, "boost_drain": 0.005,
}  # fmt: skip


def test_estimators_recover_shifted_world():
    res = validate_estimators.validate(n_matches=4, procs=4, B=20)["shifted"]
    for k, tol in TOL.items():
        assert abs(res[k]["rel_err_pct"]) < 100 * tol, (k, res[k])
    # the paper's gravity estimator reads drag into gravity: biased toward zero by ~k * |v_z|
    assert res["gravity"]["estimate"] > res["gravity"]["truth"] + 5


def test_rotation_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        q = dict(zip("xyzw", q))
        back = rocketsim_replay.mat_to_quat(rocketsim_replay.quat_to_mat(q))
        dot = sum(q[k] * back[k] for k in "xyzw")
        assert math.isclose(abs(dot), 1.0, abs_tol=1e-9)
