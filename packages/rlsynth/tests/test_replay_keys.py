"""The key decoder that makes rlsynth a world model (App. G.4): keys in, motion out.

Run:  python3 -m pytest packages/rlsynth/tests/test_replay_keys.py -q   (stdlib + pytest)
"""

from __future__ import annotations

import math
import random

import pytest

from rlsynth.assets import PROFILE
from rlsynth.game_profile.model import SlotSpec, default_book
from rlsynth.sim.behaviors.replay_keys import replay_keys, set_gains, set_keys
from rlsynth.sim.match import frame_json, make_match, step
from rlsynth.sim.world import CAR_Z, DT
from rlsynth.world_profile.model import Profile


def _world(seed=0, gains=(1.0, 1.0)):
    book = default_book()
    specs = [SlotSpec(replay_keys, book=book, profile_name="normal") for _ in range(4)]
    w = make_match(Profile.load(PROFILE), specs, random.Random(seed), assign="by_team")
    w.phase = "LIVE"
    for i, car in enumerate(w.cars):
        set_gains(car, *gains)
        car.loc = [-1500.0 + 1000.0 * i, -2000.0, CAR_Z]
        car.vel = [1000.0, 0.0, 0.0]
        car.yaw = 0.0
        car.boost = 1.0
    w.ball.loc = [0.0, 4000.0, 92.0]  # far from every car
    return w


def _roll(w, keys, n, recentre=False):
    for _ in range(n):
        for car in w.cars:
            set_keys(car, keys)
        step(w, DT)
        if recentre:  # keep the cars off the walls on long straight runs
            for i, car in enumerate(w.cars):
                car.loc[0], car.loc[1] = -1500.0 + 1000.0 * i, -2000.0


def test_d_turns_positive_yaw_a_negative():
    # The recording convention: D is a positive change of atan2(vy, vx), A a negative one.
    for key, sign in (("D", 1.0), ("A", -1.0)):
        w = _world()
        _roll(w, {key}, 4)
        car = w.cars[0]
        assert sign * math.atan2(car.vel[1], car.vel[0]) > 0.2, key


def test_negative_steer_gain_flips_the_convention():
    w = _world(gains=(-1.0, 1.0))
    _roll(w, {"D"}, 4)
    assert math.atan2(w.cars[0].vel[1], w.cars[0].vel[0]) < -0.2


def test_w_accelerates_to_the_throttle_top_speed_and_nothing_held_coasts():
    w = _world()
    car = w.cars[0]
    car.vel = [100.0, 0.0, 0.0]
    _roll(w, {"W"}, 200, recentre=True)
    top = w.profile.const("car_throttle_top_speed_uu_s")
    assert top * 0.97 < car.speed() <= top + 100.0  # the measured ~1,410, not v6's 2,199
    v0 = car.speed()
    _roll(w, set(), 10, recentre=True)
    coast = w.profile.const("car_coast_decel_uu_s2")
    assert car.speed() == pytest.approx(v0 - coast * 10 * DT, abs=1.0)


def test_throttle_gain_scales_the_acceleration():
    fast, slow = _world(gains=(1.0, 1.0)), _world(gains=(1.0, 0.1))
    _roll(fast, {"W"}, 10)
    _roll(slow, {"W"}, 10)
    # the measured throttle pushes ~530 uu/s^2 at 1,000 uu/s: +210 in 10 ticks, against +26
    assert fast.cars[0].speed() > slow.cars[0].speed() + 150.0


def test_boost_drains_and_speeds_up():
    w = _world()
    car = w.cars[0]
    _roll(w, {"W", "LShiftKey"}, 20)
    assert car.boost < 1.0
    assert car.speed() > 1500.0


def test_jump_fires_on_the_rising_edge_only():
    w = _world()
    car = w.cars[0]
    _roll(w, {"Space"}, 1)
    assert not car.on_ground and car.has_jumped and car.vel[2] > 0
    # Holding the key does not dodge; releasing and pressing again does.
    _roll(w, {"Space"}, 3)
    assert not car.is_dodging and car.has_flip
    _roll(w, set(), 1)
    _roll(w, {"Space"}, 1)
    assert car.is_dodging and not car.has_flip


def test_ignored_keys_do_nothing():
    a, b = _world(seed=5), _world(seed=5)
    _roll(a, {"W"}, 20)
    _roll(b, {"W", "LControlKey", "MagnetKey", "Tab"}, 20)
    assert frame_json(a) == frame_json(b)


def test_deterministic():
    a, b = _world(seed=9), _world(seed=9)
    seq = [{"W"}, {"W", "D"}, {"Space"}, set(), {"W", "LShiftKey", "A"}] * 8
    for keys in seq:
        _roll(a, keys, 1)
        _roll(b, keys, 1)
    assert frame_json(a) == frame_json(b)
