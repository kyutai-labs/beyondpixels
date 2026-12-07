"""Engine v7: the measured car is the car that drives, and demolitions happen.

The physics test runs `scripts/fit_rolesynth_car.py`'s estimators -- the ones that measured the
constants on recorded matches -- on generated matches, and expects the constants back.
"""

from __future__ import annotations

import itertools
import math
import random
import sys
from pathlib import Path

import pytest

from rlsynth import ENGINE
from rlsynth.assets import PROFILE
from rlsynth.game_profile.model import SlotSpec, default_book
from rlsynth.sim.behaviors.replay_keys import replay_keys
from rlsynth.sim.match import make_match, step
from rlsynth.sim.run import generate_run
from rlsynth.sim.world import CAR_Z, DT
from rlsynth.world_profile import variants
from rlsynth.world_profile.model import Profile

REPO = Path(__file__).resolve().parents[3]


def test_a_supersonic_front_on_hit_demolishes():
    book = default_book()
    w = make_match(Profile.load(PROFILE), [SlotSpec(replay_keys, book=book, profile_name="normal")
                                          for _ in range(4)], random.Random(0), assign="by_team")  # fmt: skip
    w.phase, w.freeze_left = "LIVE", 0.0
    attacker, victim, *others = w.cars  # team 0, team 0, team 1, team 1 under by_team
    victim = others[0]
    for i, c in enumerate(w.cars):
        c.loc, c.vel = [-3000.0 + 1500 * i, 3000.0, CAR_Z], [0.0, 0.0, 0.0]
    attacker.loc, attacker.vel = [0.0, 0.0, CAR_Z], [2290.0, 0.0, 0.0]
    victim.loc = [180.0, 0.0, CAR_Z]
    w.ball.loc = [0.0, -4000.0, 92.0]
    step(w, DT)
    assert victim.demolished and victim.attacker == attacker.player_id
    # the same closing speed, but side-on: no demolition
    victim.demolished, victim.loc, attacker.loc = False, [0.0, 150.0, CAR_Z], [0.0, 0.0, CAR_Z]
    attacker.vel = [2290.0, 0.0, 0.0]
    step(w, DT)
    assert not victim.demolished


def test_demolitions_occur_in_synth_rosc():
    """`normal` (SynthRoSc) no longer switches demolitions off: the recordings have ~1 per 5 min."""
    world = variants.load("ground_truth")
    onsets = 0
    for seed in (1, 2, 3):
        meta, frames, _ = generate_run(
            world, "all_normal", duration_s=300.0, seed=seed, end_on_overtime=False
        )
        assert meta["engine"] == ENGINE == "v7"
        onsets += sum(
            b["is_demolished"] and not a["is_demolished"]
            for f0, f1 in itertools.pairwise(frames)
            for a, b in zip(f0["cars"], f1["cars"], strict=True)
        )
    assert onsets >= 1


def test_the_fitted_car_is_the_car_that_drives():
    np = pytest.importorskip("numpy")
    orjson = pytest.importorskip("orjson")
    pytest.importorskip("data.unified_dataset")
    sys.path.insert(0, str(REPO / "scripts"))
    from fit_rolesynth_car import estimate, samples
    from rolesynth_matches import parse

    world = variants.load("ground_truth")
    prof = world.profile
    per = []
    for seed in (1, 2, 3):
        meta, frames, actions = generate_run(world, "all_normal", duration_s=300.0, seed=seed,
                                             end_on_overtime=False)  # fmt: skip
        order = sorted(range(4), key=lambda s: meta["roster"][s]["player_id"])
        streams = [[orjson.dumps({"keys": k}) for k in actions[s]] for s in order]
        per.append(samples(parse("g", [orjson.dumps(f) for f in frames], streams, [])))
    got = estimate({k: np.concatenate([p[k] for p in per]) for k in per[0]})
    assert got["boost_accel_uu_s2"] == pytest.approx(prof.const("car_boost_accel_uu_s2"), rel=0.03)
    assert got["throttle_top_speed_uu_s"] == pytest.approx(
        prof.const("car_throttle_top_speed_uu_s"), abs=15.0
    )
    assert got["coast_decel_uu_s2"] == pytest.approx(prof.const("car_coast_decel_uu_s2"), rel=0.03)
    assert got["boost_drain_per_s"] == pytest.approx(prof.const("car_boost_drain_per_s"), rel=0.03)
    assert got["max_speed_uu_s"] == pytest.approx(prof.const("max_speed_uu_s"), abs=5.0)
    # the jump: the first airborne frame shows the recorded 304 uu/s, then rises while held
    vz = got["jump_vz_uu_s"]
    assert vz[0] == pytest.approx(304.0, abs=10.0) and vz[2] > vz[0]
    assert not math.isnan(got["yaw_response"])
