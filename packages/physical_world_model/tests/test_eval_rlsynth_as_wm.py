"""App. G.4's harness on a real RoLeSynth match, CPU only: seeding the engine from a state vector
and emitting it back is the identity, and one replayed step lands next to the recording."""

import random
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))

rlsynth = pytest.importorskip("rlsynth")

import eval_rlsynth_as_wm as harness  # noqa: E402

from data.physical_states import PhysicalStateSpec  # noqa: E402

EXCLUDE = ("cars.is_local", "cars.player_id")  # the Table 1 transition model's layout
VALID_KEYS = ["W", "A", "S", "D", "Q", "E", "Space", "LShiftKey", "LControlKey"]


@pytest.fixture(scope="module")
def match():
    from rlsynth.sim.run import generate_run
    from rlsynth.world_profile import variants

    _, frames, actions = generate_run(
        variants.load("ground_truth"), "all_normal", duration_s=30.0, seed=11
    )
    spec = PhysicalStateSpec(EXCLUDE)
    states = np.array([spec._row(f) for f in frames], np.float32)
    held = np.array(
        [[[k in actions[s][t] for k in VALID_KEYS] for s in range(4)] for t in range(len(frames))]
    )
    phases = [f["game"]["phase"] for f in frames]
    return spec, states, held, phases


@pytest.fixture(scope="module")
def worker():
    harness._init_worker(EXCLUDE, {k: i for i, k in enumerate(VALID_KEYS)}, "normal", 7)
    return harness._W


def test_seed_then_emit_is_the_identity(match, worker):
    from rlsynth.sim.match import frame_json

    spec, states, _, phases = match
    t = next(i for i in range(200, len(phases)) if phases[i] == "LIVE")
    harness.seed_world(worker["world"], states[t], worker["index"])
    emitted = np.array(spec._row(frame_json(worker["world"])), np.float32)
    names = spec.field_names
    # Everything but the ground snap (z of a grounded car is set to the engine's CAR_Z, which is
    # what it already is in RoLeSynth data) round-trips exactly.
    np.testing.assert_allclose(emitted, states[t], atol=1e-4, err_msg=str(names))


def test_one_replayed_step_lands_next_to_the_recording(match, worker):
    spec, states, held, phases = match
    names = spec.field_names
    ball = [names.index(f"ball.location.{c}") for c in "xyz"]
    cars = [[names.index(f"cars.{s}.location.{c}") for c in "xyz"] for s in range(4)]
    rng = random.Random(0)
    live = [i for i in range(40, len(phases) - 2) if phases[i - 1] == phases[i] == "LIVE"]
    ball_err, car_err = [], []
    for t in rng.sample(live, 40):
        window = states[t - 40 : t + 1]
        gen = harness.roll_clip((window, held[t - 40 : t + 1], 40, 1, 1, (1.0, 1.0)))
        ball_err.append(np.linalg.norm(gen[0, ball] - window[40, ball]))
        car_err.append(np.mean([np.linalg.norm(gen[0, c] - window[40, c]) for c in cars]))
    # One 20 Hz tick: the ball is the engine's own physics (only a car touch can differ); a car
    # differs by what the binary keys do not say (how far the wheel is turned).
    assert np.median(ball_err) < 1.0
    assert np.median(car_err) < 30.0
