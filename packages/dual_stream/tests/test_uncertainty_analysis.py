"""The arithmetic behind Figure 6 / Appendix J (scripts/figures/uncertainty_analysis.py)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[3] / "scripts" / "figures"))
from uncertainty_analysis import (
    camera_pose,
    match_identities,
    rank_of_truth,
    spread_and_error,
    transitions,
    visible,
)


def test_a_calibrated_posterior_sits_on_the_diagonal():
    # Truth and samples drawn from the same distribution: realised / predicted must be ~1, and the
    # rank of the truth uniform over its S + 1 slots.
    rng = np.random.default_rng(0)
    n_seeds, t, cars = 10, 4000, 4
    scale = rng.uniform(10, 3000, size=(t, cars, 1))
    centre = rng.normal(size=(t, cars, 3)) * 1000
    samples = centre[None] + rng.normal(size=(n_seeds, t, cars, 3)) * scale[None]
    truth = centre + rng.normal(size=(t, cars, 3)) * scale
    predicted, realised, _ = spread_and_error(truth, samples)
    ratio = np.sqrt((realised**2).mean() / (predicted**2).mean())
    assert abs(ratio - 1.0) < 0.03
    histogram = np.bincount(rank_of_truth(truth, samples).ravel(), minlength=n_seeds + 1)
    assert np.allclose(histogram / histogram.sum(), 1 / (n_seeds + 1), atol=0.01)


def test_a_posterior_centred_on_the_truth_reads_one_over_root_two():
    # The check the old document ran before drawing any real data: the truth at the centre of
    # the distribution the samples come from (not at their sample mean) has realised^2 = V
    # against predicted^2 = 2V.
    rng = np.random.default_rng(1)
    samples = rng.normal(size=(10, 5000, 1, 3)) * 100
    truth = np.zeros((5000, 1, 3))
    predicted, realised, _ = spread_and_error(truth, samples)
    ratio = np.sqrt((realised**2).mean() / (predicted**2).mean())
    assert abs(ratio - 1 / np.sqrt(2)) < 0.02


def test_same_team_slots_are_matched_but_the_ego_is_not():
    truth = np.array([[0, 0, 0], [1000, 0, 0], [2000, 0, 0], [3000, 0, 0]], dtype=float)
    teams = np.array([0, 0, 1, 1])
    swapped = truth[[0, 1, 3, 2]][None]  # team 1's two cars swapped
    assert np.array_equal(match_identities(swapped, truth, teams, ego=0)[0], truth)
    # The ego slot is named to the model, so a swap involving it is a real error.
    ego_swap = truth[[1, 0, 2, 3]][None]
    assert np.array_equal(match_identities(ego_swap, truth, teams, ego=0)[0], ego_swap[0])


def test_the_ball_cam_sees_ahead_and_not_behind():
    car = np.array([0.0, 0.0, 17.0])
    ball = np.array([0.0, 2000.0, 93.0])
    position, forward = camera_pose(car, ball)
    assert visible(position, forward, np.array([0.0, 1000.0, 17.0]), fov=90.0)
    assert not visible(position, forward, np.array([0.0, -1000.0, 17.0]), fov=90.0)


def test_transitions_scale_their_debounce_with_the_rate():
    flag = np.array([0] * 10 + [1] * 10 + [0] * 10, dtype=bool)
    ups, downs = transitions(flag, fps=10)
    assert ups.tolist() == [10] and downs.tolist() == [20]
    # A 2-frame blip clears a 10 Hz debounce (2 frames) but not a 20 Hz one (3 frames).
    blip = np.array([0] * 6 + [1] * 2 + [0] * 6, dtype=bool)
    assert transitions(blip, fps=10)[0].size == 1
    assert transitions(blip, fps=20)[0].size == 0
