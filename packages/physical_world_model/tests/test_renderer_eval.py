import torch
from test_model import make_actions, make_batch, tiny_config, write_stats

from data.actions import CAR_ACTIONS, NO_ACTION
from data.batch import Batch
from physical_world_model.model import PhysicalWorldModel
from physical_world_model.renderer_eval import (
    ActionDistributionMetrics,
    StateDistributionMetrics,
    frechet_distance,
    make_predict_states,
)


def clouds(seed: int = 0, n: int = 2000, dim: int = 8):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, dim, generator=g)


def test_frechet_distance_is_zero_for_the_same_gaussian_and_grows_with_a_shift():
    real, fake = clouds(0), clouds(1)
    same = frechet_distance(real, fake)
    shifted = frechet_distance(real, fake + 1.0)
    collapsed = frechet_distance(real, fake * 0.1)
    assert same < 0.1
    assert shifted > 7.0  # the mean gap alone is dim * 1.0
    assert collapsed > 1.0


def test_action_metrics_bucket_by_the_key_each_player_held(tmp_path):
    model = PhysicalWorldModel(tiny_config(stats_path=str(write_stats(tmp_path))))
    keys = [f"K{i}" for i in range(19)]
    keys[:9] = list(CAR_ACTIONS)  # the loader's layout puts the car keys first
    metric = ActionDistributionMetrics(model, keys, max_samples=64)

    b, t, players = 4, 40, model.config.n_players
    torch.manual_seed(0)
    truth = torch.randn(b, t, model.state_dim)
    actions = torch.zeros(b, t, players, len(keys))
    actions[:, ::2, :, keys.index("W")] = 1.0  # every other frame, every player holds W
    actions[:, 1::2, :, keys.index("Q")] = 1.0

    metric.update(truth, truth, actions)
    # Every pressed frame is kept - 20 of the 39 scored frames, for each player of each clip.
    assert metric.counts["W"] == b * players * 20
    assert metric.counts["Q"] == b * players * 19
    assert metric.counts[NO_ACTION] == 0  # a key is held on every frame

    scored = metric.compute_and_reset()
    # Identical clouds: nothing to tell apart, in every bucket that has samples.
    assert scored["frechet_distance_W"] < 1e-6
    assert scored["n_Q"] > 0
    assert metric.counts["W"] == 0


def test_action_metrics_see_a_car_that_ignores_its_key(tmp_path):
    """The point of the split: a model that responds to W but not to LControlKey is wrong in
    that bucket alone, and pooling the frames would hide it."""
    model = PhysicalWorldModel(tiny_config(stats_path=str(write_stats(tmp_path))))
    keys = list(CAR_ACTIONS) + [f"K{i}" for i in range(10)]
    metric = ActionDistributionMetrics(model, keys, max_samples=256)

    b, t = 8, 60
    torch.manual_seed(0)
    truth = torch.randn(b, t, model.state_dim)
    predicted = truth.clone()
    actions = torch.zeros(b, t, model.config.n_players, len(keys))
    actions[:, ::2, :, keys.index("W")] = 1.0
    actions[:, 1::2, :, keys.index("LControlKey")] = 1.0
    # The rollout gets the W frames right and drifts on the LControlKey frames.
    predicted[:, 2::2] += 3.0

    metric.update(predicted, truth, actions)
    scored = metric.compute_and_reset()
    assert scored["frechet_distance_LControlKey"] > scored["frechet_distance_W"]


def test_state_distribution_metrics_score_a_rollout(tmp_path):
    model = PhysicalWorldModel(tiny_config(stats_path=str(write_stats(tmp_path))))
    batch = make_batch(t=32, n_groups=4)
    # The eval loader emits the model's own layout, which is what a rollout returns.
    truth = batch.physical_states.float()[..., model.input_indices]
    metrics = StateDistributionMetrics(model, frame_stride=2, max_samples=1024)

    metrics.update(truth, truth)
    scored = metrics.compute_and_reset()
    assert set(scored) == {"frechet_distance", "delta_frechet_distance"}
    assert scored["frechet_distance"] < 1e-6
    assert scored["delta_frechet_distance"] < 1e-6
    assert metrics.clouds == {"real": [], "fake": []}

    # A frozen rollout - every frame the last context frame - has neither the spread of the
    # real states nor any motion at all, so both distances open up.
    frozen = truth[:, :1].expand_as(truth).contiguous()
    metrics.update(frozen, truth)
    scored = metrics.compute_and_reset()
    assert scored["frechet_distance"] > 1.0
    assert scored["delta_frechet_distance"] > 1.0


def test_the_two_distances_look_at_different_halves(tmp_path):
    """A rollout displaced by a constant has the truth's motion exactly, and none of its
    positions: the state distance must see it and the delta distance must not."""
    model = PhysicalWorldModel(tiny_config(stats_path=str(write_stats(tmp_path))))
    batch = make_batch(t=32, n_groups=4)
    truth = batch.physical_states.float()[..., model.input_indices]
    metrics = StateDistributionMetrics(model, frame_stride=2, max_samples=1024)

    metrics.update(truth + 3.0, truth)
    scored = metrics.compute_and_reset()
    assert scored["frechet_distance"] > 1.0
    assert scored["delta_frechet_distance"] < 1e-6


def test_a_slower_model_is_held_on_the_renderer_clock(tmp_path):
    """A 10 fps world model scored through a 20 fps renderer reads the second frame of every
    pair, and each state it predicts stands for the pair it closes."""
    model = PhysicalWorldModel(tiny_config(stats_path=str(write_stats(tmp_path)))).eval()
    truth = make_batch(t=16, n_groups=2).physical_states.float()[..., model.input_indices]
    keys = torch.randint(0, 2, (2, 1, 16, 19), dtype=torch.int32)
    slot = torch.tensor([2, 0])
    clip = Batch(physical_states=truth, actions=make_actions(keys), slot=slot)
    # The same clip as the world model sees it: the pairs' second frames, keys OR-pooled per pair.
    slow = Batch(
        physical_states=truth[:, 1::2],
        actions=make_actions(keys.unflatten(2, (8, 2)).amax(dim=3)),
        slot=slot,
    )

    torch.manual_seed(0)
    held = make_predict_states(model, "ego", n_context=4, stride=2)(clip)
    torch.manual_seed(0)
    direct = make_predict_states(model, "ego", n_context=4)(slow)

    assert torch.equal(held[:, :8], truth[:, :8])  # the renderer's context is the real one
    torch.testing.assert_close(held[:, 8::2], direct[:, 4:])
    torch.testing.assert_close(held[:, 9::2], held[:, 8::2])
