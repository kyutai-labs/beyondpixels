import torch

from data.physical_states import PhysicalStateSpec
from physical_world_model.state_flow import StateFlowSpace
from training.validation.state_metrics import StateErrorMetrics, state_error_metrics

EXCLUDE = ("cars.player_id", "cars.is_local")
N_PLAYERS = 4


def make_flow() -> StateFlowSpace:
    """An identity flow space: no stats, so every column is a target and nothing is clamped."""
    return StateFlowSpace(PhysicalStateSpec(EXCLUDE), None)


def reference_metrics(predicted, truth, flow, n_players, slot) -> dict[str, torch.Tensor]:
    """The unmasked definition, written the way the transition model's renderer eval scored it."""
    names = flow.spec.field_names
    mask = flow.target_mask
    diff = (predicted.float() - truth.float()).abs()
    metrics = {}
    for family, columns in flow.family_columns.items():
        keep = [c for c in columns if mask[c]]
        if keep:
            metrics[f"rmse_{family}"] = diff[..., keep].pow(2).mean().sqrt()
    cars = [names.index(f"cars.{p}.location.{c}") for p in range(n_players) for c in "xyz"]
    metrics["rmse_position_cars"] = diff[..., cars].pow(2).mean().sqrt()
    flags = (flow.flag_mask & mask).nonzero().flatten()
    if flags.numel():
        correct = (predicted[..., flags] > 0.5) == (truth[..., flags] > 0.5)
        metrics["accuracy_flags"] = correct.float().mean()

    def position_error(entity, index=None):
        columns = [names.index(f"{entity}.location.{c}") for c in "xyz"]
        error = diff[..., columns].norm(dim=-1)
        return error.mean() if index is None else error[index].mean()

    metrics["position_error_ball"] = position_error("ball")
    ego, others = [], []
    for i, s in enumerate(slot.tolist()):
        ego.append(position_error(f"cars.{s}", torch.tensor([i])))
        others += [
            position_error(f"cars.{p}", torch.tensor([i])) for p in range(n_players) if p != s
        ]
    metrics["position_error_ego"] = torch.stack(ego).mean()
    metrics["position_error_others"] = torch.stack(others).mean()
    return metrics


def test_matches_the_unmasked_definition():
    flow = make_flow()
    b, t = 3, 5
    predicted = torch.randn(b, t, flow.dim)
    truth = torch.randn(b, t, flow.dim)
    slot = torch.tensor([0, 2, 3])

    got = state_error_metrics(predicted, truth, flow, N_PLAYERS, slot)
    want = reference_metrics(predicted, truth, flow, N_PLAYERS, slot)

    assert set(got) == set(want)
    for key in want:
        torch.testing.assert_close(got[key], want[key], msg=lambda m, k=key: f"{k}: {m}")


def test_a_mask_scores_exactly_the_frames_it_keeps():
    flow = make_flow()
    b, t = 2, 6
    predicted = torch.randn(b, t, flow.dim)
    truth = torch.randn(b, t, flow.dim)
    slot = torch.tensor([1, 3])
    mask = torch.ones(b, t, dtype=torch.bool)
    mask[:, 3:] = False

    masked = state_error_metrics(predicted, truth, flow, N_PLAYERS, slot, mask)
    # The same call over the kept frames alone, with no mask at all.
    cut = state_error_metrics(predicted[:, :3], truth[:, :3], flow, N_PLAYERS, slot)

    for key in cut:
        torch.testing.assert_close(masked[key], cut[key], msg=lambda m, k=key: f"{k}: {m}")

    # And a mask of everything is the unmasked call.
    everything = state_error_metrics(
        predicted, truth, flow, N_PLAYERS, slot, torch.ones(b, t, dtype=torch.bool)
    )
    plain = state_error_metrics(predicted, truth, flow, N_PLAYERS, slot)
    for key in plain:
        torch.testing.assert_close(everything[key], plain[key], msg=lambda m, k=key: f"{k}: {m}")


def test_perfect_prediction_is_zero_error():
    flow = make_flow()
    truth = torch.randn(2, 4, flow.dim)
    metrics = state_error_metrics(truth, truth, flow, N_PLAYERS, torch.zeros(2, dtype=torch.long))

    assert metrics["accuracy_flags"] == 1.0
    for key, value in metrics.items():
        if key != "accuracy_flags":
            assert value == 0.0, key


def test_tracker_skips_a_fully_unscored_batch():
    flow = make_flow()
    tracker = StateErrorMetrics("cpu", flow, N_PLAYERS)
    b, t = 2, 4
    slot = torch.zeros(b, dtype=torch.long)
    truth = torch.randn(b, t, flow.dim)

    tracker.update(truth + 1.0, truth, slot, torch.zeros(b, t, dtype=torch.bool))
    assert tracker.compute() == {"frac_state_scored": 0.0}

    tracker.update(truth, truth, slot, torch.ones(b, t, dtype=torch.bool))
    computed = tracker.compute()
    assert computed["frac_state_scored"] == 1.0
    assert computed["position_error_ball"] == 0.0
