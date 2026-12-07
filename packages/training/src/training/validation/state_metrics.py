"""Errors of a predicted physical state against ground truth, in raw units: the dual-stream
model's state stream and the transition model, scored by one definition (`raw_state_errors`)."""

from __future__ import annotations

from collections import defaultdict

import torch

from physical_world_model.state_flow import StateFlowSpace
from training.validation.distributed_metric import DistributedMetric


def state_error_metrics(
    predicted: torch.Tensor,
    truth: torch.Tensor,
    flow: StateFlowSpace,
    n_players: int,
    slot: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """`raw_state_errors` on a state flow space's layout: the families and flags it predicts
    (columns its statistics say never vary are dropped)."""
    keep = flow.target_mask
    families = {f: [c for c in cols if keep[c]] for f, cols in flow.family_columns.items()}
    flags = (flow.flag_mask & keep).nonzero().flatten().tolist()
    return raw_state_errors(
        predicted,
        truth,
        flow.spec.field_names,
        families,
        flags,
        n_players,
        slot,
        mask,
        player_group=flow.spec.schema.player_group,
    )


def raw_state_errors(
    predicted: torch.Tensor,
    truth: torch.Tensor,
    names: list[str],
    families: dict[str, list[int]],
    flags: list[int],
    n_players: int,
    slot: torch.Tensor,
    mask: torch.Tensor | None = None,
    player_group: str = "cars",
) -> dict[str, torch.Tensor]:
    """Errors of a predicted physical state against ground truth, in raw units: the one
    definition every model's state errors are scored by (the dual-stream model's state stream
    and the transition model under the renderer, `physical_world_model.renderer_eval`).

    Raw units are the point: a flow-matching loss in whitened space says nothing about whether a
    car is a car length out of place. Positions come back as an L2 distance in unreal units,
    which is the number to judge the state stream on.

    Split per entity as well as per family, because a first-person camera makes the entities
    genuinely unequal: the ego car and (usually) the ball are on screen, while the other cars are
    often not in frame at all, so their state is unobservable rather than merely hard. Pooling
    them would hide a good model behind an impossible sub-problem.

    `predicted` and `truth` are (b, t, D) raw states with column `names`, `slot` the (b,) ego car
    slot. `rmse_<family>` is the per-axis RMSE over the `families` columns (`rmse_position` pools
    the ball's and every car's x, y, z; `rmse_position_cars` the cars' alone), `accuracy_flags`
    the hit rate on the boolean `flags` columns. `mask` is an optional (b, t) of the frames whose
    truth is worth scoring, for a dataset that masks frames off rather than dropping their clips.
    """
    diff = (predicted.float() - truth.float()).abs()
    weight = torch.ones(diff.shape[:2], device=diff.device) if mask is None else mask.float()
    metrics: dict[str, torch.Tensor] = {}

    def frame_mean(per_frame: torch.Tensor) -> torch.Tensor:
        """Mean of a (b, t) quantity over the scored frames."""
        w = weight.to(per_frame.device)
        return (per_frame * w).sum() / w.sum().clamp_min(1.0)

    for family, columns in families.items():
        if columns:
            metrics[f"rmse_{family}"] = frame_mean(diff[..., columns].pow(2).mean(-1)).sqrt()
    g = player_group  # RL: cars; ViZDoom: players
    cars = [names.index(f"{g}.{p}.location.{c}") for p in range(n_players) for c in "xyz"]
    metrics["rmse_position_cars"] = frame_mean(diff[..., cars].pow(2).mean(-1)).sqrt()

    if flags:
        correct = (predicted[..., flags] > 0.5) == (truth[..., flags] > 0.5)
        metrics["accuracy_flags"] = frame_mean(correct.float().mean(-1))

    def position_error(entity: str) -> torch.Tensor:
        columns = [names.index(f"{entity}.location.{c}") for c in "xyz"]
        return diff[..., columns].norm(dim=-1)  # (b, t) in unreal units

    if "ball.location.x" in names:
        metrics["position_error_ball"] = frame_mean(position_error("ball"))

    # The ego slot differs per sample, so the ego/other split is a gather over the car slots.
    per_car = torch.stack([position_error(f"{g}.{p}") for p in range(n_players)])  # (p, b, t)
    ego_slot = slot.to(per_car.device).long()
    is_ego = torch.zeros(per_car.shape[:2], dtype=torch.bool, device=per_car.device)
    is_ego[ego_slot, torch.arange(per_car.shape[1], device=per_car.device)] = True
    metrics["position_error_ego"] = frame_mean((per_car * is_ego[..., None]).sum(0))
    present = [f"{g}.{p}.present" for p in range(n_players)]
    if all(name in names for name in present):
        # Fixed slots padded for absent players (ViZDoom): the others' error over the slots
        # truly present, not over the padding a model reproduces for free.
        here = torch.stack([truth[..., names.index(n)] > 0.5 for n in present])  # (p, b, t)
        others = here & ~is_ego[..., None]
        metrics["position_error_others"] = frame_mean(
            (per_car * others).sum(0) / others.sum(0).clamp_min(1)
        )
        return metrics
    metrics["position_error_others"] = frame_mean(
        (per_car * ~is_ego[..., None]).sum(0) / (n_players - 1)
    )
    return metrics


class StateErrorMetrics:
    """`state_error_metrics` accumulated over a rollout pass, reduced across ranks."""

    def __init__(
        self,
        device: torch.device | int | str,
        flow: StateFlowSpace,
        n_players: int,
    ):
        self.device = device
        self.flow = flow
        self.n_players = n_players
        self.trackers = defaultdict(lambda: DistributedMetric(device=device))

    def update(
        self,
        predicted: torch.Tensor,
        truth: torch.Tensor,
        slot: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> None:
        if mask is not None:
            self.trackers["frac_state_scored"].update(mask.float().mean())
            if not mask.any():
                # Nothing to score in this batch; a zero error would be a lie about it.
                return
        errors = state_error_metrics(predicted, truth, self.flow, self.n_players, slot, mask)
        for key, value in errors.items():
            self.trackers[key].update(value)

    def compute(self) -> dict[str, float]:
        return {k: tracker.compute_and_reset().item() for k, tracker in self.trackers.items()}
