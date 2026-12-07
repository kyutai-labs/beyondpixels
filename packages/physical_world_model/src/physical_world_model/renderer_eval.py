"""The physical world model as the renderer's state source: roll the WM out from the
ground-truth prompt and splice its predictions into the clip's states (`make_predict_states`,
the `predict_states` hook of `neural_renderer.metrics.run_generation_metrics`), and score
those predictions in raw units (`state_error_metrics`). Shared by the WM's downstream eval
job and the standalone renderer eval."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
import torch.distributed as dist

from data.actions import CAR_ACTIONS, NO_ACTION
from data.batch import Batch
from data.physical_states import base_field_name, canonicalize_quaternions
from physical_world_model.model import PhysicalWorldModel
from training.validation.distributed_metric import DistributedMetric
from training.validation.state_metrics import raw_state_errors


def state_error_metrics(
    predicted: torch.Tensor, truth: torch.Tensor, wm: PhysicalWorldModel, slot: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Errors of predicted physical states against ground truth by the definition every model
    shares (`training.validation.state_metrics.raw_state_errors`; deliberately NO aggregate
    across state kinds): continuous families as RMSE in raw units over the columns the stats
    say vary, per-entity position L2 in uu, flag accuracy - plus the per-field accuracy of each
    discrete state, car slots pooled.
    """
    names = wm.model_spec.field_names
    varies = (wm.normalizer.max_abs - wm.normalizer.min_abs).abs() > 0
    families = {f: [c for c in cols if varies[c]] for f, cols in wm.detail_families.items()}
    flags = wm.flag_mask.nonzero().flatten().tolist()
    metrics = raw_state_errors(
        predicted,
        truth,
        names,
        families,
        flags,
        wm.config.n_players,
        slot,
        player_group=wm.schema.player_group,
    )

    flag_fields: dict[str, list[int]] = {}
    for i in wm.model_spec.flag_indices():
        flag_fields.setdefault(base_field_name(names[i]).split(".", 1)[1], []).append(i)
    correct = (predicted > 0.5) == (truth > 0.5)
    for field, columns in flag_fields.items():
        metrics[f"accuracy_{field}"] = correct[..., columns].float().mean()
    return metrics


def make_predict_states(
    wm: PhysicalWorldModel,
    actions_mode: str,
    n_context: int,
    trackers: dict[str, DistributedMetric] | None = None,
    distribution: StateDistributionMetrics | None = None,
    stride: int = 1,
) -> Callable[[Batch], torch.Tensor]:
    """`stride` > 1 runs a slower world model on the renderer's clock: it reads the last
    frame of every group of `stride` (the ego keys OR-pooled over the group, as the training
    loader does) and every predicted state is held over its group - the state a renderer
    conditioned at `states_fps` takes for that group."""

    def predict_states(batch: Batch) -> torch.Tensor:
        raw = batch.physical_states.float()[:, stride - 1 :: stride]
        b, t, _ = raw.shape
        canon = canonicalize_quaternions(raw, wm.quat_groups)
        if actions_mode == "ego":
            assert batch.actions is not None
            ego = batch.actions.key_presses.float().unflatten(1, (t, stride)).amax(dim=2)
        else:
            ego = raw.new_zeros(b, t, wm.config.action_dim)
        # The clips carry only the ego action stream; the other cars' streams are unknown
        # (zeros here, and `conditioned` tells the model which streams are real).
        actions = raw.new_zeros(b, t, wm.config.n_players, wm.config.action_dim)
        actions[torch.arange(b, device=raw.device), :, batch.slot] = ego
        conditioned = torch.zeros(b, wm.config.n_players, dtype=torch.bool, device=raw.device)
        conditioned[torch.arange(b, device=raw.device), batch.slot] = True
        valid = torch.ones(b, t, dtype=torch.bool, device=raw.device)
        # bf16 like training; the model's frame integration/finalization is fp32 inside.
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = wm.rollout_states(canon, valid, actions, n_context, conditioned=conditioned)

        span = slice(n_context, None)
        out = raw.clone()
        out[:, span] = pred[:, span]
        # The renderer was trained on raw quaternion signs and canon[:, n_context - 1] is
        # +-raw[:, n_context - 1] exactly per group: realign the (sign-continuous) prediction
        # so no artificial flip lands at the splice.
        for group in wm.quat_groups:
            boundary = (canon[:, n_context - 1, group] * raw[:, n_context - 1, group]).sum(-1)
            signs = torch.where(boundary >= 0, 1.0, -1.0)
            out[:, span, group] = out[:, span, group] * signs[:, None, None]
        if trackers is not None:
            errors = state_error_metrics(out[:, span], raw[:, span], wm, batch.slot)
            for key, value in errors.items():
                trackers[key].update(value)
        if distribution is not None:
            distribution.update(out[:, span], raw[:, span])
        if stride == 1:
            return out
        full = batch.physical_states.float().clone()
        held = slice(n_context * stride, None)
        full[:, held] = out.repeat_interleave(stride, dim=1)[:, held]
        return full

    return predict_states


def frechet_distance(real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    """Frechet distance between Gaussians fitted to two feature clouds (N, F)."""
    real, fake = real.double(), fake.double()
    cov_real, cov_fake = torch.cov(real.T), torch.cov(fake.T)
    values, vectors = torch.linalg.eigh(cov_real)
    sqrt_real = vectors @ torch.diag(values.clamp_min(0).sqrt()) @ vectors.T
    cross = torch.linalg.eigvalsh(sqrt_real @ cov_fake @ sqrt_real).clamp_min(0).sqrt().sum()
    return (
        (real.mean(0) - fake.mean(0)).pow(2).sum() + cov_real.trace() + cov_fake.trace() - 2 * cross
    )


def _pool(x: torch.Tensor, max_samples: int) -> torch.Tensor:
    """One rank's features, pooled across ranks and thinned to `max_samples`."""
    if dist.is_available() and dist.is_initialized():
        # all_gather needs one shape across ranks, and a bucket rarely fills at the same
        # rate everywhere, so every rank contributes what the emptiest one has.
        count = torch.tensor([len(x)], device=x.device)
        dist.all_reduce(count, op=dist.ReduceOp.MIN)
        pooled = x.new_empty((dist.get_world_size() * int(count), x.shape[1]))
        dist.all_gather_into_tensor(pooled, x[: int(count)].contiguous())
        x = pooled
    return x[:: max(1, math.ceil(len(x) / max_samples))]


class ActionDistributionMetrics:
    """Does the model respond to each action the way the game does?

    For every car and frame, the feature is that car's own one-frame delta, z-scored by the
    delta stats - what the action DID, not where the car was - and it is filed under each of
    the nine car keys its player held, or under `none` when they held nothing. The Frechet
    distance between the ground-truth and generated cloud of a bucket says whether the model
    answers that key the way the game does: one that ignores the boost key, or that jumps when
    nobody asked, is off in that bucket alone and invisible in the pooled numbers.

    The rollout feeding this must condition every player's action stream, not just the ego's.
    """

    def __init__(
        self,
        wm: PhysicalWorldModel,
        valid_keys: Sequence[str],
        max_samples: int = 16_384,
    ):
        self.wm = wm
        self.max_samples = max_samples
        self.key_columns = [valid_keys.index(name) for name in CAR_ACTIONS]
        start = wm.env_dim
        self.car_columns = [
            list(range(start + p * wm.player_dim, start + (p + 1) * wm.player_dim))
            for p in range(wm.config.n_players)
        ]
        spread = wm.normalizer.max_delta - wm.normalizer.min_delta
        self.keep = spread[self.car_columns[0]].abs() > 0
        self.buckets = {name: {"real": [], "fake": []} for name in (*CAR_ACTIONS, NO_ACTION)}
        self.counts = dict.fromkeys(self.buckets, 0)

    def _deltas(self, raw: torch.Tensor, player: int) -> torch.Tensor:
        """(B, T, D) raw -> (B, T-1, kept) z-scored one-frame delta of that car."""
        columns = self.car_columns[player]
        step = raw[:, 1:, columns] - raw[:, :-1, columns]
        center = self.wm.normalizer.center_delta[columns]
        scale = self.wm.normalizer.scale_delta[columns]
        return ((step - center) / scale)[..., self.keep]

    def update(self, predicted: torch.Tensor, truth: torch.Tensor, actions: torch.Tensor) -> None:
        """Rollout span (B, T, D) predicted and true, with its actions (B, T, P, K)."""
        for player in range(self.wm.config.n_players):
            real, fake = self._deltas(truth, player), self._deltas(predicted, player)
            pressed = actions[:, :-1, player][..., self.key_columns] > 0.5  # (B, T-1, 9)
            for i, name in enumerate((*CAR_ACTIONS, NO_ACTION)):
                mask = ~pressed.any(-1) if name == NO_ACTION else pressed[..., i]
                if not mask.any():
                    continue
                self.buckets[name]["real"].append(real[mask])
                self.buckets[name]["fake"].append(fake[mask])
                self.counts[name] += int(mask.sum())

    def compute_and_reset(self) -> dict[str, torch.Tensor]:
        device = self.wm.normalizer.scale_delta.device
        metrics: dict[str, torch.Tensor] = {}
        for name, cloud in self.buckets.items():
            # How many frames the emptiest rank holds - the pooling below reduces to it, and
            # the skip has to be collective or a rank that skipped would leave the others
            # waiting inside it.
            count = torch.tensor([sum(len(part) for part in cloud["real"])], device=device)
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(count, op=dist.ReduceOp.MIN)
            if int(count) <= int(self.keep.sum()):  # a covariance needs more rows than columns
                metrics[f"n_{name}"] = torch.zeros(())
                continue
            real = _pool(torch.cat(cloud["real"]), self.max_samples)
            fake = _pool(torch.cat(cloud["fake"]), self.max_samples)
            metrics[f"frechet_distance_{name}"] = frechet_distance(real, fake)
            metrics[f"n_{name}"] = torch.tensor(float(len(real)))
        self.buckets = {name: {"real": [], "fake": []} for name in self.buckets}
        self.counts = dict.fromkeys(self.buckets, 0)
        return metrics


class StateDistributionMetrics:
    """Distribution-level scoring of a rollout, next to the per-frame errors: the Frechet
    distance between the generated and the ground-truth cloud, which a per-frame error cannot
    see - a rollout that collapses onto a few states can keep its RMSE and lose its spread.

    Two clouds, scored separately and sharing one pass: a frame's z-scored state, and its
    z-scored delta from the previous frame. Degenerate columns are dropped and both are taken
    every `frame_stride` frames, since at 20 fps consecutive frames are near-duplicates. The
    state distance answers "does it end up in the right places" and goes to metrics_wm; the
    delta one answers "does it move the right way" and goes to the delta tab.
    """

    def __init__(self, wm: PhysicalWorldModel, frame_stride: int = 10, max_samples: int = 16384):
        self.wm = wm
        self.frame_stride = frame_stride
        self.max_samples = max_samples
        self.keep_abs = (wm.normalizer.max_abs - wm.normalizer.min_abs).abs() > 0
        self.keep_delta = (wm.normalizer.max_delta - wm.normalizer.min_delta).abs() > 0
        self.clouds: dict[str, list[torch.Tensor]] = {"real": [], "fake": []}

    def _features(self, raw: torch.Tensor) -> torch.Tensor:
        state = self.wm.normalizer.normalize_abs(raw.float())
        delta = self.wm.normalizer.normalize_delta(raw[:, 1:].float() - raw[:, :-1].float())
        frames = torch.cat([state[:, 1:][..., self.keep_abs], delta[..., self.keep_delta]], dim=-1)
        return frames[:, :: self.frame_stride].flatten(0, 1)

    def update(self, predicted: torch.Tensor, truth: torch.Tensor) -> None:
        self.clouds["fake"].append(self._features(predicted))
        self.clouds["real"].append(self._features(truth))

    def compute_and_reset(self) -> dict[str, torch.Tensor]:
        real = _pool(torch.cat(self.clouds["real"]), self.max_samples)
        fake = _pool(torch.cat(self.clouds["fake"]), self.max_samples)
        split = int(self.keep_abs.sum())
        metrics = {
            "frechet_distance": frechet_distance(real[:, :split], fake[:, :split]),
            "delta_frechet_distance": frechet_distance(real[:, split:], fake[:, split:]),
        }
        self.clouds = {"real": [], "fake": []}
        return metrics
