from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from data.physical_states import PhysicalStateSpec, canonicalize_quaternions

FINAL_KEYS = ("mean", "std", "min", "max", "delta_mean", "delta_std", "delta_min", "delta_max")


class StatsAccumulator:
    """Streaming sufficient statistics over physical states and their frame-to-frame deltas.

    Absolute statistics run over all valid (non-NaN) frames; delta statistics over pairs
    (t, t + 1) where both frames are valid, within one recording only. Quaternions are
    sign-canonicalized before accumulation, matching what models see.
    """

    _COUNT_KEYS = ("n_frames", "n_delta_pairs")
    _TENSOR_KEYS = (
        "sum",
        "sumsq",
        "min",
        "max",
        "delta_sum",
        "delta_sumsq",
        "delta_min",
        "delta_max",
    )

    def __init__(self, spec: PhysicalStateSpec | None = None):
        self.spec = spec or PhysicalStateSpec()
        self.quat_groups = self.spec.quaternion_index_groups()

        dim = self.spec.dim
        self.n_frames = 0
        self.n_delta_pairs = 0
        for prefix in ("", "delta_"):
            setattr(self, f"{prefix}sum", torch.zeros(dim, dtype=torch.float64))
            setattr(self, f"{prefix}sumsq", torch.zeros(dim, dtype=torch.float64))
            setattr(self, f"{prefix}min", torch.full((dim,), torch.inf, dtype=torch.float64))
            setattr(self, f"{prefix}max", torch.full((dim,), -torch.inf, dtype=torch.float64))

    def _accumulate(self, values: torch.Tensor, prefix: str) -> int:
        if values.shape[0] == 0:
            return 0
        values = values.double()
        getattr(self, f"{prefix}sum").add_(values.sum(dim=0))
        getattr(self, f"{prefix}sumsq").add_((values * values).sum(dim=0))
        torch.minimum(
            getattr(self, f"{prefix}min"),
            values.min(dim=0).values,
            out=getattr(self, f"{prefix}min"),
        )
        torch.maximum(
            getattr(self, f"{prefix}max"),
            values.max(dim=0).values,
            out=getattr(self, f"{prefix}max"),
        )
        return values.shape[0]

    def update(self, states: torch.Tensor) -> None:
        """Accumulate one recording's (T, dim) states. NaN rows are skipped, not imputed."""
        assert states.ndim == 2 and states.shape[1] == self.spec.dim
        states = canonicalize_quaternions(states, self.quat_groups)
        valid = ~states.isnan().any(dim=-1)

        self.n_frames += self._accumulate(states[valid], "")

        if states.shape[0] > 1:
            pair_valid = valid[1:] & valid[:-1]
            deltas = (states[1:] - states[:-1])[pair_valid]
            self.n_delta_pairs += self._accumulate(deltas, "delta_")

    def merge(self, other: StatsAccumulator) -> None:
        self.n_frames += other.n_frames
        self.n_delta_pairs += other.n_delta_pairs
        for key in self._TENSOR_KEYS:
            if key.endswith("min"):
                torch.minimum(getattr(self, key), getattr(other, key), out=getattr(self, key))
            elif key.endswith("max"):
                torch.maximum(getattr(self, key), getattr(other, key), out=getattr(self, key))
            else:
                getattr(self, key).add_(getattr(other, key))

    def state_dict(self) -> dict[str, torch.Tensor]:
        out = {key: getattr(self, key) for key in self._TENSOR_KEYS}
        for key in self._COUNT_KEYS:
            out[key] = torch.tensor([getattr(self, key)], dtype=torch.float64)
        return out

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        for key in self._TENSOR_KEYS:
            getattr(self, key).copy_(state[key])
        for key in self._COUNT_KEYS:
            setattr(self, key, int(state[key].item()))

    def _car_field_groups(self) -> list[list[int]]:
        """Column indices of the same car field across the four slots, e.g. cars.*.boost_amount
        (another schema: of every list-valued group's slots, e.g. players.*.location.x)."""
        groups: dict[tuple[str, str], list[int]] = {}
        for i, name in enumerate(self.spec.field_names):
            group = name.split(".", 1)[0]
            if group in self.spec.schema.slots:
                groups.setdefault((group, name.split(".", 2)[2]), []).append(i)
        return list(groups.values())

    def finalize(self) -> dict[str, torch.Tensor]:
        """Reduce to the final per-dim statistics, float32.

        Car statistics are pooled across the four slots (the sufficient statistics of the same
        field are summed / min-maxed over slots), so every player's dims are normalized the
        same way regardless of which slot they sit in.
        """
        assert self.n_frames > 0, "No valid frames accumulated"
        assert self.n_delta_pairs > 0, "No valid delta pairs accumulated"
        car_groups = self._car_field_groups()

        out = {}
        for final_prefix, n in (("", self.n_frames), ("delta_", self.n_delta_pairs)):
            total = getattr(self, f"{final_prefix}sum").clone()
            total_sq = getattr(self, f"{final_prefix}sumsq").clone()
            low = getattr(self, f"{final_prefix}min").clone()
            high = getattr(self, f"{final_prefix}max").clone()
            counts = torch.full_like(total, float(n))
            for group in car_groups:
                total[group] = total[group].sum()
                total_sq[group] = total_sq[group].sum()
                low[group] = low[group].min()
                high[group] = high[group].max()
                counts[group] = float(n * len(group))

            mean = total / counts
            var = total_sq / counts - mean * mean
            out[f"{final_prefix}mean"] = mean.float()
            out[f"{final_prefix}std"] = var.clamp_min(0).sqrt().float()
            out[f"{final_prefix}min"] = low.float()
            out[f"{final_prefix}max"] = high.float()
        return out


def save_partial(accumulator: StatsAccumulator, path: Path, n_keys: int) -> None:
    save_file(accumulator.state_dict(), path, metadata={"n_keys": str(n_keys)})


def _metadata(path: str | Path) -> dict[str, str]:
    with safe_open(str(path), "pt") as f:
        return f.metadata() or {}


def load_partial(path: Path, spec: PhysicalStateSpec | None = None) -> tuple[StatsAccumulator, int]:
    accumulator = StatsAccumulator(spec)
    accumulator.load_state_dict(load_file(path))
    return accumulator, int(_metadata(path)["n_keys"])


def save_final(stats: dict[str, torch.Tensor], path: Path, metadata: dict[str, str]) -> None:
    assert set(stats) == set(FINAL_KEYS)
    save_file(stats, path, metadata=metadata)


def load_final(path: str | Path) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Load a final stats file; returns the 8 stat tensors and the field names they describe.
    A missing file that the release ships (the repos' `stats/`, or an `hf:` reference) is
    downloaded from the Hugging Face Hub (training.hub)."""
    from training.hub import resolve_path

    path = resolve_path(path)
    return load_file(path), json.loads(_metadata(path)["field_names"])
