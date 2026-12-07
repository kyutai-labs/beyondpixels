import json

import torch

from data.physical_states import PhysicalStateSpec, canonicalize_quaternions
from physical_world_model.physical_state_stats import (
    FINAL_KEYS,
    StatsAccumulator,
    load_final,
    load_partial,
    save_final,
    save_partial,
)

SPEC = PhysicalStateSpec()


def make_states(t: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    states = torch.randn((t, SPEC.dim), generator=g)
    # Keep quats away from near-zero dots so canonicalization is deterministic under fp64/fp32
    for group in SPEC.quaternion_index_groups():
        states[:, group] = torch.nn.functional.normalize(states[:, group] + 1.0, dim=-1)
    return states


def expected_stats(chunks: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    groups = SPEC.quaternion_index_groups()
    car_groups = StatsAccumulator()._car_field_groups()
    rows, deltas = [], []
    for states in chunks:
        states = canonicalize_quaternions(states, groups)
        valid = ~states.isnan().any(-1)
        rows.append(states[valid])
        if states.shape[0] > 1:
            pair_valid = valid[1:] & valid[:-1]
            deltas.append((states[1:] - states[:-1])[pair_valid])

    def pooled(matrix: torch.Tensor, prefix: str) -> dict[str, torch.Tensor]:
        stats = {
            "mean": matrix.mean(0),
            "std": matrix.std(0, correction=0),
            "min": matrix.min(0).values,
            "max": matrix.max(0).values,
        }
        # Car dims: the same field pools across the four slots
        for group in car_groups:
            flat = matrix[:, group].reshape(-1)
            stats["mean"][group] = flat.mean()
            stats["std"][group] = flat.std(correction=0)
            stats["min"][group] = flat.min()
            stats["max"][group] = flat.max()
        return {f"{prefix}{k}": v.float() for k, v in stats.items()}

    return pooled(torch.cat(rows).double(), "") | pooled(torch.cat(deltas).double(), "delta_")


def assert_stats_equal(got: dict[str, torch.Tensor], want: dict[str, torch.Tensor]):
    assert set(got) == set(FINAL_KEYS)
    for key in FINAL_KEYS:
        torch.testing.assert_close(got[key], want[key], atol=1e-5, rtol=1e-5, msg=key)


def test_closed_form_with_nan_rows():
    states = make_states(50)
    states[7] = float("nan")
    states[8] = float("nan")
    states[30] = float("nan")

    acc = StatsAccumulator()
    acc.update(states)

    assert acc.n_frames == 47
    # Pairs where either side is NaN are dropped: frames 6-7, 7-8, 8-9, 29-30, 30-31
    assert acc.n_delta_pairs == 49 - 5
    assert_stats_equal(acc.finalize(), expected_stats([states]))


def test_merge_equals_single_pass():
    a, b = make_states(30, seed=1), make_states(17, seed=2)

    merged = StatsAccumulator()
    merged.update(a)
    other = StatsAccumulator()
    other.update(b)
    merged.merge(other)

    # Members are accumulated independently - no cross-member delta pairs
    assert merged.n_delta_pairs == 29 + 16
    assert_stats_equal(merged.finalize(), expected_stats([a, b]))


def test_quaternions_canonicalized_before_deltas():
    states = make_states(10)
    flipped = states.clone()
    group = SPEC.quaternion_index_groups()[0]
    flipped[4:, group] *= -1.0  # pure sign flip: same rotations

    acc, acc_flipped = StatsAccumulator(), StatsAccumulator()
    acc.update(states)
    acc_flipped.update(flipped)

    assert_stats_equal(acc_flipped.finalize(), acc.finalize())
    assert acc.finalize()["delta_max"][group].max() < 1.0  # no q->-q jump of magnitude ~2


def test_partial_and_final_roundtrip(tmp_path):
    acc = StatsAccumulator()
    acc.update(make_states(40))
    save_partial(acc, tmp_path / "partial.safetensors", n_keys=3)
    loaded, n_keys = load_partial(tmp_path / "partial.safetensors")
    assert (n_keys, loaded.n_frames, loaded.n_delta_pairs) == (3, acc.n_frames, acc.n_delta_pairs)
    assert_stats_equal(loaded.finalize(), acc.finalize())

    stats = acc.finalize()
    save_final(stats, tmp_path / "final.safetensors", {"field_names": json.dumps(SPEC.field_names)})
    loaded_stats, field_names = load_final(tmp_path / "final.safetensors")
    assert field_names == SPEC.field_names
    assert_stats_equal(loaded_stats, stats)


def test_car_slots_share_statistics():
    """Every player's dims are normalized the same way: identical stats across the 4 slots."""
    acc = StatsAccumulator()
    acc.update(make_states(30))
    stats = acc.finalize()

    for group in acc._car_field_groups():
        assert len(group) == 4
        for key in FINAL_KEYS:
            values = stats[key][group]
            torch.testing.assert_close(values, values[0].expand(4), atol=0, rtol=0)
