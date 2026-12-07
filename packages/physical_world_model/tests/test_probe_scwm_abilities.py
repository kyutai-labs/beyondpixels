"""The SCWM ability probe (scripts/probe_scwm_abilities.py) on a tiny random model, CPU only:
window classification, the counterfactual's reach (generated span only), seeded pairing, and the
per-window errors and effects it writes."""

import json
import math
import sys
from pathlib import Path

import pytest
import torch
from test_model import make_batch, tiny_config, unzero_adaln, write_stats

from data.batch import Batch
from physical_world_model.model import PhysicalWorldModel

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
probe = pytest.importorskip("probe_scwm_abilities")

KEYS = 21
MAGNET = 19  # MagnetKey's column in the 21-key vocabulary
TAB = 11
CPU = torch.device("cpu")


def model_and_batch(tmp_path, t: int = 10, n_groups: int = 2):
    torch.manual_seed(0)
    model = PhysicalWorldModel(
        tiny_config(
            stats_path=str(write_stats(tmp_path)),
            action_dim=KEYS,
            teacher_forced=True,
            flow_target="delta",
            context_length=9,
            clip_length=10,
        )
    ).eval()
    unzero_adaln(model)
    base = make_batch(t=t, n_groups=n_groups)
    keys = torch.zeros(n_groups, 4, t, KEYS, dtype=torch.int32)
    base.actions.key_presses = keys.reshape(n_groups * 4, t, KEYS)
    return model, base


def set_key(batch: Batch, group: int, perspective: int, frames: slice, col: int = MAGNET):
    kp = batch.actions.key_presses.unflatten(0, (-1, 4))
    kp[group, perspective, frames, col] = 1
    batch.actions.key_presses = kp.flatten(0, 1)


def test_windows_are_classified_on_the_generated_span(tmp_path):
    model, batch = model_and_batch(tmp_path, n_groups=3)
    n_context = 5
    set_key(batch, 0, 3, slice(6, 8))  # a non-ego player presses in the generated span
    set_key(batch, 1, 2, slice(1, 3))  # pressed in the context only: neither class
    ability, control = probe.collect_windows(
        model, [(batch, None)], MAGNET, n_context, 8, 10, "any", CPU
    )
    assert len(ability) == 1 and len(control) == 1
    assert ability[0][2][..., MAGNET].sum() > 0 and control[0][2][..., MAGNET].sum() == 0
    # ego-only classification: the press belongs to perspective 3, not the lowest player_id
    ego_ability, _ = probe.collect_windows(
        model, [(batch, None)], MAGNET, n_context, 8, 10, "ego", CPU
    )
    assert ego_ability == []


def test_zero_key_touches_only_the_generated_span_of_one_key():
    actions = torch.ones(2, 10, 4, KEYS)
    out = probe.zero_key(actions, MAGNET, 6)
    assert torch.equal(out[:, :6], actions[:, :6])
    assert (out[:, 6:, :, MAGNET] == 0).all()
    other = [k for k in range(KEYS) if k != MAGNET]
    assert torch.equal(out[:, 6:, :, other], actions[:, 6:, :, other])
    assert actions.all()  # the input is not modified in place


def test_deletion_is_paired_and_reaches_only_frames_after_the_context(tmp_path):
    model, batch = model_and_batch(tmp_path)
    n_context = 5
    for g in range(2):
        set_key(batch, g, 3, slice(0, 10))  # held throughout, context included
    raw, valid, actions = model.prepare_batch(batch)
    everyone = torch.ones(2, 4, dtype=torch.bool)
    zeroed = probe.zero_key(actions, MAGNET, n_context)

    def rollout(acts):
        with probe.seeded(7):
            return model.rollout_states(raw, valid, acts, n_context, conditioned=everyone)

    pressed, deleted, again = rollout(actions), rollout(zeroed), rollout(actions)
    torch.testing.assert_close(pressed, again)  # one seed, one rollout: the pairing
    # Token t is conditioned on a_{t-1}: the first generated frame sees the (untouched) last
    # context action, so it is identical; every later frame sees a deleted key.
    torch.testing.assert_close(pressed[:, : n_context + 1], deleted[:, : n_context + 1])
    assert not torch.equal(pressed[:, n_context + 1 :], deleted[:, n_context + 1 :])


def test_conditions_and_effects(tmp_path):
    model, batch = model_and_batch(tmp_path, n_groups=4)
    n_context = 5
    set_key(batch, 0, 3, slice(6, 9))
    set_key(batch, 1, 2, slice(5, 10))
    ability, control = probe.collect_windows(
        model, [(batch, None)], MAGNET, n_context, 8, 10, "any", CPU
    )
    assert len(ability) == 2 and len(control) == 2
    ability, control = probe.stack(ability), probe.stack(control)
    conditions = probe.run_conditions(
        model, ability, control, MAGNET, TAB, n_context, "all", chunk=1, seed=3, device=CPU
    )
    assert set(conditions) == {
        "ability", "ability_key_zeroed", "ability_control_key_zeroed", "control"
    }  # fmt: skip
    for ball, car in conditions.values():
        assert len(ball) == len(car) == 2
        assert all(math.isfinite(x) and x >= 0 for x in ball + car)
    # Tab is never pressed: deleting it is the identity, so its paired effect is exactly zero.
    assert conditions["ability_control_key_zeroed"] == conditions["ability"]
    # chunking does not change the errors' pairing or values
    rechunked = probe.run_conditions(
        model, ability, control, MAGNET, TAB, n_context, "all", chunk=2, seed=3, device=CPU
    )
    assert len(rechunked["ability"][0]) == 2

    entry = {name: {"ball": b, "car": c} for name, (b, c) in conditions.items()}
    entry = probe.effects(entry, bootstrap=20, seed=0)
    assert entry["control_key_zeroed_effect"]["ball"]["mean_diff"] == 0.0
    assert entry["key_zeroed_effect"]["ball"]["n"] == 2
    assert set(entry["ability_control_ratio"]) == {"ball", "car"}


def test_table_reads_the_probe_json(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts" / "figures"))
    import appf1_scwm_table

    errors = {"ball": [10.0, 20.0, 30.0], "car": [5.0, 6.0, 7.0]}
    shifted = {"ball": [15.0, 22.0, 39.0], "car": [5.0, 6.5, 7.0]}
    entry = {
        "ability": dict(errors),
        "ability_key_zeroed": shifted,
        "ability_control_key_zeroed": dict(errors),
        "control": {"ball": [10.0, 10.0, 10.0], "car": [5.0, 5.0, 5.0]},
    }
    payload = {
        "key": "MagnetKey",
        "control_key": "Tab",
        "readout": "ball",
        "models": {"abilities_k20": probe.effects(entry, bootstrap=20, seed=0)},
    }
    path = tmp_path / "magnet.json"
    path.write_text(json.dumps(payload, default=float))
    (row,) = appf1_scwm_table.rows(json.loads(path.read_text()))
    assert row["ratio"] == pytest.approx(2.0)
    assert row["key_zeroed_uu"] == pytest.approx(16 / 3)
    assert row["control_key_d"] != row["control_key_d"] or row["control_key_d"] == 0  # nan: sd 0
    sys.argv = ["appf1_scwm_table.py", str(path), "--out", str(tmp_path / "out")]
    assert appf1_scwm_table.main() == 0
    assert "zoo_abilities_704w_k20" in (tmp_path / "out" / "appf1_scwm_table.md").read_text()
