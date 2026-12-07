"""Appendix G.2's RocketSim validation still reproduces the pre-release numbers.

The engine-vs-engine ball comparison is deterministic (fixed seeds, no rng in the ball step), so the
ported scripts must give the pre-release outputs (the original validation outputs) to float precision. Skipped when the optional `rocketsim` extra is absent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from rlsynth import ENGINE

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts" / "rocketsim_validation"
sys.path.insert(0, str(SCRIPTS))


def test_stub_mesh_is_one_degenerate_triangle(tmp_path):
    from common import write_stub_mesh

    blob = (write_stub_mesh(tmp_path) / "soccar" / "stub.cmf").read_bytes()
    assert len(blob) == 56  # 2 counts + 3 indices + 3 vertices, no game geometry


def test_ball_rollouts_match_the_pre_release_run(tmp_path):
    pytest.importorskip("RocketSim")
    import probe_rocketsim
    import random_rollouts
    import rate_control

    rr = random_rollouts.run(tmp_path)
    assert rr["n_censored_back_wall_leak"] == 103
    assert (rr["n_free"], rr["n_contact"]) == (162, 124)
    assert rr["free_t1s"]["median_uu"] == pytest.approx(12.878063766094307, rel=1e-9)
    assert rr["free@120_t1s"]["median_uu"] == pytest.approx(0.42638745762597124, rel=1e-9)
    assert rr["contact_t3s"]["median_uu"] == pytest.approx(262.6240473955693, rel=1e-9)

    probe_rocketsim.run(tmp_path)
    rc = rate_control.run(tmp_path)
    assert rc["rlsynth as-shipped (20 Hz, fitted consts)"]["dp_1s"] == pytest.approx(
        13.901610309781496, rel=1e-9
    )
    assert rc["rlsynth at 20 Hz, RocketSim consts"]["dp_1s"] == pytest.approx(
        13.65111176053201, rel=1e-9
    )


@pytest.mark.skipif(
    ENGINE != "v6",
    reason="probe_rlsynth pins the v6 engine's numbers; v7's physics is re-measured by "
    "scripts/rocketsim_validation/physics_table.py (paper/measure)",
)
def test_rlsynth_probe_runs_on_the_v6_engine(tmp_path):
    import probe_rlsynth

    out = probe_rlsynth.run(tmp_path)
    assert not [k for k in out if k.startswith("ERROR")], out
    # Ball physics is the pre-release engine's, unchanged.
    assert out["ball_restitution_const"] == pytest.approx(0.5827879581151832)
    # A held "turn toward +y" is a +yaw turn, the same sign as RocketSim's steer = +1.
    assert out["target_left_sign_convention"] == "left(+yaw)"
    radius = out["turn_by_speed[default(None)]"]
    assert radius[400]["radius_uu"] < radius[1400]["radius_uu"] < radius[2300]["radius_uu"]
