"""The Figure 5 analysis scripts on tiny CPU inputs: the data-statistics audit on real RoLeSynth
output, the counterfactual scorer on hand-built rollouts, and the figure's normalisation."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "figures"))

import audit_profile_bias  # noqa: E402
import e1_input_matters  # noqa: E402
import fig4  # noqa: E402

rlsynth = pytest.importorskip("rlsynth")


def test_audit_collects_and_reports_rlsynth(tmp_path):
    from rlsynth.shards import pack
    from rlsynth.sim.run import generate_many
    from rlsynth.world_profile import variants

    states = tmp_path / "states"
    generate_many(str(states), world=variants.load("ground_truth"), game_profile="all_normal",
                  n=3, duration_s=40.0, seed0=1)  # fmt: skip
    assert pack.main(["--states", str(states), "--out", str(tmp_path / "shards")]) == 0
    bank, out = tmp_path / "bank.npz", tmp_path / "report.json"
    argv = [sys.executable, str(SCRIPTS / "audit_profile_bias.py")]
    subprocess.run(argv + ["collect", "--index", str(tmp_path / "shards" / "index.json"),
                           "--matches", "0", "--workers", "1", "--out", str(bank)], check=True)  # fmt: skip
    subprocess.run(argv + ["report", "--source", f"all_normal={bank}", "--out-json", str(out)],
                   check=True)  # fmt: skip
    report = json.loads(out.read_text())
    m = report["metrics"]["all_normal"]
    assert m["matches"] == 3 and m["kickoffs"] >= 3 and 0 <= m["kickoff_all4_frac_go"] <= 1
    assert set(report["flatness"]["all_normal"]) == {"0.25", "0.50", "1.00"}
    left = fig4.datasize(report)
    assert set(left) == set(fig4.LEFT_STATS)


def _rollouts(path: Path, speed: float) -> None:
    """Two clips, each with the ball still on the centre spot at frame 0 and car 0 at the
    kickoff spawn, moving toward the centre at `speed` uu/frame."""
    from data.physical_states import PhysicalStateSpec
    from physical_world_model.viz import FieldIndices

    names = PhysicalStateSpec(["cars.is_local"]).field_names
    idx = FieldIndices(names, n_players=4)
    t = 60
    clip = np.zeros((t, len(names)), np.float32)
    for car in range(4):
        clip[:, idx.cars[car]["location"][:2]] = [3000.0 + 500 * car, 3000.0]
    start = np.array([-2048.0, -2560.0])
    path_xy = start - np.outer(np.arange(t), start / np.linalg.norm(start)) * speed
    clip[:, idx.cars[0]["location"][:2]] = path_xy
    clip[3:, idx.ball["location"][:2]] = 500.0  # the ball leaves the spot: one kickoff at 0
    gen = np.stack([clip, clip])
    path.mkdir(parents=True)
    np.savez(path / "rollouts_rank0.npz", gen=gen, gt=gen, field_names=np.array(names),
             sample=np.zeros(2, np.int32))  # fmt: skip


def test_counterfactual_scorer_writes_json(tmp_path, monkeypatch):
    _rollouts(tmp_path / "recorded", speed=30.0)  # 40 frames x 30 uu = 1200 > 400: rushes
    _rollouts(tmp_path / "none", speed=0.0)
    out = tmp_path / "results.json"
    monkeypatch.setattr(sys, "argv", ["e1", "--root", str(tmp_path), "--variant",
                                      "recorded=recorded none=none", "--bootstrap", "20",
                                      "--label", "x", "--out-json", str(out)])  # fmt: skip
    assert e1_input_matters.main() == 0
    got = json.loads(out.read_text())
    assert got["label"] == "x"
    assert got["variants"]["recorded"]["committed"] == 1.0
    assert got["variants"]["none"]["committed"] == 0.0
    assert got["paired"]["recorded-none"]["committed"] == 1.0
    middle = fig4.kickoff(None, got, "v6")
    assert middle["model"]["original"]["rate"] == 1.0


def test_transfer_normalises_by_the_specialist_and_takes_the_worst_source():
    keys = ["delta/position_error_ego", "delta/frechet_distance", *fig4.BEHAVIOUR]
    cells = {(m, s): dict.fromkeys(keys, 1.0) for m in fig4.MODELS for s in fig4.SOURCES}
    cells["rosc", "synth_zoo"]["delta/position_error_ball"] = 5.8
    cells["rosc_synth_zoo", "synth_rosc"]["delta/position_error_ego"] = 1.1
    cells["rosc_synth_zoo", "synth_rosc"]["delta/frechet_distance"] = 1.6
    cells["synth_zoo", "synth_zoo"]["delta/position_error_others"] = 2.0  # the specialist
    ego = fig4.transfer(cells, "ego", "max")
    assert ego["rosc"]["behaviour"] == pytest.approx(5.8)
    assert ego["rosc_synth_zoo"]["physics"] == pytest.approx(1.1)
    assert ego["synth_zoo"]["behaviour"] == pytest.approx(1.0)  # 1x at home by construction
    assert fig4.transfer(cells, "frechet", "max")["rosc_synth_zoo"]["physics"] == pytest.approx(1.6)
    # a non-specialist on SynthZoo is scored against the specialist's 2.0
    assert ego["rosc"]["per_source"]["synth_zoo"]["delta/position_error_others"] == 0.5
    assert audit_profile_bias.COMMIT_UU == 400.0
