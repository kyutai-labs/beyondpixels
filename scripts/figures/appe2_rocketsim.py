"""Appendix G.2 tables: RoLeSynth against RocketSim, and both against the recorded corpus.

Reads the jsons `scripts/rocketsim_validation/run_all.py` writes and prints three markdown
tables, also saved as <out>/appe2_tables.json:

  1. the ball-rollout decomposition (free flight vs after contact, 20 Hz vs 120 Hz rlsynth)
  2. per-quantity: corpus (the arbiter) vs RocketSim vs rlsynth
  3. minimum turn radius against speed

    uv run --no-sync python scripts/figures/appe2_rocketsim.py --run <run_all --out dir>

The rlsynth column is packages/rlsynth, the engine that made the paper's data (v6). The
pre-release validation measured an older, pre-v6 engine; the ball is identical between the
two, the car is not (v6 drives through held keys: a throttle curve that falls with speed, a
separate boost thrust, a 1000 uu/s jump). PRE_RELEASE_RLSYNTH below keeps the old engine's
numbers beside the new ones, so a reader can see which cells moved.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

# The pre-release engine's car column (measured by the original validation code on the
# pre-v6 engine). Only cells whose v6 value differs are listed.
PRE_RELEASE_RLSYNTH = {
    "boost_drain_per_s": 0.3179,
    "boost_accel_uu_s2": 1920.0,
    "throttle_top_speed_uu_s": 2199.0,
    "throttle_accel_at_150": 1600.0,
    "throttle_accel_at_1350": 1600.0,
    "jump_vz_20fps": 517.5,
    "turn_radius_uu": {
        "200": 55,
        "400": 112,
        "800": 363,
        "1400": 1189,
        "1800": 2158,
        "2300": 4011,
    },
}


def _load(run: Path, name: str):
    path = run / name
    return json.loads(path.read_text()) if path.exists() else None


def _bin(curve: dict, speed: float):
    """The value of a speed-binned curve (100 uu/s bins keyed by their lower edge)."""
    return curve.get(str(int(speed // 100) * 100))


def _pct(x, ref):
    return None if x is None or ref in (None, 0) else 100.0 * abs(x - ref) / abs(ref)


def _fmt(x, nd=4):
    if x is None:
        return "n/a"
    if isinstance(x, str):
        return x
    return f"{x:.{nd}g}" if abs(x) < 10 else f"{x:.1f}"


def rollout_table(rr: dict) -> list[dict]:
    rows = []
    for regime, key in (("no contact yet", "free"), ("after contact", "contact")):
        for t in (1, 3, 5):
            a, b = rr.get(f"{key}_t{t}s"), rr.get(f"{key}@120_t{t}s")
            if a is None:
                continue
            rows.append(
                {
                    "regime": regime,
                    "horizon_s": t,
                    "n": a["n"],
                    "rlsynth_20hz_median_uu": a["median_uu"],
                    "rlsynth_20hz_p90_uu": a["p90_uu"],
                    "rlsynth_20hz_max_uu": a["max_uu"],
                    "rlsynth_120hz_median_uu": b["median_uu"],
                    "rlsynth_120hz_p90_uu": b["p90_uu"],
                    "rlsynth_120hz_max_uu": b["max_uu"],
                }
            )
    return rows


def _boost_over_throttle(probe: dict) -> float:
    """(throttle+boost) - throttle at 1500-1900 uu/s, where the corpus plateau is. A throttle
    curve that never reaches a bin (RocketSim's stops at 1410) adds nothing there."""
    thr, boost = probe["accel_curve_throttle"], probe["accel_curve_boost"]
    return sum(_bin(boost, v) - (_bin(thr, v) or 0.0) for v in (1500, 1600, 1700, 1800)) / 4


def quantity_table(corpus: dict | None, rs: dict, rl: dict, fu: dict | None) -> list[dict]:
    rs_thr, rl_thr = rs["accel_curve_throttle"], rl["accel_curve_throttle"]
    rows = [
        ("gravity (uu/s^2)", "gravity", rs["gravity_const_uu_s2"], rl["gravity_const_uu_s2"]),
        ("ball drag (per s)", "drag", -rs["ball_drag_const"], rl["ball_drag_const"]),
        (
            "floor restitution",
            "floor",
            rs["floor_restitution_by_impact_speed"]["1000"],
            rl["ball_restitution_const"],
        ),
        (
            "wall restitution",
            "wall",
            rs["side_wall_restitution_by_impact_speed"]["1000"],
            rl["side_wall_restitution_by_impact_speed"]["1000"],
        ),
        ("ball resting z (uu)", "rest_z", rs["ball_rest_z_uu"], rl["ball_rest_z_uu"]),
        (
            "boost drain (tank/s)",
            "boost_drain",
            rs["boost_drain_frac_per_s"],
            rl["boost_drain_frac_per_s"],
        ),
        (
            # Both engines probed the same way (this cell used to be RocketSim's constant).
            "boost acceleration (uu/s^2)",
            "boost_accel",
            _boost_over_throttle(rs),
            _boost_over_throttle(rl),
        ),
        (
            "throttle-only top speed (uu/s)",
            "top_speed",
            rs["top_speed_throttle_uu_s"],
            rl["top_speed_throttle_uu_s"],
        ),
        ("throttle accel at 150 uu/s", "acc150", _bin(rs_thr, 150), _bin(rl_thr, 150)),
        ("throttle accel at 1350 uu/s", "acc1350", _bin(rs_thr, 1350), _bin(rl_thr, 1350)),
        (
            "jump v_z, 20 fps sample (uu/s)",
            "jump",
            # RocketSim brackets: a tapped jump vs a held one, read 50 ms in (followup.py)
            None
            if fu is None
            else (
                f"{fu['jump']['hold=False']['first_airborne_vz']:.0f}-"
                f"{fu['jump']['hold=True']['first_airborne_vz']:.0f}"
            ),
            rl["jump_vz_first_tick_uu_s"],
        ),
    ]
    corpus_vals = {}
    if corpus is not None:
        acc = corpus["ground_accel_by_speed"]
        plateau = [acc[str(v)]["p95"] for v in (1500, 1600, 1700, 1800)]
        zero_from = next(
            (int(k) for k, v in acc.items() if int(k) >= 1000 and v["p95_noboost"] == 0.0), None
        )
        corpus_vals = {
            "gravity": corpus["gravity_velocity_fit"].get("trimmed_5_95_mean"),
            "drag": corpus["ball_drag_per_s"].get("pooled_xy_median"),
            "floor": corpus["floor_restitution"]["corrected_median"],
            "wall": corpus["wall_restitution_xy"]["corrected_median"],
            "rest_z": corpus["ball_rest_z"]["median"],
            "boost_drain": corpus["boost_drain_per_s"]["mode_core_mean"],
            "boost_accel": sum(plateau) / len(plateau),
            "top_speed": f"no-boost p95 = 0 from {zero_from} uu/s",
            "acc150": acc["100"]["p95_noboost"],
            "acc1350": acc["1300"]["p95_noboost"],
            "jump": corpus["jump_vz_first_airborne"]["median"],
        }
    out = []
    for label, key, rs_v, rl_v in rows:
        c = corpus_vals.get(key)
        num = isinstance(c, float)
        out.append(
            {
                "quantity": label,
                "corpus": c,
                "rocketsim": rs_v,
                "rlsynth_v6": rl_v,
                "rocketsim_pct_off": _pct(rs_v, c) if num and not isinstance(rs_v, str) else None,
                "rlsynth_pct_off": _pct(rl_v, c) if num else None,
            }
        )
    return out


# The corpus bin (lower edge, 100 uu/s wide) the pre-release table reported under each "~speed"
# column; its numbers 109/206/295/559/859/1150 are these bins' radius at the p95 yaw rate.
CORPUS_TURN_BIN = {200: 100, 400: 400, 800: 800, 1400: 1300, 1800: 1800, 2300: 2200}


def turn_table(corpus: dict | None, rl: dict, fu: dict | None) -> list[dict]:
    """RocketSim's columns come from followup.py (24 ticks to settle, steer only and with the
    handbrake), as in the pre-release table; probe_rocketsim's own turn probe settles 6 ticks."""
    rows = []
    for v in (200, 400, 800, 1400, 1800, 2300):
        c = None
        if corpus is not None:
            b = corpus["yaw_rate_by_speed"].get(str(CORPUS_TURN_BIN[v]))
            c = None if b is None else b["radius_at_p95_uu"]
        rows.append(
            {
                "speed": v,
                "corpus_p95": c,
                "rocketsim_steer": None
                if fu is None
                else fu["turn"].get(str(v), {}).get("steer_radius_uu"),
                "rocketsim_handbrake": None
                if fu is None
                else fu["turn"].get(str(v), {}).get("handbrake_radius_uu"),
                "rlsynth_v6": rl["turn_by_speed[default(None)]"][str(v)]["radius_uu"],
                "rlsynth_pre_release": PRE_RELEASE_RLSYNTH["turn_radius_uu"].get(str(v)),
            }
        )
    return rows


# Table 11's rows: (label, physics_table.py key, the paper's RoSc / RocketSim / RoLeSynth cells)
TABLE6 = (
    ("gravity (uu/s^2)", "gravity", "-649.0 / -650.0 / -649.4"),
    ("gravity, drag-corrected", "gravity_dragcorr", "(new)"),
    ("air drag (1/s)", "air_drag", "0.0310 / 0.0300 / 0.0309"),
    ("floor restitution", "floor_restitution", "0.606 / 0.600 / 0.575"),
    ("floor restitution, naive", "floor_restitution_naive", "(new)"),
    ("floor tangential retention", "floor_tangential_retention", "(new)"),
    ("wall restitution", "wall_restitution", "0.600 / 0.600 / 0.582"),
    ("boost acceleration (uu/s^2)", "boost_accel", "991 / 992 / 1920"),
    ("top speed without boost (uu/s)", "throttle_top_speed", "~1410 / 1410 / 2199"),
    ("jump v_z, first 20 fps sample (uu/s)", "jump_vz", "316 / 310-357 / 518"),
    ("boost drain (tank/s)", "boost_drain", "0.333 / 0.333 / 0.318"),
    ("ball resting z (uu)", "ball_rest_z", ""),
    ("touch: ball elevation after (deg)", "touch_elevation_deg", ""),
    ("touches per car-minute", "touches_per_car_min", ""),
)


def table6(t6: dict, sources: list[str]) -> list[dict]:
    """physics_table.py's table6.json -> one row per constant, `value [lo, hi]` per source."""
    rows = []
    for label, key, paper in TABLE6:
        row = {"quantity": label, "paper": paper}
        for src in sources:
            e = t6.get(src, {}).get(key)
            if e is None or e["ci95"] is None:
                row[src] = "n/a"
            else:
                row[src] = f"{_fmt(e['value'])} [{_fmt(e['ci95'][0])}, {_fmt(e['ci95'][1])}]"
        rows.append(row)
    rows.append(
        {"quantity": "matches", "paper": "93 (as 372 episodes)"}
        | {s: str(t6[s]["n_matches"]) for s in sources if s in t6}
    )
    return rows


def _markdown(rows: list[dict]) -> str:
    keys = list(rows[0])
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r[k]) for k in keys) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True, help="the run_all.py --out directory")
    ap.add_argument("--out", type=Path, default=None, help="default: --run")
    a = ap.parse_args()
    out = a.out or a.run
    rr = _load(a.run, "out_random_rollouts.json")
    rs, rl = _load(a.run, "out_rocketsim.json"), _load(a.run, "out_rlsynth.json")
    fu, corpus = _load(a.run, "out_followup.json"), _load(a.run, "out_corpus_physics.json")
    tables = {
        "ball_rollouts": rollout_table(rr),
        "rate_control": _load(a.run, "out_rate_control.json"),
        "quantities": quantity_table(corpus, rs, rl, fu),
        "turn_radius": turn_table(corpus, rl, fu),
        "pre_release_rlsynth": PRE_RELEASE_RLSYNTH,
        "n_censored_back_wall": rr["n_censored_back_wall_leak"],
    }
    out.mkdir(parents=True, exist_ok=True)
    t6 = _load(a.run, "table6.json")
    if t6 is not None:
        sources = [
            s for s in ("rosc_train", "rocketsim_rosc_train", "v6_all_normal", "v6_zoo2") if s in t6
        ]
        sources += [s for s in t6 if s not in sources]
        tables["table6"] = table6(t6, sources)
    (out / "appe2_tables.json").write_text(json.dumps(tables, indent=1))
    print(f"Ball rollouts, {rr['n_rollouts']} draws, {rr['n_censored_back_wall_leak']} censored:")
    print(_markdown(tables["ball_rollouts"]))
    print("\nPer quantity (corpus is the arbiter):")
    print(_markdown(tables["quantities"]))
    print("\nMinimum turn radius (uu):")
    print(_markdown(tables["turn_radius"]))
    if "table6" in tables:
        print("\nTable 6, value [95% match-bootstrap CI] (physics_table.py):")
        print(_markdown(tables["table6"]))
    assert all(math.isfinite(r["rlsynth_20hz_median_uu"]) for r in tables["ball_rollouts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
