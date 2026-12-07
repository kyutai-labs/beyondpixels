"""Appendix G.4's table: RoLeSynth (driven by recorded keys) against the transition model, from the
json(s) `scripts/eval_rlsynth_as_wm.py` writes (sweeps/paper/appe4_rolesynth_as_wm.py).

    python scripts/figures/appe4_table.py <run dir>/rolesynth_as_wm.json [more.json ...] [--out t.json]

Prints, per json, the span-mean metrics of every generator, l2_drift at horizons in seconds, and
the paper's sentence: how much lower the model's l2_drift is than the engine's. The submitted claim
(20 fps transition model): 0.2277 vs 0.1946, the model 14.5 % lower.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

OLD = {"rlsynth": 0.2277, "model": 0.1946}
ROWS = ("rlsynth", "rlsynth_gains_1", "model_ego", "model_all")
SPAN = (
    ("l2_drift", "{:.4f}"),
    ("l2_drift_position", "{:.4f}"),
    ("l2_drift_velocity", "{:.4f}"),
    ("l2_drift_orientation", "{:.4f}"),
    ("l2_drift_angular_velocity", "{:.4f}"),
    ("l2_drift_boost", "{:.4f}"),
    ("position_error_ego", "{:.0f}"),
    ("position_error_cars", "{:.0f}"),
    ("position_error_ball", "{:.0f}"),
    ("accuracy_flags", "{:.3f}"),
)


def summarize(result: dict) -> dict:
    rows = result["generators"]
    model, engine = rows["model_ego"]["span"]["l2_drift"], rows["rlsynth"]["span"]["l2_drift"]
    return {
        "pads": result.get("pads"),
        "gains": result.get("gains"),
        "windows": rows["rlsynth"]["windows"],
        "l2_drift": {g: rows[g]["span"]["l2_drift"] for g in ROWS if g in rows},
        "model_lower_by": (engine - model) / engine,
        "engine_higher_by": (engine - model) / model,
        "old": {**OLD, "model_lower_by": (OLD["rlsynth"] - OLD["model"]) / OLD["rlsynth"]},
    }


def print_table(path: Path, result: dict) -> None:
    rows = {g: result["generators"][g] for g in ROWS if g in result["generators"]}
    print(f"\n{path}  ({result['fps']:g} fps, {result['context']} + {result['generate']} frames, "
          f"pads {result.get('pads')}, gains {result.get('gains')})")  # fmt: skip
    print(f"{'metric (span mean)':<28}" + "".join(f"{g:>17}" for g in rows))
    for key, fmt in SPAN:
        print(f"{key:<28}" + "".join(f"{fmt.format(r['span'].get(key, float('nan'))):>17}" for r in rows.values()))  # fmt: skip
    horizons = list(next(iter(rows.values()))["at_horizon"]["l2_drift"])
    print(f"\n{'l2_drift at horizon':<28}" + "".join(f"{g:>17}" for g in rows))
    for h in horizons:
        print(f"{h:<28}" + "".join(f"{r['at_horizon']['l2_drift'][h]:>17.4f}" for r in rows.values()))  # fmt: skip
    s = summarize(result)
    print(
        f"\nmodel (ego keys) l2_drift is {100 * s['model_lower_by']:.1f} % lower than the engine's "
        f"({s['l2_drift']['model_ego']:.4f} vs {s['l2_drift']['rlsynth']:.4f}; the engine's is "
        f"{100 * s['engine_higher_by']:.1f} % higher). Old: {100 * s['old']['model_lower_by']:.1f} % "
        f"lower ({OLD['model']} vs {OLD['rlsynth']})."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("results", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="write the summaries here as json")
    args = ap.parse_args()
    summaries = {}
    for path in args.results:
        result = json.loads(path.read_text())
        print_table(path, result)
        summaries[str(path)] = summarize(result)
    if args.out is not None:
        args.out.write_text(json.dumps(summaries, indent=1))


if __name__ == "__main__":
    main()
