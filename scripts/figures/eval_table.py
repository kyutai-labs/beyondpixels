"""Tables 1-3 from the evals' results files, mean +- spread over seeds, after checking that every
file scored the same clips.

    python scripts/figures/eval_table.py <t1_eval dir>/*/results.json <t1_dswm_eval dir>/*/results.jsonl

Reads `eval_physical_wm_renderer.py`'s results.json (sweeps/paper/t1_eval.py) and
`eval_dual_stream_noise_sweep.py`'s results.jsonl lines (t1_dswm_eval.py, appg_cache_noise.py).
A row is one model (a renderer eval's W&B name; a DSWM line's run name, mode and cache re-noise
levels), its value the mean over the seeds it was scored at and the spread their standard
deviation. Sampling noise alone moves gFID by ~0.01 and a neighbouring checkpoint by ~0.04, so a
gap within a few spreads is not a ranking. Fails, naming the files, if two of them scored
different clips; `--no-check-clips` skips that (files from before clips were recorded).
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

COLUMNS = (
    ("gfid", "gFID", "{:.2f}"),
    ("gfvd", "gFVD", "{:.1f}"),
    ("gfdd", "gFDD", "{:.1f}"),
    ("dino_l2_drift", "DINO L2 drift", "{:.3f}"),
    ("dino_cos_drift", "DINO cos drift", "{:.3f}"),
    ("gpsnr", "gPSNR", "{:.2f}"),
    # rmse_position pools every axis of the ball's and the four cars' positions; it is what the
    # paper printed as "Pos. RMSE (car positions)".
    ("rmse_position", "Pos. RMSE, ball + cars, per axis (uu)", "{:.0f}"),
    ("rmse_position_cars", "Pos. RMSE, cars only, per axis (uu)", "{:.0f}"),
    ("position_error_ball", "Ball pos. error, L2 (uu)", "{:.0f}"),
)


def rows(path: Path) -> list[dict]:
    """(label, seed, clips, metrics) of every result in one file."""
    if path.suffix == ".jsonl":
        out = []
        for line in path.read_text().splitlines():
            r = json.loads(line)
            levels = f"frame {r['noise_level']}, state {r['state_noise_level']}"
            out.append(dict(label=f"{r['wandb_name']} {r['mode']} ({levels})", metrics=r, **_id(r)))
        return out
    r = json.loads(path.read_text())
    return [dict(label=r["wandb_name"], metrics=r["metrics_video"] | r["metrics_wm"], **_id(r))]


def _id(result: dict) -> dict:
    return {"seed": result.get("seed"), "clips": result.get("clips")}


def check_same_clips(results: dict[Path, list[dict]]) -> int:
    """The number of clips every result scored, after asserting it is one and the same list."""
    scored = {path: row["clips"] for path, rs in results.items() for row in rs}
    missing = [str(p) for p, clips in scored.items() if clips is None]
    assert not missing, f"no clips recorded in {missing}; --no-check-clips to skip"
    first_path, first = next(iter(scored.items()))
    differ = [str(p) for p, clips in scored.items() if clips != first]
    assert not differ, f"{differ} scored other clips than {first_path}"
    return len(first)


def table(results: dict[Path, list[dict]]) -> list[str]:
    by_label: dict[str, dict[int, dict]] = defaultdict(dict)
    for rs in results.values():
        for row in rs:
            assert row["seed"] not in by_label[row["label"]], f"{row['label']}: seed twice"
            by_label[row["label"]][row["seed"]] = row["metrics"]
    columns = [c for c in COLUMNS if any(c[0] in m for s in by_label.values() for m in s.values())]
    lines = ["| model | seeds | " + " | ".join(name for _, name, _ in columns) + " |"]
    lines.append("|---" * (len(columns) + 2) + "|")
    for label, seeds in sorted(by_label.items()):
        cells = []
        for key, _, fmt in columns:
            values = [m[key] for m in seeds.values() if key in m]
            if not values:
                cells.append("")
                continue
            spread = statistics.stdev(values) if len(values) > 1 else 0.0
            cells.append(f"{fmt.format(statistics.mean(values))} ± {fmt.format(spread)}")
        lines.append(f"| {label} | {len(seeds)} | " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--no-check-clips", dest="check_clips", action="store_false")
    args = parser.parse_args()
    results = {path: rows(path) for path in args.results}
    if args.check_clips:
        print(f"All {len(results)} files scored the same {check_same_clips(results)} clips.\n")
    print("\n".join(table(results)))


if __name__ == "__main__":
    main()
