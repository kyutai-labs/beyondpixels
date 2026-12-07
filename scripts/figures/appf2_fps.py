"""Appendix H.2: the frame-rate table, its paired contrasts, and the speed number.

    uv run python scripts/figures/appf2_fps.py --runs <appf2_fps log dir> --out outputs/appf2

Reads every `fps_quality.json` (scripts/eval_fps_quality.py, one per arm) and every
`bench_pwm_*.json` (scripts/bench/bench_efficiency.py) under --runs, and writes:

    appf2_fps.json   per arm: the mean and bootstrap CI of every metric at 1 / 5 / 10 / 30 s;
                     paired contrasts (`a - b` clip by clip, 95% bootstrap CI) of every arm
                     against f10_ctx4s and of the two context controls against their rate's
                     4 s arm; the one-step error at each arm's own step (not a cross-rate
                     quantity); batch-1 step latency per bench item against the 16.7 ms budget
    appf2_fps.md     the same as tables
    appf2_fps.png    l2_drift and ego/ball position error against horizon, one line per arm

GATE: the arms must have been scored on the same clips against the same ground truth. Every
eval writes a checksum of its decimated ground-truth positions per clip; they must agree across
arms to float precision, or the comparison is refused (the decimation is wrong somewhere).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from physical_world_model.fps_quality import HORIZONS_S, paired_contrast

TABLE_METRICS = (
    "l2_drift",
    "position_error_ego",
    "position_error_others",
    "position_error_ball",
    "accuracy_flags",
)
REFERENCE = "f10_ctx4s"
CONTROLS = {"f60_ctx80f": "f60_ctx4s", "f20_ctx240f": "f20_ctx4s"}  # control -> its 4 s twin
ORDER = ("f10_ctx4s", "f20_ctx4s", "f40_ctx4s", "f60_ctx4s", "f60_ctx80f", "f20_ctx240f")
BUDGET_MS = 1000.0 / 60.0


def load_arms(runs: Path) -> dict[str, dict]:
    arms = {}
    for path in sorted(runs.glob("**/fps_quality.json")):
        data = json.loads(path.read_text())
        assert data["arm"] not in arms, f"two evals of {data['arm']}: {path}"
        arms[data["arm"]] = data
    assert arms, f"no fps_quality.json under {runs}"
    return arms


def gate(arms: dict[str, dict]) -> dict:
    """Same clips and same decimated ground truth in every arm."""
    names = list(arms)
    clips = set(arms[names[0]]["per_clip"])
    for name in names[1:]:
        assert set(arms[name]["per_clip"]) == clips, f"{name} scored other clips"
    worst = 0.0
    for clip in clips:
        values = np.array([arms[n]["gt_position_checksum"][clip] for n in names])
        worst = max(worst, float(np.abs(values - values[0]).max() / max(abs(values[0]), 1.0)))
    assert worst < 1e-6, f"decimated ground truth differs across arms (rel. {worst:.2e})"
    return {"n_clips": len(clips), "arms": names, "gt_max_relative_difference": worst}


def per_clip(arm: dict, metric: str, key: str) -> dict[str, float]:
    return {c: v[metric][key] for c, v in arm["per_clip"].items() if key in v.get(metric, {})}


def contrasts(arms: dict[str, dict]) -> dict:
    pairs = [(name, REFERENCE) for name in arms if name != REFERENCE and REFERENCE in arms]
    pairs += [(c, twin) for c, twin in CONTROLS.items() if c in arms and twin in arms]
    out = {}
    for a, b in pairs:
        out[f"{a} - {b}"] = {
            metric: {
                f"{h:g}s": paired_contrast(
                    per_clip(arms[a], metric, f"{h:g}s"), per_clip(arms[b], metric, f"{h:g}s")
                )
                for h in HORIZONS_S
            }
            for metric in TABLE_METRICS
        }
    return out


def load_bench(runs: Path) -> list[dict]:
    rows = []
    for path in sorted(runs.glob("**/bench_pwm_*.json")):
        data = json.loads(path.read_text())
        batch_one = next((r for r in data.get("rows", []) if r.get("batch") == 1), None)
        # For the pwm stack a "latent frame" is one transition step.
        ms = None if batch_one is None else batch_one["ms_per_latent_frame"]
        rows.append(
            {
                "name": data["name"],
                "source": data.get("pwm"),
                "fps": data.get("fps"),
                "context_length": data.get("context_length"),
                "compile": data["compile"],
                "batch1": batch_one,
                "batch1_ms": ms,
                "within_60fps_budget": None if ms is None else bool(ms < BUDGET_MS),
            }
        )
    return rows


def markdown(arms: dict, table: dict, diffs: dict, bench: list[dict]) -> str:
    lines = ["## State quality at matched seconds (10 fps decimation, one drift space)", ""]
    for metric in TABLE_METRICS:
        lines += [f"### {metric}", "", "| arm | fps | context | " + " | ".join(
            f"{h:g} s" for h in HORIZONS_S) + " |", "|---" * (3 + len(HORIZONS_S)) + "|"]  # fmt: skip
        for name in table:
            a = arms[name]
            cells = [f"{table[name][metric][f'{h:g}s']['mean']:.4g}" for h in HORIZONS_S]
            lines.append(f"| {name} | {a['fps']} | {a['context_seconds']:.2f} s | " + " | ".join(cells) + " |")  # fmt: skip
        lines.append("")
    lines += ["## Paired contrasts (* = 95% CI excludes 0)", ""]
    for pair, metrics in diffs.items():
        cells = []
        for h in HORIZONS_S:
            c = metrics["l2_drift"][f"{h:g}s"]
            cells.append(f"{c['mean']:+.4f}{'*' if c['significant'] else ''}")
        lines.append(f"| {pair} | l2_drift | " + " | ".join(cells) + " |")
    lines += ["", "## One step at the arm's own rate (not a cross-rate quantity)", ""]
    for name in table:
        one = arms[name]["summary"]["one_step_l2_drift"]["native"]["mean"]
        lines.append(f"| {name} | {arms[name]['one_step_ms']:.1f} ms step | l2_drift {one:.5f} |")
    lines += ["", f"## Transition step latency, batch 1 (60 fps budget {BUDGET_MS:.1f} ms)", ""]
    for row in bench:
        lines.append(f"| {row['name']} | fps {row['fps']} | ctx {row['context_length']} | "
                     f"{row['batch1_ms']} ms | fits: {row['within_60fps_budget']} |")  # fmt: skip
    return "\n".join(lines) + "\n"


def plot(arms: dict, table: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = ("l2_drift", "position_error_ego", "position_error_ball")
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.2), constrained_layout=True)  # fmt: skip
    for ax, metric in zip(axes, panels):
        for name in table:
            means = [table[name][metric][f"{h:g}s"]["mean"] for h in HORIZONS_S]
            lo = [table[name][metric][f"{h:g}s"]["ci_lo"] for h in HORIZONS_S]
            hi = [table[name][metric][f"{h:g}s"]["ci_hi"] for h in HORIZONS_S]
            dashed = name in CONTROLS
            ax.plot(HORIZONS_S, means, marker="o", ls="--" if dashed else "-", label=name)
            ax.fill_between(HORIZONS_S, lo, hi, alpha=0.12)
        ax.set_xscale("log")
        ax.set_xticks(HORIZONS_S, [f"{h:g}" for h in HORIZONS_S])
        ax.set_xlabel("horizon (s of generated play)")
        ax.set_title(metric)
    axes[0].legend(fontsize=7)
    fig.savefig(path, dpi=160)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--runs", type=Path, required=True, help="The appf2_fps sweep's log dir")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    arms = load_arms(args.runs)
    arms = {n: arms[n] for n in sorted(arms, key=lambda n: ORDER.index(n) if n in ORDER else 99)}
    checks = gate(arms)
    table = {n: {m: a["summary"][m] for m in TABLE_METRICS} for n, a in arms.items()}
    diffs = contrasts(arms)
    bench = load_bench(args.runs)
    out = {
        "gate": checks,
        "horizons_s": list(HORIZONS_S),
        "arms": {
            n: {
                "fps": a["fps"],
                "context_seconds": a["context_seconds"],
                "checkpoint": a["checkpoint"],
                "metrics": table[n],
                "one_step": {
                    "step_ms": a["one_step_ms"],
                    **a["summary"]["one_step_l2_drift"]["native"],
                },
            }
            for n, a in arms.items()
        },
        "contrasts": diffs,
        "bench": bench,
        "budget_ms_60fps": BUDGET_MS,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "appf2_fps.json").write_text(json.dumps(out, indent=1))
    (args.out / "appf2_fps.md").write_text(markdown(arms, table, diffs, bench))
    plot(arms, table, args.out / "appf2_fps.png")
    print((args.out / "appf2_fps.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
