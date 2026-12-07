"""Figure 3 (and the Sec 4.1 efficiency ratios) from the paper sweeps' result files.

    python scripts/figures/fig3.py \\
        --eval-dir $LOG_ROOT/fig3_eval_30s --bench-dir $LOG_ROOT/efficiency \\
        --output-dir figures/fig3

Reads every `results.json` under --eval-dir (sweeps/paper/fig3_eval_30s.py: one per arm and
horizon, the arm read from its W&B name `paper-fig3-eval-<scwm|vwm>-<W>w` or `...-gt-states`)
and every `bench_*.json` under --bench-dir (sweeps/paper/efficiency.py), and writes

    fig3.pdf / fig3.png     left: gFID against rollout horizon (30 s, per 3 s window), one
                            line per size, lighter = smaller, SCWM blue, VWM orange, the
                            ground-truth-states renderer dashed; right: gFID at 30 s, latency
                            at batch 1 and weights (GB), each against world-model params
    fig3_data.json          every number plotted
    table4.json             every metric of every rung at the 12 s horizon (Table 6)
    efficiency.json         the Sec 4.1 ratios: SCWM vs VWM latency at batch 1, cost per
                            player at the largest batch that ran, the compiled transition step
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

SCWM_COLOR = "#2a78d6"  # categorical slot 1 (blue)
VWM_COLOR = "#eb6834"  # categorical slot 2 (orange)
GT_COLOR = "#6b6b68"
VIDEO_FPS = 20
NAME = re.compile(r"paper-fig3-eval-(?:(scwm|vwm)-(\d+)w|(gt-states))")


def shade(color: str, rank: float) -> tuple[float, float, float]:
    """rank 0 (smallest) light ... 1 (largest) the full color: lighter = smaller."""
    mix = 0.65 * (1 - rank)
    return tuple(c + (1 - c) * mix for c in to_rgb(color))


def load_evals(eval_dir: Path) -> dict[tuple[str, int, int], dict]:
    """(stack, width, rollout_generate) -> results.json; width 0 for the GT control."""
    evals = {}
    for path in sorted(eval_dir.rglob("results.json")):
        result = json.loads(path.read_text())
        match = NAME.fullmatch(str(result.get("wandb_name", "")))
        if match is None:
            continue
        stack, width = ("gt", 0) if match.group(3) else (match.group(1), int(match.group(2)))
        horizon = int(result["metrics"]["rollout_generate"])
        evals[(stack, width, horizon)] = result
    return evals


def load_bench(bench_dir: Path) -> list[dict]:
    """The paper's eager/compile items; the speedups arm's extra modes (an item "mode":
    eager_legacy, graphs), decoder-kv-cache items ("decode") and the latency study's sampler
    steps ("sampler_steps") are priced apart and skipped."""
    items = [json.loads(p.read_text()) for p in sorted(bench_dir.rglob("bench_*.json"))
             if not p.name.endswith(".error.json")]  # fmt: skip
    return [i for i in items if not {"mode", "decode", "sampler_steps"} & i.keys()]


def bench_row(bench: list[dict], stack: str, width: int, compiled: bool) -> dict | None:
    """The random-init ladder item of a stack at a width."""
    for item in bench:
        if (item["stack"], item.get("width"), item["compile"], item.get("ladder")) == (
            stack, width, compiled, True,
        ):  # fmt: skip
            return item
    return None


def weights_gb(item: dict) -> float:
    """All weights a stack serves with, bf16: world model (+ renderer) + codec."""
    return sum(part["gb_bf16"] for key, part in item["weights"].items() if key != "codec_decoder")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--bench-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=600, help="Figure horizon, frames")
    parser.add_argument("--table-horizon", type=int, default=240, help="Table 6, frames")
    parser.add_argument("--compiled", action="store_true", help="Latency from compiled items")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    evals = load_evals(args.eval_dir)
    bench = load_bench(args.bench_dir)
    data: dict = {"curves": {}, "sizes": {}}

    fig, axes = plt.subplots(
        1, 4, figsize=(16, 3.6), gridspec_kw={"width_ratios": [2, 1, 1, 1]}, layout="constrained"
    )
    left, gfid_ax, latency_ax, weights_ax = axes
    for stack, color, label in (("scwm", SCWM_COLOR, "SCWM"), ("vwm", VWM_COLOR, "VWM")):
        widths = sorted(w for s, w, h in evals if s == stack and h == args.horizon)
        points = []
        for i, width in enumerate(widths):
            metrics = evals[(stack, width, args.horizon)]["metrics_video"]
            curve = sorted(
                (int(k.removeprefix("gfid_at_")), v)
                for k, v in metrics.items()
                if k.startswith("gfid_at_")
            )
            data["curves"][f"{stack}_{width}"] = curve
            rank = i / max(1, len(widths) - 1)
            if curve:
                left.plot(
                    [f / VIDEO_FPS for f, _ in curve], [v for _, v in curve], color=shade(color, rank),
                    linewidth=2, marker="o", markersize=4,
                    label=f"{label} {width}w" if i in (0, len(widths) - 1) else None,
                )  # fmt: skip
            item = bench_row(bench, "scwm" if stack == "scwm" else "vwm", width, args.compiled)
            pwm_item = bench_row(bench, "pwm", width, args.compiled) if stack == "scwm" else None
            params = (item or pwm_item or {}).get("wm_params")
            last = curve[-1][1] if curve else metrics.get("gfid")
            size = {
                "width": width,
                "params": params,
                "gfid_end": last,
                "latency_ms_batch1": item["rows"][0]["ms_per_latent_frame"] if item else None,
                "weights_gb": weights_gb(item) if item else None,
            }
            data["sizes"][f"{stack}_{width}"] = size
            points.append(size)
        for ax, key in ((gfid_ax, "gfid_end"), (latency_ax, "latency_ms_batch1"),
                        (weights_ax, "weights_gb")):  # fmt: skip
            xy = [(p["params"] / 1e6, p[key]) for p in points if p["params"] and p[key] is not None]
            if xy:
                ax.plot(*zip(*xy), color=color, linewidth=2, marker="o", markersize=6, label=label)
    gt = evals.get(("gt", 0, args.horizon))
    if gt is not None:
        curve = sorted(
            (int(k.removeprefix("gfid_at_")), v)
            for k, v in gt["metrics_video"].items()
            if k.startswith("gfid_at_")
        )
        data["curves"]["gt_states"] = curve
        if curve:
            left.plot([f / VIDEO_FPS for f, _ in curve], [v for _, v in curve], color=GT_COLOR,
                      linestyle="--", linewidth=2, label="ground-truth states")  # fmt: skip
            gfid_ax.axhline(curve[-1][1], color=GT_COLOR, linestyle="--", linewidth=1)

    left.set(xlabel="rollout horizon (s)", ylabel="gFID", title="gFID over a 30 s rollout")
    left.legend(frameon=False, fontsize=8)
    gfid_ax.set(ylabel=f"gFID at {args.horizon / VIDEO_FPS:.0f} s")
    latency_ax.set(ylabel=f"ms per frame, batch 1{' (compiled)' if args.compiled else ''}")
    weights_ax.set(ylabel="weights (GB, bf16)")
    for ax in (gfid_ax, latency_ax, weights_ax):
        ax.set(xscale="log", xlabel="world-model params (M)")
        ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.25, linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.output_dir / "fig3.pdf")
    fig.savefig(args.output_dir / "fig3.png", dpi=200)
    (args.output_dir / "fig3_data.json").write_text(json.dumps(data, indent=1))

    table4 = {
        f"{stack}_{width}" if stack != "gt" else "gt_states": result["metrics_video"]
        | {f"wm/{k}": v for k, v in (result.get("metrics_wm") or {}).items()}
        for (stack, width, horizon), result in sorted(evals.items())
        if horizon == args.table_horizon
    }
    (args.output_dir / "table4.json").write_text(json.dumps(table4, indent=1))
    (args.output_dir / "efficiency.json").write_text(json.dumps(efficiency(bench), indent=1))
    print(f"wrote {args.output_dir}")


def efficiency(bench: list[dict]) -> dict:
    """The Sec 4.1 numbers, per compile mode: batch-1 latency of every SCWM and VWM item and
    their ratios, the cheapest per-player cost each reached (largest batch that ran), and
    the transition step alone."""
    out: dict = {}
    for compiled in (False, True):
        mode = "compile" if compiled else "eager"
        items = [i for i in bench if i["compile"] == compiled and i.get("rows")]

        def key(i: dict) -> str:
            return f"{i['stack']}_{i.get('width')}" + ("" if i.get("ladder") else "_trained")

        batch1 = {key(i): i["rows"][0]["ms_per_latent_frame"] for i in items}
        per_player = {
            key(i): min(r["ms_per_latent_frame_per_player"] for r in i["rows"]) for i in items
        }
        max_players = {key(i): i["rows"][-1]["players"] for i in items}
        scwm = {k: v for k, v in batch1.items() if k.startswith("scwm")}
        vwm = {k: v for k, v in batch1.items() if k.startswith("vwm")}
        out[mode] = {
            "ms_per_latent_frame_batch1": batch1,
            "ms_per_latent_frame_per_player_best": per_player,
            "players_at_largest_batch": max_players,
            "transition_step_ms_batch1": {k: v for k, v in batch1.items() if k.startswith("pwm")},
            "vwm_over_scwm_batch1": {f"{v}/{s}": vwm[v] / scwm[s] for v in vwm for s in scwm},
            "vwm_over_scwm_per_player": {
                f"{v}/{s}": per_player[v] / per_player[s] for v in vwm for s in scwm
            },
        }
    return out


if __name__ == "__main__":
    main()
