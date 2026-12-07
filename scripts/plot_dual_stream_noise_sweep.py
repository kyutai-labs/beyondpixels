"""Heatmaps over (noise_level, state_noise_level) from `eval_dual_stream_noise_sweep.py` outputs.

Each panel is on its own colour scale (one per metric across runs with --shared-scale), darker
is better. With both noise levels swept: one row
per run, one column per metric, a 2D grid per panel. With a single noise_level: one row per run,
one column per metric, a strip over state_noise_level per panel. A run is a results file or a
directory of them (one per array task).

    python scripts/plot_dual_stream_noise_sweep.py run_a/ run_b/ --labels A B --output heatmaps.png
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

METRICS = ["rmse_position", "gfdd", "dino_cos_drift", "gpsnr"]
HIGHER_IS_BETTER = {"gpsnr", "accuracy_flags"}
METRIC_NAMES = {
    "rmse_position": "Position RMSE",
    "rmse_velocity": "Velocity RMSE",
    "rmse_orientation": "Orientation RMSE",
    "gfid": "gFID",
    "position_error_ball": "Ball position error",
    "gfdd": "gFDD",
    "gpsnr": "PSNR",
    "dino_cos_drift": "DINO drift",
    "dino_l2_drift": "DINO L2 drift",
}


def load(path: Path, mode: str) -> tuple[str, list[dict]]:
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    lines = [line for f in files for line in f.read_text().splitlines() if line.strip()]
    rows = [json.loads(line) for line in lines]
    rows = [r for r in rows if r["mode"] == mode]
    return rows[0]["wandb_name"], rows


def grid(
    rows: list[dict], metric: str, all_rows: list[dict] | None = None
) -> tuple[list[float], list[float], np.ndarray]:
    """(noise levels, state noise levels, values), on the levels any of `all_rows` has."""
    all_rows = all_rows or rows
    noise = sorted({r["noise_level"] for r in all_rows})
    state_noise = sorted({r["state_noise_level"] for r in all_rows})
    values = np.full((len(state_noise), len(noise)), np.nan)
    for r in rows:
        values[state_noise.index(r["state_noise_level"]), noise.index(r["noise_level"])] = r[metric]
    return noise, state_noise, values


def draw(
    fig,
    ax,
    values: np.ndarray,
    metric: str,
    colorbar: bool = True,
    scale: tuple[float, float] | None = None,
):
    """`values` as a heatmap with its cells labelled, darker is better; on its own scale unless
    `scale` gives (vmin, vmax)."""
    vmin, vmax = scale or (np.nanmin(values), np.nanmax(values))
    lower_is_better = metric not in HIGHER_IS_BETTER
    cmap = "Blues_r" if lower_is_better else "Blues"
    im = ax.imshow(values, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    for (y, x), v in np.ndenumerate(values):
        if np.isnan(v):
            continue
        shade = (v - vmin) / max(vmax - vmin, 1e-12)
        dark = (1 - shade if lower_is_better else shade) > 0.55
        ax.text(
            x, y, f"{v:.4g}", ha="center", va="center", fontsize=8,
            color="white" if dark else "#1a1a1a",
        )  # fmt: skip
    ax.spines[:].set_visible(False)
    if colorbar:
        fig.colorbar(im, ax=ax, shrink=0.9)
    return im


def metric_scales(
    rows: list[dict], metrics: list[str], shared: bool
) -> dict[str, tuple[float, float] | None]:
    """Per metric, the (vmin, vmax) every run is drawn on, or None for a scale per panel."""
    if not shared:
        return dict.fromkeys(metrics)
    return {m: (min(r[m] for r in rows), max(r[m] for r in rows)) for m in metrics}


def plot_grids(runs: list[tuple[str, list[dict]]], metrics: list[str], shared: bool):
    all_rows = [r for _, rows in runs for r in rows]
    scales = metric_scales(all_rows, metrics, shared)
    fig, axes = plt.subplots(
        len(runs),
        len(metrics),
        figsize=(4.6 * len(metrics), 3.6 * len(runs)),
        squeeze=False,
        constrained_layout=True,
    )
    fig.get_layout_engine().set(h_pad=0.125)
    for i, (name, rows) in enumerate(runs):
        for j, metric in enumerate(metrics):
            noise, state_noise, values = grid(rows, metric, all_rows)
            ax = axes[i, j]
            draw(fig, ax, values, metric, scale=scales[metric])
            ax.set_xticks(range(len(noise)), [f"{x:g}" for x in noise])
            ax.set_yticks(range(len(state_noise)), [f"{y:g}" for y in state_noise])
            ax.set_xlabel("Video noise level")
            ax.set_ylabel("State noise level")
            ax.set_title(f"{name} - {METRIC_NAMES.get(metric, metric)}", fontsize=10)
    return fig


def plot_columns(runs: list[tuple[str, list[dict]]], metrics: list[str], noise_level: float):
    """One panel per metric, one column per run, state_noise_level going up; each panel on one
    scale across runs."""
    fig, axes = plt.subplots(
        1, len(metrics), figsize=(1.0 * len(runs) * len(metrics) + 1.5, 4.2), squeeze=False,
        constrained_layout=True,
    )  # fmt: skip
    fig.suptitle(f"Video noise level {noise_level:g}; darker is better")
    all_rows = [r for _, rows in runs for r in rows]
    for j, metric in enumerate(metrics):
        columns = [grid(rows, metric, all_rows) for _, rows in runs]
        state_noise = columns[0][1]
        values = np.concatenate([v for _, _, v in columns], axis=1)
        ax = axes[0, j]
        im = draw(fig, ax, values, metric, colorbar=False)
        ax.set_title(METRIC_NAMES.get(metric, metric), fontsize=10)
        ax.set_xticks(range(len(runs)), [name for name, _ in runs])
        ax.tick_params(axis="x", length=0)
        if j == 0:
            ax.set_yticks(range(len(state_noise)), [f"{y:g}" for y in state_noise])
            ax.set_ylabel("State noise level")
        else:
            ax.set_yticks([])
        fig.colorbar(im, ax=ax, location="bottom", shrink=0.9)
    return fig


def plot_strips(
    runs: list[tuple[str, list[dict]]], metrics: list[str], noise_level: float, shared: bool
):
    fig, axes = plt.subplots(
        len(runs),
        len(metrics),
        figsize=(3.6 * len(metrics), 0.95 * len(runs) + 1.0),
        squeeze=False,
        constrained_layout=True,
    )
    scope = "each metric on one scale across runs" if shared else "each panel on its own scale"
    fig.suptitle(f"Video noise level {noise_level:g}; {scope}, darker is better")
    all_rows = [r for _, rows in runs for r in rows]
    scales = metric_scales(all_rows, metrics, shared)
    for i, (name, rows) in enumerate(runs):
        for j, metric in enumerate(metrics):
            _, state_noise, values = grid(rows, metric, all_rows)
            ax = axes[i, j]
            im = draw(fig, ax, values.T, metric, colorbar=False, scale=scales[metric])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(METRIC_NAMES.get(metric, metric), fontsize=10)
            if i == len(runs) - 1:
                ax.set_xticks(range(len(state_noise)), [f"{x:g}" for x in state_noise])
                ax.set_xlabel("State noise level")
            else:
                ax.set_xticks([])
            if j == 0:
                ax.set_ylabel(name, fontsize=10, rotation=0, ha="right", va="center")
            if shared and i == len(runs) - 1:
                fig.colorbar(im, ax=axes[:, j].tolist(), location="bottom", shrink=0.8)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", default="predict_joint")
    parser.add_argument("--metrics", nargs="+", default=METRICS)
    parser.add_argument("--labels", nargs="+", help="one name per run, in place of its wandb name")
    parser.add_argument("--shared-scale", action="store_true")
    parser.add_argument(
        "--vertical", action="store_true", help="with a single noise_level, runs as columns"
    )
    parser.add_argument("--drop-state-noise", type=float, nargs="+", default=[])
    args = parser.parse_args()

    runs = [load(p, args.mode) for p in args.results]
    if args.labels:
        assert len(args.labels) == len(runs), "need one label per run"
        runs = [(label, rows) for label, (_, rows) in zip(args.labels, runs)]
    runs = [
        (name, [r for r in rows if r["state_noise_level"] not in args.drop_state_noise])
        for name, rows in runs
    ]
    noise_levels = {r["noise_level"] for _, rows in runs for r in rows}
    if len(noise_levels) == 1 and args.vertical:
        fig = plot_columns(runs, args.metrics, noise_levels.pop())
    elif len(noise_levels) == 1:
        fig = plot_strips(runs, args.metrics, noise_levels.pop(), args.shared_scale)
    else:
        fig = plot_grids(runs, args.metrics, args.shared_scale)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=130)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
