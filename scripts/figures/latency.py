"""The latency and memory study (sweeps/paper/latency.py) from bench_efficiency.py's JSONs.

    python scripts/figures/latency.py --bench-dir $LOG_ROOT/latency \\
        --output-dir figures/latency

Reads every `bench_*.json` under --bench-dir (one run dir per arm) and writes

    latency.csv        one row per item and run: batch-1 latency of one 0.1 s step (host wall
                       clock: mean, std, p50, p90, p99, min, max; GPU time), every component's
                       and cache-append lap's mean, prefill and compile time, memory (weights,
                       kv cache, workspace, peak allocated and reserved), real-time capacity
                       (players per GPU at <= 100 ms per step, by mean and by p99), ms and GB
                       per player at the largest batch, and the compiled-vs-eager max abs diff
    latency.md         the same as a table, then the interference control (an item alone on its
                       node against the 8-rank layout) and the run-to-run spread across nodes
    latency_vs_batch.png, memory_vs_batch.png, latency_vs_width.png

Real-time capacity is read off the doubling batch sweep, so it is a power-of-two lower bound.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REALTIME_MS = 100.0  # one step is 0.1 s of play
COLORS = {"pwm": "#7b5ea7", "scwm": "#2a78d6", "vwm": "#eb6834", "dswm": "#2ca25f"}
STYLES = {"eager": "--", "compile": "-", "graphs": ":", "eager_legacy": "-."}
TABLE = ("run", "name", "params_m", "p50", "p90", "p99", "mean", "std", "gpu_mean", "prefill_ms",
         "compile_s", "weights_gb", "cache_gb", "workspace_gb", "peak_gb", "realtime_players_p99",
         "max_players", "ms_per_player_at_max", "gb_per_player_at_max", "max_abs_diff")  # fmt: skip


def mode_of(item: dict) -> str:
    return item.get("mode", "compile" if item["compile"] else "eager")


def model_of(item: dict) -> str:
    """`w<width>` for a random-init ladder rung, `table1` for the trained model, plus the
    sampler-step and decode variants."""
    label = f"w{item.get('width')}" if item.get("ladder") else "table1"
    if item.get("sampler_steps"):
        label += f"_s{item['sampler_steps']}"
    return label + ("_deckv" if item.get("decode") == "kv_cache" else "")


def load(bench_dir: Path) -> list[dict]:
    items = []
    for path in sorted(bench_dir.rglob("bench_*.json")):
        if path.name.endswith(".error.json"):
            continue
        item = json.loads(path.read_text())
        if item.get("rows"):
            items.append(item | {"run": str(path.parent.relative_to(bench_dir))})
    return items


def realtime_players(rows: list[dict], stat: str) -> int:
    ok = [r["players"] for r in rows if r["latency_ms"]["total"][stat] <= REALTIME_MS]
    return max(ok, default=0)


def record(item: dict) -> dict:
    rows, first = item["rows"], item["rows"][0]
    last = rows[-1]
    total = first["latency_ms"]["total"]
    weights_gb = sum(w["gb_stored"] for k, w in item["weights"].items() if k != "codec_decoder")
    diffs = [v["max_abs_diff"] for v in item.get("equivalence", {}).values()]
    out = {
        "run": item["run"],
        "name": item["name"],
        "stack": item["stack"],
        "mode": mode_of(item),
        "model": model_of(item),
        "width": item.get("width"),
        "params_m": round(item["wm_params"] / 1e6, 1),
        "host": item.get("env", {}).get("host"),
        "active_ranks": item.get("env", {}).get("active_ranks"),
        **{k: total[k] for k in ("p50", "p90", "p99", "mean", "std", "min", "max")},
        "gpu_mean": first["latency_ms"]["gpu_total"]["mean"],
        "prefill_ms": first["prefill_ms"],
        "compile_s": max(0.0, first["first_step_ms"] - first["prefill_ms"]) / 1000,
        "weights_gb": weights_gb,
        "cache_gb": first["cache_gb"],
        "workspace_gb": first["workspace_gb"],
        "peak_gb": first["peak_gb"],
        "peak_reserved_gb": first["peak_reserved_gb"],
        "realtime_players_mean": realtime_players(rows, "mean"),
        "realtime_players_p99": realtime_players(rows, "p99"),
        "max_players": last["players"],
        "ms_per_player_at_max": last["ms_per_latent_frame_per_player"],
        "gb_per_player_at_max": last["peak_gb"] / last["players"],
        "cache_gb_per_player_at_max": last["cache_gb"] / last["players"],
        "max_abs_diff": max(diffs) if diffs else None,
        "stopped": item.get("stopped"),
    }
    for name, stats in first["latency_ms"].items():
        if name not in ("total", "gpu_total"):
            out[f"ms_{name}"] = stats["mean"]
    return out


def fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.3g}" if abs(value) < 100 else f"{value:.0f}"
    return "" if value is None else str(value)


def markdown(records: list[dict]) -> str:
    components = sorted(
        {k for r in records for k in r if k.startswith("ms_")} - {"ms_per_player_at_max"}
    )
    columns = [*TABLE[:2], *components, *TABLE[2:]]
    lines = ["## Batch 1, per step (ms), memory (GB), capacity", "",
             "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]  # fmt: skip
    for r in sorted(records, key=lambda r: (r["stack"], r["model"], r["mode"], r["run"])):
        lines.append("| " + " | ".join(fmt(r.get(c)) for c in columns) + " |")

    by_name: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_name[r["name"]].append(r)
    lines += ["", "## Interference: alone on the node against the 8-rank layout (batch-1 p50)", "",
              "| name | alone | shared | shared / alone |", "|---|---|---|---|"]  # fmt: skip
    for name, group in sorted(by_name.items()):
        alone = [r["p50"] for r in group if r["active_ranks"] == 1]
        shared = [r["p50"] for r in group if (r["active_ranks"] or 0) > 1]
        if alone and shared:
            a, s = statistics.mean(alone), statistics.mean(shared)
            lines.append(f"| {name} | {a:.3f} | {s:.3f} | {s / a:.3f} |")
    lines += ["", "## Run-to-run spread across nodes (batch-1 p50, shared layout)", "",
              "| name | per host | (max - min) / mean |", "|---|---|---|"]  # fmt: skip
    for name, group in sorted(by_name.items()):
        shared = [r for r in group if (r["active_ranks"] or 0) > 1]
        if len({r["host"] for r in shared}) > 1:
            values = [r["p50"] for r in shared]
            hosts = ", ".join(f"{r['host']} {r['p50']:.3f}" for r in shared)
            spread = (max(values) - min(values)) / statistics.mean(values)
            lines.append(f"| {name} | {hosts} | {spread:.3f} |")
    return "\n".join(lines) + "\n"


def headline(items: list[dict]) -> list[dict]:
    """The trained models' plain items, one per (stack, mode): the first run that has it."""
    seen, out = set(), []
    for item in items:
        key = (item["stack"], mode_of(item))
        if model_of(item) == "table1" and key not in seen:
            seen.add(key)
            out.append(item)
    return out


def plot_batch(items: list[dict], key: str, ylabel: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for item in headline(items):
        rows = item["rows"]
        ax.plot([r["players"] for r in rows], [r[key] for r in rows],
                color=COLORS.get(item["stack"]), linestyle=STYLES.get(mode_of(item), "-"),
                marker="o", markersize=3, label=f"{item['stack']} {mode_of(item)}")  # fmt: skip
    if key == "ms_per_latent_frame":
        ax.axhline(REALTIME_MS, color="#6b6b68", linewidth=1, linestyle=":")
    ax.set(xscale="log", yscale="log", xlabel="players per GPU", ylabel=ylabel)
    finish(ax, fig, path)


def plot_width(items: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    lines: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    for item in items:
        if item.get("ladder") and item["stack"] in ("pwm", "scwm") and model_of(item)[0] == "w":
            point = (item["width"], item["rows"][0]["latency_ms"]["total"]["p50"])
            lines[(item["stack"], mode_of(item))].append(point)
    for (stack, mode), points in sorted(lines.items()):
        xs, ys = zip(*sorted(set(points)))
        ax.plot(xs, ys, color=COLORS[stack], linestyle=STYLES.get(mode, "-"), marker="o",
                markersize=3, label=f"{stack} {mode}")  # fmt: skip
    ax.set(xscale="log", yscale="log", xlabel="transition-model width",
           ylabel="ms per step, batch 1 (p50)")  # fmt: skip
    finish(ax, fig, path)


def finish(ax, fig, path: Path) -> None:
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=7)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    items = load(args.bench_dir)
    assert items, f"no bench_*.json with rows under {args.bench_dir}"
    records = [record(item) for item in items]
    fields = list(dict.fromkeys(k for r in records for k in r))
    with (args.output_dir / "latency.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    (args.output_dir / "latency.md").write_text(markdown(records))
    plot_batch(items, "ms_per_latent_frame", "ms per 0.1 s step (mean)",
               args.output_dir / "latency_vs_batch.png")  # fmt: skip
    plot_batch(items, "peak_gb", "peak allocated (GB)", args.output_dir / "memory_vs_batch.png")
    plot_width(items, args.output_dir / "latency_vs_width.png")
    print(f"wrote {args.output_dir}")


if __name__ == "__main__":
    main()
