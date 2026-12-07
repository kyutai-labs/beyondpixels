"""Figure 5: policy bias lives in the RoSc dataset. Reads the result jsons, writes the figure and
every plotted number.

    uv run python scripts/figures/fig4.py \\
        --cross-eval <LOG_ROOT>/fig4_cross_eval \\
        --datasize <fig4_data_stats report "datasize">/results.json \\
        --sources <fig4_data_stats report "sources">/results.json \\
        --counterfactual <fig4_counterfactual score "synth_zoo__model">/results.json \\
        --out <dir>

Any panel whose input is not given is left out. Writes <out>/fig4.{pdf,png} and
<out>/fig4_numbers.json.

RIGHT, "transfer to other data". Every model m is scored on every source s; each cell is divided
by the cell of the model trained on s alone (so 1x = as good as the specialist), and each model is
plotted at its worst case over the three sources:

    physics    --physics ego (default): `delta/position_error_ego`, the ego car's next-frame
               position error. This is the caption's definition, and it gives the RoSc + SynthZoo
               model 1.10x. --physics frechet: `delta/frechet_distance`, the Frechet distance
               of the per-frame motion cloud, which gives 1.58x -- the "1.6x" in the text. The
               paper's text and caption disagree; the default follows the caption.
    behaviour  the other three cars and the ball, `delta/position_error_{others,ball}`, worst of
               the two per source (--behaviour max, default; RoSc's 5.8x is its ball on
               SynthZoo) or their mean (--behaviour mean).

--cross-eval takes the dir of fig4_cross_eval.py (`*/results.json`, named by `run_name`) or the
pre-release layout of one `cross_<arm>__on__<split>.json` per cell in a single directory.

LEFT, "data size": each statistic on 25% / 50% of the RoSc matches as a change against all of
them, from the `flatness` block. MIDDLE: all-four-rush rate from the countdown release in each
data source (`kickoff_all4_frac_go` and its `ci95`), and the SynthZoo model's rush rate for one
car under each replaced input (`committed`), 95% bootstrap intervals.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

MODELS = ["rosc", "synth_rosc", "synth_zoo", "rosc_synth_rosc", "rosc_synth_zoo"]
SOURCES = ["rosc", "synth_rosc", "synth_zoo"]
LABEL = {
    "rosc": "RoSc",
    "synth_rosc": "SynthRoSc",
    "synth_zoo": "SynthZoo",
    "rosc_synth_rosc": "RoSc + SynthRoSc",
    "rosc_synth_zoo": "RoSc + SynthZoo",
}
# Pre-release names -> release names
OLD_MODEL = {
    "corpus": "rosc",
    "normal_only": "synth_rosc",
    "zoo2_only": "synth_zoo",
    "corpus_plus_normal": "rosc_synth_rosc",
    "corpus_plus_zoo2": "rosc_synth_zoo",
}
OLD_SOURCE = {"recorded": "rosc", "normal_v6": "synth_rosc", "zoo2_v6": "synth_zoo"}
PHYSICS = {"ego": ["delta/position_error_ego"], "frechet": ["delta/frechet_distance"]}
BEHAVIOUR = ["delta/position_error_others", "delta/position_error_ball"]
# Fixed categorical order (one hue per model, never cycled), CVD-validated reference palette
COLOR = dict(zip(MODELS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"], strict=True))
INK, MUTED = "#1f1f1e", "#6b6a64"


# --- right: cross-evaluation ----------------------------------------------------------------
def load_cells(path: Path) -> dict[tuple[str, str], dict]:
    cells: dict[tuple[str, str], dict] = {}
    for f in sorted(path.glob("cross_*__on__*.json")):
        m = re.fullmatch(r"cross_(.+)__on__(.+)\.json", f.name)
        if m and m[1] in OLD_MODEL and m[2] in OLD_SOURCE:
            cells[OLD_MODEL[m[1]], OLD_SOURCE[m[2]]] = json.loads(f.read_text())
    for f in sorted(path.glob("*/results.json")):
        cell = json.loads(f.read_text())
        m = re.fullmatch(r"fig4_cross_(.+)__on__(.+)", str(cell.get("run_name")))
        if m:
            cells[m[1], m[2]] = cell
    return cells


def transfer(cells: dict, physics: str, behaviour: str) -> dict:
    """Per model: per-source ratios to the source's specialist, and the worst case of each."""

    def ratio(model: str, source: str, key: str) -> float:
        return cells[model, source][key] / cells[source, source][key]

    out = {}
    for model in MODELS:
        if not all((model, s) in cells and (s, s) in cells for s in SOURCES):
            continue
        per_source = {}
        for s in SOURCES:
            phys = max(ratio(model, s, k) for k in PHYSICS[physics])
            beh = [ratio(model, s, k) for k in BEHAVIOUR]
            per_source[s] = {
                "physics": phys,
                "behaviour": max(beh) if behaviour == "max" else float(np.mean(beh)),
                **{k: ratio(model, s, k) for k in PHYSICS[physics] + BEHAVIOUR},
            }
        out[model] = {
            "physics": max(v["physics"] for v in per_source.values()),
            "behaviour": max(v["behaviour"] for v in per_source.values()),
            "per_source": per_source,
        }
    return out


def plot_right(ax, numbers: dict, physics: str) -> None:
    top = max([8.0] + [1.15 * max(v["physics"], v["behaviour"]) for v in numbers.values()])
    lim = (0.85, top)
    ax.plot(lim, lim, color="#d6d5cf", lw=1, zorder=0)
    for model, v in numbers.items():
        ax.scatter(
            v["physics"],
            v["behaviour"],
            s=70,
            color=COLOR[model],
            zorder=3,
            edgecolors="white",
            linewidths=1.5,
            label=LABEL[model],
        )
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim)
    ticks = [t for t in (1, 2, 4, 8, 16) if t <= top]
    ax.set_xticks(ticks, [f"{t}x" for t in ticks])
    ax.set_yticks(ticks, [f"{t}x" for t in ticks])
    ax.minorticks_off()
    what = "next-frame position" if physics == "ego" else "motion-cloud Frechet"
    ax.set_xlabel(f"physics error (own car, {what})")
    ax.set_ylabel("behaviour error (other cars, ball)")
    ax.set_title("TRANSFER TO OTHER DATA", loc="left", fontsize=9, color=INK)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))


# --- left: data size ------------------------------------------------------------------------
LEFT_STATS = {
    "turn_std_deg_f": "turn variability",
    "opening_path_spread_uu": "opening spread",
    "occupancy_entropy_norm": "floor coverage",
    "retreat_frac": "retreat fraction",
}


def datasize(report: dict) -> dict:
    flat = next(iter(report["flatness"].values()))
    full = flat["1.00"]
    return {
        stat: {frac: 100 * (flat[frac][stat] / full[stat] - 1) for frac in ("0.25", "0.50")}
        for stat in LEFT_STATS
    }


def plot_left(ax, numbers: dict) -> None:
    y = np.arange(len(LEFT_STATS))
    for i, (frac, color) in enumerate((("0.25", "#86b6ef"), ("0.50", "#2a78d6"))):
        vals = [numbers[s][frac] for s in LEFT_STATS]
        ax.barh(
            y + (i - 0.5) * 0.36,
            vals,
            height=0.34,
            color=color,
            label=f"{int(float(frac) * 100)}% of matches",
        )
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y, list(LEFT_STATS.values()), fontsize=8)
    ax.set_xlim(-10, 10)
    ax.set_xlabel("change vs. all matches (%)")
    ax.set_title("DATA SIZE", loc="left", fontsize=9, color=INK)
    ax.legend(fontsize=7, frameon=False, loc="upper left")


# --- middle: kickoff ------------------------------------------------------------------------
def kickoff(sources: dict | None, counterfactual: dict | None, engine: str) -> dict:
    out: dict = {}
    if sources is not None:
        # first name present wins; the others are the earlier reports' spellings
        suffix = "" if engine == "v6" else "_prev6"
        names = {"RoSc": ("rosc_test", "corpus"),
                 "SynthRoSc": (f"synth_rosc_{engine}", f"all_normal{suffix}"),
                 "SynthZoo": (f"synth_zoo_{engine}", f"zoo2_lobby{suffix}", "zoo2")}  # fmt: skip
        out["data"] = {}
        for label, candidates in names.items():
            name = next((n for n in candidates if n in sources["metrics"]), None)
            if name is None:
                continue
            out["data"][label] = {
                "rate": sources["metrics"][name]["kickoff_all4_frac_go"],
                "ci95": (sources.get("ci95") or {}).get(name, {}).get("kickoff_all4_frac_go"),
                "source": name,
            }
    if counterfactual is not None:
        out["model"] = {
            {"recorded": "original"}.get(k, k): {
                "rate": v["committed"],
                "ci95": v["committed_ci95"],
            }
            for k, v in counterfactual["variants"].items()
        }
    return out


def plot_middle(ax, numbers: dict) -> None:
    rows = [(f"data: {k}", v, "#8a8980") for k, v in numbers.get("data", {}).items()]
    rows += [(f"SynthZoo model, {k}", v, COLOR["synth_zoo"])
             for k, v in numbers.get("model", {}).items()]  # fmt: skip
    y = np.arange(len(rows))[::-1]
    for yi, (label, v, color) in zip(y, rows, strict=True):
        rate = 100 * v["rate"]
        ax.barh(yi, rate, height=0.6, color=color)
        end = rate
        if v.get("ci95") and None not in v["ci95"]:
            lo, hi = (100 * c for c in v["ci95"])
            ax.plot([lo, hi], [yi, yi], color=INK, lw=1)
            end = max(end, hi)
        ax.text(end + 2, yi, f"{rate:.0f}%", va="center", fontsize=7, color=INK)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("rushes the ball (% of kickoffs)")
    ax.set_title("KICKOFF BEHAVIOR", loc="left", fontsize=9, color=INK)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--cross-eval", type=Path)
    ap.add_argument("--physics", choices=tuple(PHYSICS), default="ego")
    ap.add_argument("--behaviour", choices=("max", "mean"), default="max")
    ap.add_argument("--datasize", type=Path)
    ap.add_argument("--sources", type=Path)
    ap.add_argument("--synth-engine", choices=("prev6", "v6", "v7"), default="v7",
                    help="which engine's SynthRoSc/SynthZoo the kickoff panel shows: the "
                         "submitted figure used the pre-v6 data (prev6); the rerun uses v7")  # fmt: skip
    ap.add_argument("--counterfactual", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    numbers: dict = {"physics_metric": PHYSICS[args.physics], "behaviour": args.behaviour}
    panels = []
    if args.datasize:
        numbers["left"] = datasize(json.loads(args.datasize.read_text()))
        panels.append(("left", plot_left))
    if args.sources or args.counterfactual:
        numbers["middle"] = kickoff(
            json.loads(args.sources.read_text()) if args.sources else None,
            json.loads(args.counterfactual.read_text()) if args.counterfactual else None,
            args.synth_engine,
        )
        panels.append(("middle", plot_middle))
    if args.cross_eval:
        numbers["right"] = transfer(load_cells(args.cross_eval), args.physics, args.behaviour)
        missing = set(MODELS) - set(numbers["right"])
        if missing:
            print(f"right: no complete row for {sorted(missing)}")
        panels.append(("right", lambda ax, n: plot_right(ax, n, args.physics)))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "fig4_numbers.json").write_text(json.dumps(numbers, indent=2))
    print(json.dumps({k: v for k, v in numbers.items() if k != "right"}, indent=1))
    for model, v in numbers.get("right", {}).items():
        print(f"{LABEL[model]:18} physics {v['physics']:.2f}x  behaviour {v['behaviour']:.2f}x")
    if not panels:
        return 0

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.4))
    for ax, (name, plot) in zip(np.atleast_1d(axes), panels, strict=True):
        plot(ax, numbers[name])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=7, colors=MUTED)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(args.out / f"fig4.{ext}", dpi=200)
    print(f"wrote {args.out}/fig4.{{pdf,png}} and fig4_numbers.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
