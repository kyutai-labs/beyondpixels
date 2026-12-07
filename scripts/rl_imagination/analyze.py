"""Collect the imagination-RL runs into the results table and the figure.

Reads <ROOT>/runs/<arm>/seed<k>/{info,summary}.json + evals.jsonl and <ROOT>/baselines.json;
writes <ROOT>/results.json, <ROOT>/results.md and <ROOT>/fig_rl_imagination.{png,pdf}.

    python scripts/rl_imagination/analyze.py
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path  # noqa: F401

import common as C

ROOT = C.ROOT
WIDTHS = (256, 384, 512, 704, 1024, 1472, 2048, 2304)
# ordinal blue ramp (dataviz reference palette, steps 250..700), small -> large model
RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#0d366b"]
DSWM_COLOR = "#e8833a"
STEPS_75 = 75 * 1024 * C.HORIZON
DSWM_BACKBONE = 1_158e6


def load_arm(arm: str, running: bool = False) -> list[dict]:
    """The seeds of `arm` with a summary.json (finished); `running` also takes unfinished ones."""
    rows = []
    for d in sorted((ROOT / "runs" / arm).glob("seed*")):
        if not (d / "summary.json").exists() and not (running and (d / "evals.jsonl").exists()):
            continue
        s = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
        evals = [json.loads(line) for line in (d / "evals.jsonl").read_text().splitlines()]
        log = [json.loads(line) for line in (d / "log.jsonl").read_text().splitlines()]
        rows.append({"dir": str(d), "summary": s, "final": evals[-1], "evals": evals, "log": log})
    return rows


def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0)


def summarize(arm: str, rows: list[dict]) -> dict:
    f = [r["final"] for r in rows]
    sps = [st.median([x["steps_per_sec"] for x in r["log"][1:]]) for r in rows]
    curve = {}
    for r in rows:
        for e in r["evals"]:
            curve.setdefault(e["env_steps"], []).append(e["rocketsim/hit"])
    out = {
        "curve": {k: ms(v) for k, v in sorted(curve.items()) if len(v) == len(rows)},
        "arm": arm, "seeds": len(rows),
        "params": rows[0]["summary"].get("wm_params"),
        "env_steps": rows[0]["summary"]["env_steps"],
        "steps_per_sec": ms(sps),
        "gpu_hours": ms([r["summary"]["gpu_hours"] for r in rows]),
        "train_hours": ms([r["summary"]["train_sec"] / 3600 for r in rows]),
        "rs_hit": ms([x["rocketsim/hit"] for x in f]),
        "rs_touch": ms([x["rocketsim/touch"] for x in f]),
        "rs_return": ms([x["rocketsim/return"] for x in f]),
        "im_return": ms([x.get("imagined/return") for x in f]),
        "im_touch": ms([x.get("imagined/touch") for x in f]),
        "gap_return": ms([x["imagined/return"] - x["rocketsim/return"] for x in f if "imagined/return" in x]),
        "gap_touch": ms([x["imagined/touch"] - x["rocketsim/touch"] for x in f if "imagined/touch" in x]),
        # best RocketSim hit along training (checkpoint selection needs the real env, so only
        # reported as a diagnostic; the table uses the final policy)
        "rs_hit_best": ms([max(e["rocketsim/hit"] for e in r["evals"]) for r in rows]),
        # the step-matched point of the DSWM arm (75 iterations = 2.3M steps)
        "rs_hit_2p3M": ms([next((e["rocketsim/hit"] for e in r["evals"] if e["env_steps"] == STEPS_75), None) for r in rows]),
        "gpu_hours_2p3M": ms([next((e["train_sec"] / 3600 for e in r["evals"] if e["env_steps"] == STEPS_75), None) for r in rows]),
    }  # fmt: skip
    return out


def fmt(m, digits=2, pct=False):
    if m is None or m[0] is None:
        return "-"
    mu, sd = m
    if pct:
        return f"{100 * mu:.1f} ± {100 * sd:.1f}"
    return f"{mu:.{digits}f} ± {sd:.{digits}f}"


def main():
    arms = {}
    for w in WIDTHS:
        rows = load_arm(f"w{w}")
        if rows:
            arms[f"w{w}"] = summarize(f"w{w}", rows)
    for extra in ("rocketsim", "dswm_steps", "dswm_cost"):
        rows = load_arm(extra)
        if rows:
            arms[extra] = summarize(extra, rows)
            if extra.startswith("dswm"):
                # wm_params counts the frozen codec too (2.06B); the world model proper is the
                # 1,158M backbone (dswm_size_matched.py, matched to the SCWM's 1,157M)
                arms[extra]["params_with_codec"] = arms[extra]["params"]
                arms[extra]["params"] = DSWM_BACKBONE
    base = (
        json.loads((ROOT / "baselines.json").read_text())
        if (ROOT / "baselines.json").exists()
        else {}
    )
    (ROOT / "results.json").write_text(json.dumps({"arms": arms, "baselines": base}, indent=1))

    lines = [
        "| world model | params | imagined steps/s (batch 1024) | env steps | policy GPU-h | "
        "RocketSim hit % | RocketSim return | imagined return | gap (imag - real) | imag. touch % | "
        "hit % @2.3M steps | GPU-h @2.3M |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, a in arms.items():
        p = a["params"]
        lines.append(
            f"| {name} | {p / 1e6:.0f}M | {a['steps_per_sec'][0]:,.0f} | {a['env_steps'] / 1e6:.1f}M | "
            f"{fmt(a['gpu_hours'], 3)} | {fmt(a['rs_hit'], pct=True)} | {fmt(a['rs_return'])} | "
            f"{fmt(a['im_return'])} | {fmt(a['gap_return'])} | {fmt(a['im_touch'], pct=True)} | "
            f"{fmt(a['rs_hit_2p3M'], pct=True)} | {fmt(a['gpu_hours_2p3M'], 3)} |"
            if p
            else f"| {name} | - | {a['steps_per_sec'][0]:,.0f} (CPU) | {a['env_steps'] / 1e6:.1f}M | "
            f"0 (CPU {fmt(a['train_hours'], 3)} h) | {fmt(a['rs_hit'], pct=True)} | {fmt(a['rs_return'])} | - | - | - | "
            f"{fmt(a['rs_hit_2p3M'], pct=True)} | - |"
        )
    for pol in ("random", "scripted"):
        r = base.get(f"rocketsim/{pol}")
        if r:
            lines.append(
                f"| {pol} policy | - | - | - | - | {100 * r['hit']:.1f} | {r['return']:.2f} | - | - | - | - | - |"
            )
    if base:
        lines += [
            "",
            "Fixed policies imagined in each model (return; RocketSim in the last column):",
            "",
        ]
        lines.append("| policy | " + " | ".join(f"w{w}" for w in WIDTHS) + " | RocketSim |")
        lines.append("|---" * (len(WIDTHS) + 2) + "|")
        for pol in ("random", "scripted"):
            cells = [
                f"{base[f'w{w}/{pol}']['return']:.2f} ({100 * base[f'w{w}/{pol}']['touch']:.0f}%)"
                if f"w{w}/{pol}" in base
                else "-"
                for w in WIDTHS
            ]
            r = base.get(f"rocketsim/{pol}", {})
            lines.append(
                f"| {pol} | "
                + " | ".join(cells)
                + f" | {r.get('return', float('nan')):.2f} ({100 * r.get('touch', 0):.0f}%) |"
            )
    ce_path = ROOT / "crosseval.json"
    if ce_path.exists():
        ce = json.loads(ce_path.read_text())
        trained = sorted(
            {k.split("/")[1].rsplit("_s", 1)[0] for k in ce if k.startswith("rocketsim/")}
        )
        judges = sorted({int(k.split("/")[0][1:]) for k in ce if k[0] == "w"})
        lines += [
            "",
            "Cross-evaluation: final policies (3 seeds) imagined in other models (return):",
            "",
        ]
        lines.append(
            "| trained in | " + " | ".join(f"judged by w{j}" for j in judges) + " | RocketSim |"
        )
        lines.append("|---" * (len(judges) + 2) + "|")
        for t in trained:
            cells = []
            for j in judges:
                v = [ce[f"w{j}/{t}_s{s}"]["return"] for s in range(3) if f"w{j}/{t}_s{s}" in ce]
                cells.append(fmt(ms(v)))
            v = [
                ce[f"rocketsim/{t}_s{s}"]["return"] for s in range(3) if f"rocketsim/{t}_s{s}" in ce
            ]
            lines.append(f"| {t} | " + " | ".join(cells) + f" | {fmt(ms(v))} |")
    cm = compute_matched()
    if cm:
        lines += [
            "",
            "Compute-matched ladder: every model trains for the same policy-training GPU-hours "
            "(batch 1024 kept; smaller models take more PPO iterations). Values interpolated "
            "on each seed's eval curve at the budget; mean ± sd over seeds.",
            "",
        ]
        lines.append(
            "| world model | params | seeds | imagined steps at 1.5 GPU-h | RocketSim hit % @0.42 GPU-h | "
            "@1.5 GPU-h | gap (imag − real) @0.42 | @1.5 | imag. touch % @1.5 | best hit % along curve |"
        )
        lines.append("|---" * 10 + "|")
        for name, c in cm.items():
            if name == "rocketsim_long":
                continue
            lines.append(
                f"| {name} | {c['params'] / 1e6:.0f}M | {c['seeds']} | {fmt(c['steps_1.5'], 1)}M | "
                f"{fmt(c['hit_0.42'], pct=True)} | {fmt(c['hit_1.5'], pct=True)} | {fmt(c['gap_0.42'])} | "
                f"{fmt(c['gap_1.5'])} | {fmt(c['touch_1.5'], pct=True)} | {fmt(c['hit_best'], pct=True)} |"
            )
        if "rocketsim_long" in cm:
            c = cm["rocketsim_long"]
            lines.append(
                f"| PPO in RocketSim (CPU) | - | {c['seeds']} | {fmt(c['steps_final'], 1)}M steps | - | "
                f"{fmt(c['hit_final'], pct=True)} (final) | - | - | - | {fmt(c['hit_best'], pct=True)} |"
            )
    (ROOT / "results.md").write_text("\n".join(lines) + "\n")
    json.dump(
        {
            "arms": arms,
            "baselines": base,
            "compute_matched": {
                k: {a: b for a, b in v.items() if a != "curves"} for k, v in cm.items()
            },
        },
        open(ROOT / "results.json", "w"),
        indent=1,
    )
    print("\n".join(lines))
    figure(arms, base, cm)


BUDGETS = (0.42, 1.5)
CM_ARMS = {
    w: (f"cm_w{w}" if w != 2304 else "w2304") for w in WIDTHS
}  # 983M: its 7.7M-step runs are 1.55 GPU-h


def _interp(xs, ys, x):
    import numpy as np

    if not xs or x > xs[-1] + 1e-3:
        return None
    return float(np.interp(x, xs, ys))


def compute_matched() -> dict:
    """Per width: each seed's RocketSim success, imagination gap and touch rate against training
    GPU-hours (from its evals), read at the budgets by linear interpolation between evals."""
    out = {}
    for w, arm in CM_ARMS.items():
        rows = load_arm(arm, running=True)
        if not rows:
            continue
        per = {
            k: []
            for k in (
                "hit_0.42",
                "hit_1.5",
                "gap_0.42",
                "gap_1.5",
                "touch_1.5",
                "steps_1.5",
                "hit_best",
            )
        }
        curves = []
        for r in rows:
            ev = r["evals"]
            h = [e["train_sec"] / 3600 for e in ev]
            hit = [e["rocketsim/hit"] for e in ev]
            gap = [e["imagined/return"] - e["rocketsim/return"] for e in ev]
            touch = [e["imagined/touch"] for e in ev]
            steps = [e["env_steps"] / 1e6 for e in ev]
            curves.append({"h": h, "hit": hit, "gap": gap, "steps": steps})
            for b in BUDGETS:
                per[f"hit_{b}"].append(_interp(h, hit, b))
                per[f"gap_{b}"].append(_interp(h, gap, b))
            per["touch_1.5"].append(_interp(h, touch, 1.5))
            per["steps_1.5"].append(_interp(h, steps, 1.5))
            per["hit_best"].append(max(hit))
        params = json.loads((Path(rows[0]["dir"]) / "info.json").read_text())["wm_params"]
        out[f"w{w}"] = {
            "params": params,
            "seeds": len(rows),
            "curves": curves,
            **{k: ms(v) for k, v in per.items()},
        }
    rows = load_arm("rocketsim_long", running=True)
    if rows:
        out["rocketsim_long"] = {
            "seeds": len(rows),
            "hit_final": ms([r["evals"][-1]["rocketsim/hit"] for r in rows]),
            "steps_final": ms([r["evals"][-1]["env_steps"] / 1e6 for r in rows]),
            "hit_best": ms([max(e["rocketsim/hit"] for e in r["evals"]) for r in rows]),
            "curves": [
                {
                    "steps": [e["env_steps"] / 1e6 for e in r["evals"]],
                    "hit": [e["rocketsim/hit"] for e in r["evals"]],
                }
                for r in rows
            ],
        }
    return out


def _compute_matched_panels(dx, ex, cm: dict, base: dict):
    import numpy as np

    grid = np.linspace(0, 1.5, 61)
    for i, w in enumerate(WIDTHS):
        c = cm.get(f"w{w}")
        if not c:
            continue
        for key, axis, scale in (("hit", dx, 100), ("gap", ex, 1)):
            ys = np.array([[np.interp(g, cu["h"], cu[key]) if g <= cu["h"][-1] + 1e-3 else np.nan for g in grid]
                           for cu in c["curves"]])  # fmt: skip
            mu, sd = np.nanmean(ys, 0) * scale, np.nanstd(ys, 0) * scale
            axis.plot(grid, mu, color=RAMP[i], lw=1.8, label=f"{c['params'] / 1e6:.0f}M")
            axis.fill_between(grid, mu - sd, mu + sd, color=RAMP[i], alpha=0.15, lw=0)
    for b in BUDGETS:
        dx.axvline(b, color="#b5b5b0", lw=0.8, ls="--")
    if "rocketsim/scripted" in base:
        dx.axhline(100 * base["rocketsim/scripted"]["hit"], color="#8a8a85", ls=":", lw=1.0)
        dx.annotate("scripted policy", (0.0, 100 * base["rocketsim/scripted"]["hit"]), xycoords=("axes fraction", "data"),
                    xytext=(3, 2), textcoords="offset points", fontsize=6.5, color="#555")  # fmt: skip
    if "rocketsim_long" in cm:
        y = 100 * cm["rocketsim_long"]["hit_final"][0]
        dx.axhline(y, color="#555", ls="--", lw=1.0)
        dx.annotate(f"PPO in RocketSim, {cm['rocketsim_long']['steps_final'][0]:.0f}M steps", (0.0, y),
                    xycoords=("axes fraction", "data"), xytext=(3, 2), textcoords="offset points", fontsize=6.5, color="#555")  # fmt: skip
    dx.set_xlabel("policy-training GPU-hours (H100), same budget for every model")
    dx.set_ylabel("RocketSim success (%)")
    dx.grid(axis="y", color="#e6e6e2", lw=0.6)
    dx.legend(frameon=False, fontsize=6.5, ncol=4, loc="lower right")
    dx.set_title(
        "(d) compute-matched: real performance vs. training compute", fontsize=8, loc="left"
    )
    ex.axhline(0, color="#8a8a85", lw=0.8)
    ex.set_xlabel("policy-training GPU-hours")
    ex.set_ylabel("imagined − RocketSim return")
    ex.grid(axis="y", color="#e6e6e2", lw=0.6)
    ex.set_title("(e) gap during training", fontsize=8, loc="left")


def _plain_log_ticks(axis, ticks):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    lo, hi = axis.get_view_interval()
    axis.set_major_locator(FixedLocator([t for t in ticks if lo <= t <= hi] or ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_locator(NullLocator())


def figure(arms: dict, base: dict, cm: dict | None = None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8a85", "axes.labelcolor": "#333", "xtick.color": "#555",
                         "ytick.color": "#555"})  # fmt: skip
    rows = 2 if cm else 1
    fig = plt.figure(figsize=(11.0, 2.8 * rows))
    gs = fig.add_gridspec(rows, 3, width_ratios=[1.3, 1, 1])
    ax, cx, bx = (fig.add_subplot(gs[0, k]) for k in range(3))
    if cm:
        _compute_matched_panels(fig.add_subplot(gs[1, :2]), fig.add_subplot(gs[1, 2]), cm, base)
    for i, w in enumerate(WIDTHS):
        a = arms.get(f"w{w}")
        if a:
            xs = [k / 1e6 for k in a["curve"]]
            cx.plot(xs, [100 * v[0] for v in a["curve"].values()], "-", color=RAMP[i], lw=1.6,
                    label=f"{a['params'] / 1e6:.0f}M")  # fmt: skip
    for key, col, ls, label in (("rocketsim", "#555", "--", "PPO in RocketSim"),
                                ("dswm_steps", DSWM_COLOR, "-", "DSWM (1.16B)")):  # fmt: skip
        a = arms.get(key)
        if a:
            xs = [k / 1e6 for k in a["curve"]]
            cx.plot(
                xs, [100 * v[0] for v in a["curve"].values()], ls, color=col, lw=1.6, label=label
            )
    if "rocketsim/scripted" in base:
        cx.axhline(100 * base["rocketsim/scripted"]["hit"], color="#8a8a85", ls=":", lw=1.0)
    cx.set_xlabel("imagined env steps (M)")
    cx.set_ylabel("RocketSim success (%)")
    cx.grid(axis="y", color="#e6e6e2", lw=0.6)
    cx.legend(frameon=False, fontsize=6, ncol=2, loc="upper left")
    cx.set_title("(b) real performance vs. env steps", fontsize=8, loc="left")
    for i, w in enumerate(WIDTHS):
        a = arms.get(f"w{w}")
        if not a:
            continue
        x, xe = a["gpu_hours"]
        y, ye = a["rs_hit"]
        ax.errorbar(x, 100 * y, xerr=xe, yerr=100 * ye, fmt="o", ms=6, color=RAMP[i], mec="white",
                    mew=1.0, elinewidth=1.2, capsize=0, zorder=3)  # fmt: skip
        ax.annotate(f"{a['params'] / 1e6:.0f}M", (x, 100 * y), xytext=(4, -9), textcoords="offset points",
                    fontsize=7, color="#444")  # fmt: skip
    for key, label in (
        ("dswm_steps", "DSWM 1.16B, 2.3M steps"),
        ("dswm_cost", "DSWM 1.16B, same GPU-h as 197M"),
    ):
        a = arms.get(key)
        if a:
            ax.errorbar(a["gpu_hours"][0], 100 * a["rs_hit"][0], xerr=a["gpu_hours"][1],
                        yerr=100 * a["rs_hit"][1], fmt="D", ms=6, color=DSWM_COLOR, mec="white",
                        elinewidth=1.2, zorder=3)  # fmt: skip
            ax.annotate(label, (a["gpu_hours"][0], 100 * a["rs_hit"][0]), xytext=(8, 5), ha="left",
                        textcoords="offset points", fontsize=7, color="#444")  # fmt: skip
    refs = []
    if "rocketsim" in arms:
        refs.append(
            ("PPO in RocketSim (same steps)", 100 * arms["rocketsim"]["rs_hit"][0], "#555", "--")
        )
    for pol, col, ls in (("scripted", "#8a8a85", ":"), ("random", "#b5b5b0", ":")):
        r = base.get(f"rocketsim/{pol}")
        if r:
            refs.append((f"{pol} policy", 100 * r["hit"], col, ls))
    for label, y, col, ls in refs:
        ax.axhline(y, color=col, ls=ls, lw=1.0, zorder=1)
        ax.annotate(label, (0.0, y), xycoords=("axes fraction", "data"), xytext=(3, 2),
                    textcoords="offset points", ha="left", fontsize=6.5, color="#555")  # fmt: skip
    ax.set_xscale("log")
    _plain_log_ticks(ax.xaxis, [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100])
    ax.set_xlabel("policy-training cost (GPU-hours, H100)")
    ax.set_ylabel("RocketSim success (% episodes\nwith a ball touch in 3 s)")
    ax.grid(axis="y", color="#e6e6e2", lw=0.6)
    ax.set_title("(a) real performance vs. cost", fontsize=8, loc="left")

    xs, gap, gap_e, sgap = [], [], [], []
    for w in WIDTHS:
        a = arms.get(f"w{w}")
        if a and a["gap_return"][0] is not None:
            xs.append(a["params"] / 1e6)
            gap.append(a["gap_return"][0])
            gap_e.append(a["gap_return"][1])
            if f"w{w}/scripted" in base and "rocketsim/scripted" in base:
                sgap.append(base[f"w{w}/scripted"]["return"] - base["rocketsim/scripted"]["return"])
    bx.axhline(0, color="#8a8a85", lw=0.8)
    bx.errorbar(
        xs,
        gap,
        yerr=gap_e,
        fmt="-o",
        color=RAMP[5],
        ms=5,
        lw=2,
        mec="white",
        label="trained policy",
    )
    if len(sgap) == len(xs):
        bx.plot(
            xs,
            sgap,
            "-s",
            color="#8a8a85",
            ms=4,
            lw=1.5,
            mec="white",
            label="scripted policy (fixed)",
        )
    bx.set_xscale("log")
    _plain_log_ticks(bx.xaxis, [10, 30, 100, 300, 1000])
    bx.set_xlabel("transition-model parameters (M)")
    bx.set_ylabel("imagined − RocketSim return")
    bx.legend(frameon=False, fontsize=7)
    bx.grid(axis="y", color="#e6e6e2", lw=0.6)
    bx.set_title("(c) imagination gap, final policies", fontsize=8, loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"fig_rl_imagination.{ext}", dpi=200)
    print("wrote", ROOT / "fig_rl_imagination.png")


if __name__ == "__main__":
    main()
