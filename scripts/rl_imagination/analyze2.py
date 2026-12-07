"""Tables and figures for the second phase: the error decomposition (diagnose.py), the harder tasks
and the 5 GPU-hour reach runs (train2.py).

Writes <ROOT>/results_v2.md, results_v2.json, fig_rl_diagnosis.{png,pdf}, fig_rl_tasks.{png,pdf}.

    python scripts/rl_imagination/analyze2.py
"""

from __future__ import annotations

import json
import statistics as st

import common as C
import numpy as np
from analyze import RAMP, WIDTHS, _plain_log_ticks, load_arm, ms

ROOT = C.ROOT
TASK_WIDTHS = (256, 512, 1024, 2304)
LONG_WIDTHS = (256, 512, 704, 1024, 2304)
PARAMS = {256: 13, 384: 27, 512: 51, 704: 96, 1024: 197, 1472: 409, 2048: 787, 2304: 983}


def fmt(m, d=1, pct=False):
    if m is None or m[0] is None:
        return "-"
    mu, sd = m
    return f"{100 * mu:.{d}f} ± {100 * sd:.{d}f}" if pct else f"{mu:.{d}f} ± {sd:.{d}f}"


def mean_seeds(rep, path):
    vals = []
    for s in rep["seeds"].values():
        v = s
        for k in path:
            v = v.get(k) if isinstance(v, dict) else None
        if v is not None:
            vals.append(v)
    return ms(vals)


# --- diagnosis ----------------------------------------------------------------------------------
def diagnosis():
    reps = {}
    for w in WIDTHS:
        p = ROOT / "diagnose" / f"w{w}.json"
        if p.exists():
            reps[w] = json.loads(p.read_text())
    if not reps:
        return {}, []
    L = [
        "## Error decomposition (final compute-matched reach policies, 2,048 held-out starts, 3 seeds)",
        "",
    ]
    L += [
        "**Closed-loop confusion** (imagined touch in the policy's own model x RocketSim contact, from the "
        "same start; % of episodes), and the same with the *RocketSim-executed actions replayed open-loop* in "
        "the model:",
        "",
    ]
    L.append(
        "| model | both | imagined only (model FP) | real only (model FN) | neither | same actions: both | imagined only | real only | neither | RocketSim contact of imagined plans |"
    )
    L.append("|---" * 10 + "|")
    for w, r in reps.items():
        c = [
            mean_seeds(r, ("confusion", k))
            for k in ("both", "imagined_only", "real_only", "neither")
        ]
        s = [
            mean_seeds(r, ("same_actions", "confusion_wm_on_rs_actions", k))
            for k in ("both", "imagined_only", "real_only", "neither")
        ]
        pl = mean_seeds(r, ("same_actions", "rs_contact_of_imagined_plans"))
        L.append(
            f"| {PARAMS[w]}M | "
            + " | ".join(fmt(x, pct=True) for x in c + s)
            + f" | {fmt(pl, pct=True)} |"
        )
    L += [
        "",
        "**Same actions, free rollout vs one step.** Median error (uu) of the model's open-loop replay of the "
        "RocketSim actions against RocketSim, and the first frame the two diverge (> 150 uu); then the "
        "teacher-forced one-step errors by situation (uu, uu/s; ballistic = the ball's previous velocity "
        "under gravity, i.e. ignoring the contact).",
        "",
    ]
    L.append(
        "| model | diverge frame (median) | ego err 0.5/1/2 s | ball err 0.5/1/2 s | 1-step ego pos (kinematics) | 1-step ego vel | 1-step ball vel, free flight (ballistic) | 1-step ball vel at contact (ballistic) | contact response ratio | no reaction to contact | contact frame predicted as touch |"
    )
    L.append("|---" * 11 + "|")
    for w, r in reps.items():
        g = lambda *p: mean_seeds(r, p)  # noqa: E731
        fe = lambda part: "/".join(
            f"{g('same_actions', 'free_error', s, part)[0]:.0f}" for s in ("0.5s", "1s", "2s")
        )  # noqa: E731
        L.append(
            f"| {PARAMS[w]}M | {g('same_actions', 'diverge_frame_median')[0]:.1f} | {fe('ego')} | {fe('ball')} | "
            f"{g('one_step', 'ego_kinematics', 'pos_err')[0]:.1f} | {g('one_step', 'ego_kinematics', 'vel_err')[0]:.0f} | "
            f"{g('one_step', 'ball_free', 'vel_err')[0]:.0f} ({g('one_step', 'ball_free', 'ballistic_vel_err')[0]:.0f}) | "
            f"{g('one_step', 'contact', 'vel_err')[0]:.0f} ({g('one_step', 'contact', 'ballistic_vel_err')[0]:.0f}) | "
            f"{g('one_step', 'contact', 'response_ratio_median')[0]:.2f} | {fmt(g('one_step', 'contact', 'no_reaction_frac'), pct=True)} | "
            f"{fmt(g('one_step', 'contact', 'touch_predicted_frac'), pct=True)} |"
        )
    L += [
        "",
        "**Policy-independent bias**: policies of known real performance, closed loop in each model "
        "(touch = 10 fps distance < 200 uu in both envs; RocketSim contact rate in brackets).",
        "",
    ]
    names = ["scripted"] + [f"rsppo_s{s}" for s in range(3)]
    L.append(
        "| model | scripted: imagined / RocketSim touch | RocketSim PPO (3 seeds): imagined / RocketSim touch | own policy: imagined / RocketSim contact |"
    )
    L.append("|---|---|---|---|")
    for w, r in reps.items():
        b = r["bias"]
        sc = b.get("scripted", {})
        rp = [b[n] for n in names[1:] if n in b]
        own_i, own_r = mean_seeds(r, ("imagined_touch",)), mean_seeds(r, ("real_contact",))
        L.append(f"| {PARAMS[w]}M | {100 * sc.get('imagined_touch', np.nan):.1f} / {100 * sc.get('rs_touch', np.nan):.1f} ({100 * sc.get('real_contact', np.nan):.1f}) | "
                 f"{100 * st.mean(x['imagined_touch'] for x in rp):.1f} / {100 * st.mean(x['rs_touch'] for x in rp):.1f} ({100 * st.mean(x['real_contact'] for x in rp):.1f}) | "
                 f"{100 * own_i[0]:.1f} / {100 * own_r[0]:.1f} |")  # fmt: skip
    L += [
        "",
        "**Action sensitivity** (fixed keys from the same starts): steering gain = left-right lateral "
        "separation in the model / in RocketSim; car pull (2 s) = the car's displacement along the start's car-to-ball "
        "direction, model minus RocketSim (uu; > 0: the model moves the car toward the ball whatever the keys); distance "
        "pull (1 s) = change of the car-ball distance, model minus RocketSim (includes the ball's own motion); touch "
        "rates with no keys held.",
        "",
    ]
    L.append(
        "| model | steer gain 1 s | steer gain 2 s | forward (boost) model / RS, 1 s | car pull: no keys | reverse | left | right | straight | distance pull, no keys | touch with no keys, model / RS (2 s) |"
    )
    L.append("|---" * 11 + "|")
    for w, r in reps.items():
        s1, s2 = r["sensitivity"]["1s"], r["sensitivity"]["2s"]
        L.append(f"| {PARAMS[w]}M | {s1['steer_gain']:.2f} | {s2['steer_gain']:.2f} | {s1['forward_wm']:.0f} / {s1['forward_rs']:.0f} | "
                 f"{s2['pull_ego_none']:.0f} | {s2['pull_ego_reverse']:.0f} | {s2['pull_ego_left']:.0f} | {s2['pull_ego_right']:.0f} | {s2['pull_ego_straight_boost']:.0f} | {s1['pull_none']:.0f} | "
                 f"{100 * s2['touch_none_wm']:.1f} / {100 * s2['touch_none_rs']:.1f} |")  # fmt: skip
    return reps, L


def figure_diagnosis(reps):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ws = list(reps)
    x = np.array([PARAMS[w] for w in ws], float)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.0))
    ax = axes[0]
    parts = [("both", "#2a78d6", "both touch"), ("imagined_only", "#e8833a", "imagined only"),
             ("real_only", "#86b6ef", "real only"), ("neither", "#d8d8d3", "neither")]  # fmt: skip
    bottom = np.zeros(len(ws))
    pos = np.arange(len(ws))
    for k, col, lab in parts:
        v = np.array([100 * mean_seeds(reps[w], ("confusion", k))[0] for w in ws])
        ax.bar(pos, v, bottom=bottom, color=col, edgecolor="white", lw=1, label=lab, width=0.75)
        bottom += v
    ax.set_xticks(pos, [f"{PARAMS[w]}M" for w in ws], fontsize=7)
    ax.set_ylabel("% of episodes")
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.22))
    ax.set_title("(a) imagined touch x real contact", fontsize=8, loc="left", pad=28)

    ax = axes[1]
    for key, col, lab in (("ego_kinematics", "#2a78d6", "ego kinematics: pos (uu)"),):
        ax.plot(
            x,
            [mean_seeds(reps[w], ("one_step", key, "pos_err"))[0] for w in ws],
            "-o",
            color=col,
            lw=1.8,
            ms=4,
            label=lab,
        )
    ax.plot(
        x,
        [mean_seeds(reps[w], ("one_step", "ball_free", "vel_err"))[0] / 10 for w in ws],
        "-s",
        color="#8a8a85",
        lw=1.5,
        ms=4,
        label="ball free flight: vel / 10 (uu/s)",
    )
    ax.plot(
        x,
        [mean_seeds(reps[w], ("one_step", "contact", "vel_err"))[0] / 10 for w in ws],
        "-D",
        color="#e8833a",
        lw=1.8,
        ms=4,
        label="ball at contact: vel / 10 (uu/s)",
    )
    ax.plot(
        x,
        [mean_seeds(reps[w], ("one_step", "contact", "ballistic_vel_err"))[0] / 10 for w in ws],
        ":",
        color="#e8833a",
        lw=1.2,
        label="  ballistic (ignores contact)",
    )
    ax.set_xscale("log")
    _plain_log_ticks(ax.xaxis, [10, 30, 100, 300, 1000])
    ax.set_xlabel("parameters (M)")
    ax.set_ylabel("one-step error (median)")
    ax.legend(frameon=False, fontsize=6)
    ax.set_title("(b) teacher-forced one-step error", fontsize=8, loc="left")

    ax = axes[2]
    hs = (0.5, 1, 2, 3)
    for i, w in enumerate(ws):
        col = RAMP[WIDTHS.index(w)]
        ax.plot(
            hs,
            [mean_seeds(reps[w], ("same_actions", "free_error", f"{h}s", "ball"))[0] for h in hs],
            "-",
            color=col,
            lw=1.6,
            label=f"{PARAMS[w]}M",
        )
    ax.set_xlabel("horizon (s), same actions as RocketSim")
    ax.set_ylabel("ball position error (uu, median)")
    ax.legend(frameon=False, fontsize=6, ncol=2)
    ax.set_title("(c) free-rollout drift", fontsize=8, loc="left")

    ax = axes[3]
    ax.plot(
        x,
        [reps[w]["sensitivity"]["1s"]["steer_gain"] for w in ws],
        "-o",
        color="#2a78d6",
        lw=1.8,
        ms=4,
        label="steering gain (model / RS)",
    )
    ax.plot(
        x,
        [reps[w]["sensitivity"]["2s"]["pull_ego_reverse"] / 1000 for w in ws],
        "-D",
        color="#e8833a",
        lw=1.8,
        ms=4,
        label="car pull toward ball, reverse held (k-uu, 2 s)",
    )
    ax.plot(
        x,
        [reps[w]["sensitivity"]["2s"]["pull_ego_none"] / 1000 for w in ws],
        "-s",
        color="#f0b27a",
        lw=1.5,
        ms=4,
        label="car pull, no keys (k-uu, 2 s)",
    )
    ax.axhline(1.0, color="#8a8a85", lw=0.8, ls=":")
    ax.axhline(0.0, color="#8a8a85", lw=0.8)
    ax.set_xscale("log")
    _plain_log_ticks(ax.xaxis, [10, 30, 100, 300, 1000])
    ax.set_xlabel("parameters (M)")
    ax.legend(frameon=False, fontsize=6)
    ax.legend(frameon=False, fontsize=6, loc="center left", bbox_to_anchor=(0.0, 0.32))
    ax.set_title("(d) action sensitivity", fontsize=8, loc="left")
    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
        a.grid(axis="y", color="#e6e6e2", lw=0.6)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"fig_rl_diagnosis.{ext}", dpi=200)


# --- tasks and long runs ---------------------------------------------------------------------------
def curves(arm, key="rocketsim/real_success"):
    rows = load_arm(arm, running=True)
    out = []
    for r in rows:
        ev = r["evals"]
        if not ev or key not in ev[0]:
            continue
        out.append({"h": [e["train_sec"] / 3600 for e in ev], "y": [e[key] for e in ev],
                    "gap": [e.get("imagined/return", np.nan) - e["rocketsim/return"] for e in ev],
                    "steps": [e["env_steps"] / 1e6 for e in ev]})  # fmt: skip
    return out


def at(cs, h, field="y"):
    vals = [float(np.interp(h, c["h"], c[field])) for c in cs if c["h"] and c["h"][-1] >= h - 1e-3]
    return ms(vals) if vals else (None, None)


def tasks_section():
    L, data = [], {}
    base = (
        json.loads((ROOT / "task_baselines.json").read_text())
        if (ROOT / "task_baselines.json").exists()
        else {}
    )
    for task in ("direct", "power"):
        thr = "1000" if task == "direct" else "2500"
        L += [
            "",
            f"## Task `{task}` (5-s episodes, compute-matched 1.5 GPU-h, 3 seeds; success = RocketSim contact "
            f"and post-contact ball {'velocity toward the target' if task == 'direct' else 'speed'} > {thr} uu/s)",
            "",
        ]
        L.append(
            "| model | seeds | success @0.42 GPU-h (%) | success @1.5 GPU-h (%) | contact @1.5 (%) | imagined success @1.5 (%) | gap (imag − real return) @1.5 | steps in 1.5 GPU-h |"
        )
        L.append("|---" * 8 + "|")
        data[task] = {}
        for w in TASK_WIDTHS:
            cs = curves(f"{task}_w{w}")
            if not cs:
                continue
            ct = curves(f"{task}_w{w}", "rocketsim/hit")
            ci = curves(f"{task}_w{w}", "imagined/success")
            row = {"seeds": len(cs), "s042": at(cs, 0.42), "s15": at(cs, 1.5), "contact": at(ct, 1.5),
                   "imag": at(ci, 1.5), "gap": at(cs, 1.5, "gap"), "steps": at(cs, 1.5, "steps"), "curves": cs}  # fmt: skip
            data[task][w] = row
            L.append(f"| {PARAMS[w]}M | {len(cs)} | {fmt(row['s042'], pct=True)} | {fmt(row['s15'], pct=True)} | {fmt(row['contact'], pct=True)} | "
                     f"{fmt(row['imag'], pct=True)} | {fmt(row['gap'], 2)} | {fmt(row['steps'], 1)}M |")  # fmt: skip
        rows = load_arm(f"{task}_rocketsim", running=True)
        if rows:
            f = [r["evals"][-1] for r in rows]
            data[task]["rocketsim"] = {
                "final": ms([e["rocketsim/real_success"] for e in f]),
                "steps": ms([e["env_steps"] / 1e6 for e in f]),
            }
            L.append(f"| PPO in RocketSim (CPU) | {len(rows)} | - | {fmt(data[task]['rocketsim']['final'], pct=True)} (at {data[task]['rocketsim']['steps'][0]:.0f}M steps) | "
                     f"{fmt(ms([e['rocketsim/hit'] for e in f]), pct=True)} | - | - | - |")  # fmt: skip
        for pol in ("random", "scripted"):
            b = base.get(f"{task}/{pol}")
            if b:
                L.append(
                    f"| {pol} policy | - | - | {100 * b['real_success']:.1f} | {100 * b['real_contact']:.1f} | - | - | - |"
                )
    # long reach runs
    L += ["", "## Reach, 5 GPU-h per model (3 seeds; RocketSim success = contact within 3 s)", ""]
    L.append(
        "| model | seeds | GPU-h reached | success @1.5 | @3 | @5 | best along curve | gap @1.5 | gap @5 | steps |"
    )
    L.append("|---" * 10 + "|")
    data["long"] = {}
    for w in LONG_WIDTHS:
        cs = curves(f"long_w{w}", "rocketsim/hit")
        if not cs:
            continue
        reached = ms([c["h"][-1] for c in cs])
        row = {"seeds": len(cs), "reached": reached, "s15": at(cs, 1.5), "s3": at(cs, 3.0), "s5": at(cs, 5.0),
               "best": ms([max(c["y"]) for c in cs]), "gap15": at(cs, 1.5, "gap"), "gap5": at(cs, 5.0, "gap"),
               "steps": ms([c["steps"][-1] for c in cs]), "curves": cs}  # fmt: skip
        data["long"][w] = row
        L.append(f"| {PARAMS[w]}M | {len(cs)} | {fmt(reached, 2)} | {fmt(row['s15'], pct=True)} | {fmt(row['s3'], pct=True)} | {fmt(row['s5'], pct=True)} | "
                 f"{fmt(row['best'], pct=True)} | {fmt(row['gap15'], 2)} | {fmt(row['gap5'], 2)} | {fmt(row['steps'], 0)}M |")  # fmt: skip
    return data, L


def figure_tasks(data):
    base = (
        json.loads((ROOT / "task_baselines.json").read_text())
        if (ROOT / "task_baselines.json").exists()
        else {}
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.0))
    panels = [
        ("direct", "(a) directional hit", 1.5),
        ("power", "(b) power shot", 1.5),
        ("long", "(c) reach, 5 GPU-h", 5.0),
    ]
    for ax, (key, title, hmax) in zip(axes, panels):
        grid = np.linspace(0, hmax, 101)
        for w, row in data.get(key, {}).items():
            if w == "rocketsim":
                continue
            cs = row["curves"]
            ys = np.array(
                [
                    [
                        np.interp(g, c["h"], c["y"]) if g <= c["h"][-1] + 1e-3 else np.nan
                        for g in grid
                    ]
                    for c in cs
                ]
            )
            mu, sd = np.nanmean(ys, 0) * 100, np.nanstd(ys, 0) * 100
            col = RAMP[WIDTHS.index(w)]
            ax.plot(grid, mu, color=col, lw=1.8, label=f"{PARAMS[w]}M")
            ax.fill_between(grid, mu - sd, mu + sd, color=col, alpha=0.15, lw=0)
        refs = []
        if key in ("direct", "power") and "rocketsim" in data.get(key, {}):
            refs.append(
                (100 * data[key]["rocketsim"]["final"][0], "--", "#555", "PPO in RocketSim")
            )
            b = base.get(f"{key}/scripted")
            if b:
                refs.append((100 * b["real_success"], ":", "#8a8a85", "scripted"))
        if key == "long":
            rows = load_arm("rocketsim_long", running=True)
            if rows:
                refs.append(
                    (
                        100 * st.mean(r["evals"][-1]["rocketsim/hit"] for r in rows),
                        "--",
                        "#555",
                        "PPO in RocketSim",
                    )
                )
            refs.append((44.0, ":", "#8a8a85", "scripted"))
        for y, ls, col, lab in refs:
            ax.axhline(y, color=col, ls=ls, lw=1)
            ax.annotate(
                lab,
                (0.0, y),
                xycoords=("axes fraction", "data"),
                xytext=(3, 2),
                textcoords="offset points",
                fontsize=6,
                color="#555",
            )
        ax.set_xlabel("policy-training GPU-hours")
        ax.set_ylabel("RocketSim success (%)")
        ax.set_title(title, fontsize=8, loc="left")
        ax.legend(frameon=False, fontsize=6)
    ax = axes[3]
    grid = np.linspace(0, 5, 101)
    for w, row in data.get("long", {}).items():
        cs = row["curves"]
        ys = np.array(
            [
                [np.interp(g, c["h"], c["gap"]) if g <= c["h"][-1] + 1e-3 else np.nan for g in grid]
                for c in cs
            ]
        )
        ax.plot(grid, np.nanmean(ys, 0), color=RAMP[WIDTHS.index(w)], lw=1.8, label=f"{PARAMS[w]}M")
    ax.axhline(0, color="#8a8a85", lw=0.8)
    ax.set_xlabel("policy-training GPU-hours")
    ax.set_ylabel("imagined − RocketSim return")
    ax.set_title("(d) reach: imagination gap over 5 GPU-h", fontsize=8, loc="left")
    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
        a.grid(axis="y", color="#e6e6e2", lw=0.6)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"fig_rl_tasks.{ext}", dpi=200)


def main():
    reps, L1 = diagnosis()
    data, L2 = tasks_section()
    (ROOT / "results_v2.md").write_text("\n".join(L1 + L2) + "\n")
    strip = lambda d: {
        k: ({a: b for a, b in v.items() if a != "curves"} if isinstance(v, dict) else v)
        for k, v in d.items()
    }  # noqa: E731
    json.dump(
        {"diagnosis": reps, "tasks": {t: strip(v) for t, v in data.items()}},
        open(ROOT / "results_v2.json", "w"),
        indent=1,
        default=str,
    )
    print("\n".join(L1 + L2))
    if reps:
        figure_diagnosis(reps)
    figure_tasks(data)


if __name__ == "__main__":
    main()
