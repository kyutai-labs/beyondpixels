"""Aggregate the ViZDoom imagination-RL runs into results.json / results.md and the figure.

Layout under ROOT (common.ROOT):
  runs/<task>/w<width>_s<seed>/   train.py: info.json, summary.json, evals.jsonl (imagined, per save),
                                  imagined_<tag>.json, policy_<tag>.pt, policy_<tag>.real.json
  runs/<task>/real_s<seed>/       train_real.py (PPO in ViZDoom): policy_<tag>.pt(.real.json)
  baselines/<task>_<policy>.real.json, baselines/wm_w<width>.json
  ladder.json                     the transition models: width, params, val loss, checkpoint
"""

from __future__ import annotations

import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

ROOT = os.environ.get(
    "VIZDOOM_RL_ROOT", f"{os.environ.get('LOG_ROOT', 'runs')}/vizdoom/rl_imagination"
)
TASKS = ("nav", "combat")
HOURS = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5)


def jload(p):
    return json.load(open(p))


def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return [float(np.mean(xs)), float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0, len(xs)]


def fmt(m, scale=100.0, nd=1):
    if m is None:
        return "-"
    return f"{m[0] * scale:.{nd}f} ± {m[1] * scale:.{nd}f}"


def load_run(d):
    evals = (
        [json.loads(line) for line in open(f"{d}/evals.jsonl")]
        if os.path.exists(f"{d}/evals.jsonl")
        else []
    )
    rows = {}
    for e in evals:
        tag = e["tag"]
        rp = f"{d}/policy_{tag}.real.json"
        real = jload(rp) if os.path.exists(rp) else None
        ip = f"{d}/imagined_{tag}.json"
        imag = jload(ip) if os.path.exists(ip) else None
        rows[tag] = dict(e, real=real, imag=imag)
    info = jload(f"{d}/info.json") if os.path.exists(f"{d}/info.json") else {}
    summ = jload(f"{d}/summary.json") if os.path.exists(f"{d}/summary.json") else None
    return dict(dir=d, rows=rows, info=info, summary=summ)


def real_of(row, key="real/success"):
    if row is None or row["real"] is None:
        return None
    return row["real"]["summary"][key]


def at_hours(run, h):
    """The save at h GPU-hours (h1.500 may be absent when 'final' came first: use final)."""
    tag = f"h{h:.3f}"
    r = run["rows"].get(tag)
    if r is None and run["summary"] and run["summary"]["gpu_hours"] <= h + 1e-6:
        r = run["rows"].get("final")
    return r


def confusion(row):
    if row is None or row["real"] is None or row["imag"] is None:
        return None
    im = np.array(row["imag"]["success"], bool)
    re_ = np.array(row["real"]["per_start"]["success"], bool)[: len(im)]
    im = im[: len(re_)]
    return {
        "both": float(np.mean(im & re_)), "imagined_only": float(np.mean(im & ~re_)),
        "real_only": float(np.mean(~im & re_)), "neither": float(np.mean(~im & ~re_)),
    }  # fmt: skip


def gap(row):
    """imagined - real mean return on the same starts."""
    if row is None or row["real"] is None:
        return None
    return row["imagined/return"] - row["real"]["summary"]["real/return"]


def main():
    ladder = jload(f"{ROOT}/ladder.json") if os.path.exists(f"{ROOT}/ladder.json") else {}
    out = {"ladder": ladder, "tasks": {}}
    for task in TASKS:
        runs = defaultdict(list)
        for d in sorted(glob.glob(f"{ROOT}/runs/{task}/w*_s*")):
            w = int(re.search(r"/w(\d+)_s", d).group(1))
            runs[w].append(load_run(d))
        res = {}
        # step-matched grid: the largest step save every run of every size reached
        all_steps = [
            set(t for t in r["rows"] if t.startswith("s")) for rs in runs.values() for r in rs
        ]
        common = set.intersection(*all_steps) if all_steps else set()
        step_tag = max(common, key=lambda t: int(t[1:])) if common else None
        for w, rs in sorted(runs.items()):
            e = {}
            e["params_M"] = rs[0]["info"].get("wm_params", 0) / 1e6
            e["seeds"] = len(rs)
            sps = [r["summary"]["steps_per_sec"] for r in rs if r["summary"]]
            e["imagined_steps_per_s"] = ms(sps)
            e["steps_in_budget_M"] = ms(
                [r["summary"]["env_steps"] / 1e6 for r in rs if r["summary"]]
            )
            e["policy_gpu_h"] = ms([r["summary"]["gpu_hours"] for r in rs if r["summary"]])
            for h in HOURS:
                e[f"real_success@{h}h"] = ms([real_of(at_hours(r, h)) for r in rs])
                e[f"imagined_success@{h}h"] = ms(
                    [(at_hours(r, h) or {}).get("imagined/success") for r in rs]
                )
            fin = [r["rows"].get("final") for r in rs]
            e["real_success_final"] = ms([real_of(x) for x in fin])
            e["real_reached_final"] = ms([real_of(x, "real/reached") for x in fin])
            e["real_damage_rate_final"] = ms([real_of(x, "real/damage_rate") for x in fin])
            e["real_died_final"] = ms([real_of(x, "real/died") for x in fin])
            e["imagined_success_final"] = ms([(x or {}).get("imagined/success") for x in fin])
            e["imagined_reached_final"] = ms([(x or {}).get("imagined/reached") for x in fin])
            e["gap_final"] = ms([gap(x) for x in fin])
            e["best_along_curve"] = ms(
                [max([real_of(v) for v in r["rows"].values() if real_of(v) is not None] or [None], key=lambda z: -1 if z is None else z) for r in rs]
            )  # fmt: skip
            cs = [confusion(x) for x in fin]
            cs = [c for c in cs if c]
            e["confusion_final"] = {k: ms([c[k] for c in cs]) for k in cs[0]} if cs else None
            if step_tag:
                e["step_matched_tag"] = step_tag
                e["real_success@step_matched"] = ms([real_of(r["rows"].get(step_tag)) for r in rs])
                e["gap@step_matched"] = ms([gap(r["rows"].get(step_tag)) for r in rs])
            curves = []
            for r in rs:
                pts = sorted(
                    (v["gpu_hours"], v["env_steps"], real_of(v), v["imagined/success"], gap(v), t)
                    for t, v in r["rows"].items()
                )
                curves.append(pts)
            e["curves"] = curves
            res[f"w{w}"] = e
        # ceiling: PPO in ViZDoom
        ceil = []
        for d in sorted(glob.glob(f"{ROOT}/runs/{task}/real_s*")):
            pts = []
            for p in glob.glob(f"{d}/policy_*.real.json"):
                tag = re.search(r"policy_(.+)\.real\.json", p).group(1)
                st = jload(p)["summary"]["real/success"]
                n = int(tag[1:]) if tag.startswith("s") and tag[1:].isdigit() else None
                pts.append((tag, n, st))
            ceil.append(pts)
        res["ppo_in_vizdoom"] = ceil
        base = {}
        for pol in ("scripted", "random", "keys"):
            p = f"{ROOT}/baselines/{task}_{pol}.real.json"
            if os.path.exists(p):
                base[pol] = jload(p)["summary"]
        res["baselines_real"] = base
        wmb = {}
        for p in sorted(glob.glob(f"{ROOT}/baselines/wm_w*.json")):
            b = jload(p)
            wmb[b["tag"]] = {
                k.split("/")[1]: {kk: vv for kk, vv in v.items() if kk != "per_start"}
                for k, v in b.items()
                if k.startswith(task + "/")
            }
        res["baselines_imagined"] = wmb
        out["tasks"][task] = res
    json.dump(out, open(f"{ROOT}/results.json", "w"), indent=1)
    print(
        json.dumps(
            {
                t: {
                    w: {k: v for k, v in e.items() if k != "curves"}
                    for w, e in r.items()
                    if w.startswith("w")
                }
                for t, r in out["tasks"].items()
            },
            indent=1,
        )[:6000]
    )


if __name__ == "__main__":
    main()


def figure(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = [t for t in TASKS if t in out["tasks"]]
    fig, axes = plt.subplots(len(tasks), 3, figsize=(13, 3.6 * len(tasks)), squeeze=False)
    cmap = plt.get_cmap("viridis")
    for r, task in enumerate(tasks):
        res = out["tasks"][task]
        sizes = sorted([k for k in res if k.startswith("w")], key=lambda k: int(k[1:]))
        for j, wk in enumerate(sizes):
            col = cmap(j / max(1, len(sizes) - 1))
            e = res[wk]
            lab = f"{e['params_M']:.0f}M"
            for ax, xi in ((axes[r, 0], 0), (axes[r, 1], 1)):
                grid = {}
                for curve in e["curves"]:
                    for pt in curve:
                        tag = pt[5]
                        if pt[2] is None:
                            continue
                        if xi == 0 and tag.startswith("h"):  # the nominal save grids
                            x = float(tag[1:])
                        elif xi == 0 and tag == "final":
                            x = 1.5
                        elif xi == 1 and tag.startswith("s"):
                            x = int(tag[1:])
                        else:
                            continue
                        grid.setdefault(x, []).append(pt[2])
                xs = sorted(x for x in grid if xi == 0 or x > 0)
                m = np.array([np.mean(grid[x]) for x in xs]) * 100
                s = np.array([np.std(grid[x]) for x in xs]) * 100
                ax.plot(xs, m, "-o", ms=3, color=col, label=lab)
                ax.fill_between(xs, m - s, m + s, color=col, alpha=0.15)
            g = e["gap_final"]
            if g:
                axes[r, 2].bar(j, g[0], yerr=g[1], color=col)
        b = res.get("baselines_real", {})
        for ax in axes[r, :2]:
            if "scripted" in b:
                ax.axhline(
                    b["scripted"]["real/success"] * 100, ls=":", color="k", lw=1, label="scripted"
                )
            if "random" in b:
                ax.axhline(
                    b["random"]["real/success"] * 100, ls="--", color="grey", lw=1, label="random"
                )
        cpts = {}
        for run in res.get("ppo_in_vizdoom", []):
            for tag, n, st in run:
                if n:
                    cpts.setdefault(n, []).append(st)
        if cpts:
            xs = sorted(cpts)
            m = np.array([np.mean(cpts[x]) for x in xs]) * 100
            axes[r, 1].plot(xs, m, "-s", color="crimson", ms=3, label="PPO in ViZDoom")
            axes[r, 0].axhline(
                m[-1],
                color="crimson",
                lw=1,
                ls="-.",
                label=f"PPO in ViZDoom ({xs[-1] / 1e6:.0f}M steps)",
            )
        axes[r, 0].set_xlabel("policy-training GPU-hours")
        axes[r, 1].set_xlabel("env steps")
        axes[r, 1].set_xscale("log")
        for ax in axes[r, :2]:
            ax.set_ylabel(f"{task}: real success (%)")
        axes[r, 2].set_xticks(range(len(sizes)))
        axes[r, 2].set_xticklabels([f"{res[w]['params_M']:.0f}M" for w in sizes])
        axes[r, 2].axhline(0, color="k", lw=0.8)
        axes[r, 2].set_ylabel("imagination gap (imagined - real return)")
        axes[r, 0].legend(fontsize=7)
    for c, t in enumerate(
        [
            "(a) success vs policy GPU-h",
            "(b) success vs env steps",
            "(c) imagination gap, final policies",
        ]
    ):
        axes[0, c].set_title(t, fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{ROOT}/fig_vizdoom_rl.png", dpi=150)
    fig.savefig(f"{ROOT}/fig_vizdoom_rl.pdf")


if __name__ == "__main__" and os.environ.get("VZRL_FIG", "1") == "1":
    figure(json.load(open(f"{ROOT}/results.json")))
