"""results.md tables from results.json, ladder.json, baselines/*.json and diagnose_walls.json."""

from __future__ import annotations

import json
import os

import numpy as np

ROOT = os.environ.get(
    "VIZDOOM_RL_ROOT", f"{os.environ.get('LOG_ROOT', 'runs')}/vizdoom/rl_imagination"
)


def f(m, scale=100, nd=1):
    return "-" if not m else f"{m[0] * scale:.{nd}f} ± {m[1] * scale:.{nd}f}"


def main():
    r = json.load(open(f"{ROOT}/results.json"))
    lad = json.load(open(f"{ROOT}/ladder.json"))
    walls = (
        json.load(open(f"{ROOT}/diagnose_walls.json"))
        if os.path.exists(f"{ROOT}/diagnose_walls.json")
        else {}
    )
    L = []
    L.append(
        "## Transition-model ladder (vizdoom_v1, tf_delta recipe, batch 96 x 8, lr 8.66e-5, 50k steps)\n"
    )
    L.append(
        "| model | width | params | val loss_total @50k | position | velocity | orientation | flags | run |"
    )
    L.append("|---|---|---|---|---|---|---|---|---|")
    for k, v in sorted(lad.items(), key=lambda kv: kv[1]["width"]):
        p = v["params"] or 0
        vv = v["val"]
        L.append(
            f"| {p / 1e6:.0f}M | {v['width']} | {p / 1e6:.1f}M | {vv.get('loss_total', float('nan')):.4f} | {vv.get('loss_position', 0):.4f} | {vv.get('loss_velocity', 0):.4f} | {vv.get('loss_orientation', 0):.4f} | {vv.get('loss_flags', 0):.4f} | `{v['run']}` |"
        )
    L.append("")
    for task in ("nav", "combat"):
        res = r["tasks"][task]
        sizes = sorted([k for k in res if k.startswith("w")], key=lambda k: int(k[1:]))
        tag = res[sizes[0]].get("step_matched_tag")
        L.append(
            f"## Task `{task}` (1.5 GPU-h per policy, 3 seeds, 1,024 held-out starts, success in the real engine, %)\n"
        )
        L.append(
            f"| model | imagined steps/s | steps in 1.5 GPU-h | success @0.25 GPU-h | @0.5 | @1.0 | @1.5 (final) | best along curve | step-matched @{tag} | imagined success (final) | gap imag − real return (final) |"
        )
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for w in sizes:
            e = res[w]
            sps = e["imagined_steps_per_s"]
            L.append(
                f"| {e['params_M']:.0f}M | {sps[0]:.0f} ± {sps[1]:.0f} | {e['steps_in_budget_M'][0]:.1f}M | {f(e['real_success@0.25h'])} | {f(e['real_success@0.5h'])} | {f(e['real_success@1.0h'])} | {f(e['real_success_final'])} | {f(e['best_along_curve'])} | {f(e.get('real_success@step_matched'))} | {f(e['imagined_success_final'])} | {f(e['gap_final'], 1, 2)} |"
            )
        ceil = {}
        for run in res["ppo_in_vizdoom"]:
            for t, n, s in run:
                ceil.setdefault(t, []).append(s)
        b = res["baselines_real"]
        cs = (
            lambda t: f"{np.mean(ceil[t]) * 100:.1f} ± {np.std(ceil[t], ddof=1) * 100:.1f}"
            if t in ceil
            else "-"
        )  # noqa: E731
        L.append(
            f"| PPO in ViZDoom (3 seeds; at 1M / 4M / {tag} / 16M steps) | | | {cs('s1000000')} (1M) | {cs('s4000000')} (4M) | | {cs('s16000000')} (16M) | | {cs(tag)} | | |"
        )
        for p in ("scripted", "random", "keys"):
            if p in b:
                name = {"keys": "dataset ego's keys (open loop)"}.get(p, p)
                L.append(f"| {name} | | | | | | {b[p]['real/success'] * 100:.1f} | | | | |")
        L.append("")
        # extra real metrics
        L.append("Final policies, other real-engine measures (%): ")
        L.append(
            "| model | reached (nav) / damage dealt (combat) | died | confusion imagined×real: both | imagined only | real only | neither |"
        )
        L.append("|---|---|---|---|---|---|---|")
        for w in sizes:
            e = res[w]
            m2 = e["real_reached_final"] if task == "nav" else e["real_damage_rate_final"]
            c = e["confusion_final"] or {}
            L.append(
                f"| {e['params_M']:.0f}M | {f(m2)} | {f(e['real_died_final'])} | {f(c.get('both'))} | {f(c.get('imagined_only'))} | {f(c.get('real_only'))} | {f(c.get('neither'))} |"
            )
        if "scripted" in b:
            extra = (
                f"{b['scripted']['real/reached'] * 100:.1f}"
                if task == "nav"
                else f"{b['scripted']['real/damage_rate'] * 100:.1f}"
            )
            L.append(f"| scripted | {extra} | {b['scripted']['real/died'] * 100:.1f} | | | | |")
        L.append("")
        L.append(
            f"Policy-independent bias (`{task}`): policies of known real performance, closed loop in each model (imagined success %, imagined reach % for nav), and their real-engine action sequences replayed open loop ('same actions')."
        )
        L.append(
            "| model | scripted: imagined (reach) / real | random: imagined / real | dataset keys: imagined / real | same actions, scripted: imagined (reach) | own final policies, same actions: imagined / real (reach imag / real) |"
        )
        L.append("|---|---|---|---|---|---|")
        for w in sizes:
            p = f"{ROOT}/baselines/wm_{w}.json"
            if not os.path.exists(p):
                continue
            bw = json.load(open(p))
            g = lambda k: bw.get(f"{task}/{k}", {})  # noqa: E731
            own = [v for k, v in bw.items() if k.startswith(f"{task}/same_actions/")]
            oi = np.mean([o["imagined/success"] for o in own]) * 100 if own else float("nan")
            orr = np.mean([o["real/success"] for o in own]) * 100 if own else float("nan")
            ri = np.mean([o["imagined/reached"] for o in own]) * 100 if own else float("nan")
            rr = np.mean([o["real/reached"] or 0 for o in own]) * 100 if own else float("nan")
            sc, ra, ke, sa = g("scripted"), g("random"), g("keys"), g("same_actions_scripted")
            rch = lambda d: f" ({d.get('imagined/reached', 0) * 100:.0f})" if task == "nav" else ""  # noqa: E731
            L.append(
                f"| {res[w]['params_M']:.0f}M | {sc.get('imagined/success', 0) * 100:.1f}{rch(sc)} / {b['scripted']['real/success'] * 100:.1f} | {ra.get('imagined/success', 0) * 100:.1f} / {b['random']['real/success'] * 100:.1f} | {ke.get('imagined/success', 0) * 100:.1f} / {b['keys']['real/success'] * 100:.1f} | {sa.get('imagined/success', 0) * 100:.1f}{rch(sa)} | {oi:.1f} / {orr:.1f}"
                + (f" ({ri:.0f} / {rr:.0f})" if task == "nav" else "")
                + " |"
            )
        L.append("")
    if walls:
        L.append(
            "## Walls: does the imagined ego pass through the map's static blocking lines? (nav starts, closed loop)\n"
        )
        L.append(
            "| model | scripted: steps crossing a wall (%) | episodes with a crossing (%) | imagined reach (%) | ego speed (units/step) | random policy: steps crossing (%) |"
        )
        L.append("|---|---|---|---|---|---|")
        L.append(
            f"| real play (dataset futures) | {walls['data']['cross_step'] * 100:.2f} | | | | |"
        )
        for k, v in walls.items():
            if k == "data":
                continue
            s, ra = v["scripted"], v["random"]
            L.append(
                f"| {k} | {s['cross_step'] * 100:.1f} | {s['cross_ep'] * 100:.0f} | {s['reached'] * 100:.0f} | {s['speed']:.1f} | {ra['cross_step'] * 100:.1f} |"
            )
        L.append("")
    open(f"{ROOT}/results_tables.md", "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
