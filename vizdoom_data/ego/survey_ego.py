"""Phase 1 of the second-dataset project: score ego candidates on the curated maps.

For each (agent, map) one episode of `--minutes` against a fixed, per-map set of named bots (the same
for every agent, so agents are compared on equal footing). Per episode: frags / deaths / suicides per
10 min, and behaviour statistics from the executed button vectors and the ego's trajectory.

    .venv-sf/bin/python -m ego.survey_ego --out DIR --procs 200 [--runs r0_all_default,...] [--every 8]

Writes DIR/results.jsonl (one line per episode; resumable: finished (agent, map, seed) are skipped).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

RUNS = [
    "r0_all_default",
    "r2_all_aggr",
    "r3_all_survivor",
    "r4_s1_default",
    "r5_s2_default",
    "r6_all_explorer",
    "r7_all_frags",
]
SCRIPTED = {
    "heur_default": {},
    "heur_aggr": {"aggr": 1.0, "strafe": 0.8, "turn_noise": 0.05},
    "heur_calm": {"aggr": 0.5, "strafe": 0.2, "turn_noise": 0.15, "wander_turn": 0.06},
}
BUTTONS = [
    "MOVE_FORWARD",
    "MOVE_BACKWARD",
    "MOVE_RIGHT",
    "MOVE_LEFT",
    "TURN_LEFT",
    "TURN_RIGHT",
    "ATTACK",
    "SPEED",
    "USE",
    "SELECT_NEXT_WEAPON",
    "SELECT_PREV_WEAPON",
]


def episode(task):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    from ego.agents import make_agent
    from ego.episode_env import make_episode_env, pick_bots

    t0 = time.time()
    spec, map_, seed, minutes, nbots, render_res = (
        task[k] for k in ("spec", "map", "seed", "minutes", "bots", "render_res")
    )
    bots = pick_bots(np.random.default_rng(zlib.crc32(f"{map_}/{seed}".encode())), nbots)
    agent = make_agent(spec, seed)
    cfg = getattr(agent, "cfg", None) or getattr(getattr(agent, "inner", None), "cfg", None)
    env = make_episode_env(
        map_, bots, seed, minutes, render_res=render_res, objects=agent.needs_objects, cfg=cfg
    )
    if hasattr(agent, "bind"):
        agent.bind(env)
    obs, info = env.reset(seed=seed)
    agent.reset()
    game = env.unwrapped.game

    n = 0
    press = np.zeros(len(BUTTONS))
    dist = 0.0
    still = 0
    turn = 0.0
    prev = None
    cells = set()
    cells_life = []
    dead_steps = 0
    weap = {}
    switches = 0
    prev_w = None
    prev_deaths = 0
    prev_frags = 0
    suicides = 0
    while True:
        a = agent.act(obs, info, game)
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            break
        n += 1
        ex = game.get_last_action()
        press += np.asarray(ex[: len(BUTTONS)]) != 0
        x, y, ang = info.get("POSITION_X", 0.0), info.get("POSITION_Y", 0.0), info.get("ANGLE", 0.0)
        dc, fc = info.get("DEATHCOUNT", 0), info.get("FRAGCOUNT", 0)
        if info.get("DEAD", 0):
            dead_steps += 1
        if dc != prev_deaths:
            cells_life.append(len(cells))
            cells = set()
            prev = None
            if fc < prev_frags:
                suicides += 1
        prev_deaths, prev_frags = dc, fc
        if prev is not None and not info.get("DEAD", 0):
            d = math.hypot(x - prev[0], y - prev[1])
            if d < 200:  # a teleport is not movement
                dist += d
                still += d < 1.0
                turn += abs((ang - prev[2] + 180) % 360 - 180)
        prev = (x, y, ang)
        cells.add((int(x // 128), int(y // 128)))
        w = int(info.get("SELECTED_WEAPON", 0))
        weap[w] = weap.get(w, 0) + 1
        if prev_w is not None and w != prev_w:
            switches += 1
        prev_w = w
    cells_life.append(len(cells))
    env.close()
    k = 10.0 / minutes
    alive = max(1, n - dead_steps)
    return dict(
        agent=spec["name"],
        kind=spec["kind"],
        run=spec.get("run"),
        frames=spec.get("frames"),
        map=map_,
        seed=seed,
        bots=bots,
        minutes=minutes,
        render_res=render_res,
        steps=n,
        frags=float(prev_frags),
        deaths=float(prev_deaths),
        suicides=suicides,
        frags_per10=round(prev_frags * k, 2),
        deaths_per10=round(prev_deaths * k, 2),
        hits=float(info.get("HITCOUNT", 0)),
        damage=float(info.get("DAMAGECOUNT", 0)),
        speed=round(dist / alive * 17.5, 1),  # map units / s while alive
        still_frac=round(still / alive, 3),
        turn_deg_s=round(turn / alive * 17.5, 1),
        cells_per_life=round(float(np.mean(cells_life)), 1),
        press_frac={b: round(float(p / max(1, n)), 4) for b, p in zip(BUTTONS, press)},
        weapon_frac={int(w): round(c / max(1, n), 3) for w, c in sorted(weap.items())},
        weapon_switches_per_min=round(switches / (n / 17.5 / 60), 2),
        wall_s=round(time.time() - t0, 1),
    )


def safe_episode(task):
    try:
        return episode(task)
    except Exception:
        return dict(error=traceback.format_exc(), task={k: v for k, v in task.items()})


def specs(runs, every, extra_last, train_dir=None, scripted=True):
    from ego.agents import TRAIN_DIR, ckpt_frames, milestones

    out = []
    for run in runs:
        ms = milestones(run, train_dir or TRAIN_DIR)
        idx = sorted(
            set(
                list(range(0, len(ms), every))
                + [len(ms) - 1]
                + [i for i in extra_last if i < len(ms)]
            )
        )
        for i in idx:
            out.append(
                dict(
                    kind="sf",
                    ckpt=ms[i],
                    run=run,
                    frames=ckpt_frames(ms[i]),
                    name=f"{run}@m{i:02d}",
                )
            )
    for name, p in SCRIPTED.items() if scripted else []:
        out.append(dict(kind="scripted", params=p, name=name))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--runs", default=",".join(RUNS))
    p.add_argument(
        "--every", type=int, default=8, help="milestone stride (milestones are 30 min apart)"
    )
    p.add_argument("--extra", default="0,1,2,3,4,6", help="milestone indices always included")
    p.add_argument("--maps", default="")
    p.add_argument("--seeds", default="1")
    p.add_argument("--minutes", type=float, default=10.0)
    p.add_argument("--bots", type=int, default=6)
    p.add_argument("--render_res", default="320x240")
    p.add_argument("--procs", type=int, default=os.cpu_count())
    p.add_argument("--limit", type=int, default=0, help="smoke: only the first N tasks")
    p.add_argument("--only", default="", help="comma list of agent names to keep")
    p.add_argument("--train_dir", default="")
    p.add_argument("--no_scripted", action="store_true")
    a = p.parse_args()
    from ego.sfenv import MAPS_ALL

    maps = a.maps.split(",") if a.maps else MAPS_ALL
    sp = specs(
        a.runs.split(",") if a.runs else [],
        a.every,
        [int(i) for i in a.extra.split(",") if i],
        a.train_dir or None,
        not a.no_scripted,
    )
    if a.only:
        keep = set(a.only.split(","))
        sp = [s for s in sp if s["name"] in keep]
    os.makedirs(a.out, exist_ok=True)
    res = os.path.join(a.out, "results.jsonl")
    done = set()
    if os.path.exists(res):
        for line in open(res):
            d = json.loads(line)
            if "error" not in d:
                done.add((d["agent"], d["map"], d["seed"], d["render_res"]))
    tasks = [
        dict(spec=s, map=m, seed=int(sd), minutes=a.minutes, bots=a.bots, render_res=a.render_res)
        for sd in a.seeds.split(",")
        for m in maps
        for s in sp
        if (s["name"], m, int(sd), a.render_res) not in done
    ]
    if a.limit:
        tasks = tasks[: a.limit]
    print(
        f"{len(sp)} agents x {len(maps)} maps: {len(tasks)} episodes to run on {a.procs} procs",
        flush=True,
    )
    t0 = time.time()
    with (
        mp.get_context("spawn").Pool(min(a.procs, max(1, len(tasks))), maxtasksperchild=4) as pool,
        open(res, "a") as f,
    ):
        for i, r in enumerate(pool.imap_unordered(safe_episode, tasks)):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if "error" in r:
                print("ERROR", r["error"][-600:], flush=True)
            elif i % 20 == 0:
                print(
                    f"[{i + 1}/{len(tasks)} {time.time() - t0:.0f}s] {r['agent']} {r['map']} f={r['frags_per10']} d={r['deaths_per10']} wall={r['wall_s']}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
