"""Record fresh games for testing the slot tracker, with engine ground truth on identity.

Ground truth comes from the ZDoom console log (+logfile): "<name> joined the game" when a bot joins and an
obituary "<name> ..." at every death. Each step we store the player objects, the per-player frag counters
and any console lines printed during that step. The tracker never reads these console lines.

    .venv/bin/python -m ego.record_slots --out DIR --maps map01,map04 --bots 8 --minutes 5 --seeds 1,2
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import tempfile

import numpy as np
import vizdoom as vzd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from vzlib import Heuristic, make_game, step  # noqa: E402

FRAGVARS = [getattr(vzd.GameVariable, f"PLAYER{i}_FRAGCOUNT") for i in range(1, 17)]


def record(args):
    map_, bots, minutes, seed, out = args
    tmp = tempfile.mkdtemp(prefix="vzslot_")
    lf = os.path.join(tmp, "console.log")
    g = make_game(
        map_=map_,
        bots=bots,
        timelimit_min=minutes,
        seed=seed,
        res="320x240",
        hud=False,
        extra_args=f"-nomonsters +sv_noexit 1 +logfile {lf}",
        extra_vars=FRAGVARS[: bots + 1],
    )
    assert len(g.get_available_game_variables()) == 19 + bots + 1
    g.new_episode()
    pol = Heuristic(np.random.default_rng(seed), aggr=0.9)
    s = g.get_state()
    pos = 0
    path = os.path.join(out, f"slots_{map_}_b{bots}_s{seed}.jsonl")
    n = 0
    with open(path, "w") as f:
        f.write(json.dumps(dict(map=map_, bots=bots, seed=seed, frameskip=2)) + "\n")
        while s is not None:
            gv = s.game_variables
            s, died = step(g, pol.act(s, (gv[4], gv[5]), gv[7]), 2)
            if s is None:
                break
            sz = os.path.getsize(lf) if os.path.exists(lf) else 0
            lines = []
            if sz > pos:
                with open(lf, errors="replace") as fl:
                    fl.seek(pos)
                    lines = [
                        l
                        for l in fl.read().splitlines()  # noqa: E741
                        if l and not l.startswith("Picked up")  # noqa: E741
                    ]
                pos = sz
            nv = len(gv)  # noqa: F841
            frags = [float(x) for x in s.game_variables[-(bots + 1) :]]
            players = [
                [
                    o.id,
                    o.category,
                    round(o.position_x, 1),
                    round(o.position_y, 1),
                    round(o.position_z, 1),
                    round(o.angle, 1),
                ]
                for o in s.objects
                if o.category in ("Player", "Self")
            ]
            f.write(
                json.dumps(
                    dict(tic=s.tic, players=players, frags=frags, console=lines, ego_died=died)
                )
                + "\n"
            )
            n += 1
    g.close()
    try:
        os.remove(lf)
        os.rmdir(tmp)
    except OSError:
        pass
    return path, n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--maps", default="map01,map04,map15,map25")
    p.add_argument("--bots", default="4,8")
    p.add_argument("--minutes", type=float, default=5)
    p.add_argument("--seeds", default="1,2")
    p.add_argument("--procs", type=int, default=16)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [
        (m, int(b), a.minutes, int(s), a.out)
        for m in a.maps.split(",")
        for b in a.bots.split(",")
        for s in a.seeds.split(",")
    ]
    with mp.get_context("spawn").Pool(min(a.procs, len(jobs))) as pool:
        for path, n in pool.imap_unordered(record, jobs):
            print(path, n, flush=True)


if __name__ == "__main__":
    main()
