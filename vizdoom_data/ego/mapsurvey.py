"""Static + dynamic survey of Freedoom2 maps for deathmatch suitability."""

import json
import multiprocessing as mp
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vizdoom as vzd

WEAPONS = {
    2001: "shotgun",
    2002: "chaingun",
    2003: "rocket",
    2004: "plasma",
    2005: "chainsaw",
    2006: "bfg",
    82: "ssg",
}
LOCKED = {26, 27, 28, 32, 33, 34, 99, 133, 134, 135, 136, 137}
EXITS = {11, 51, 52, 124, 197, 198}


def read_wad(path):
    b = open(path, "rb").read()
    n, off = struct.unpack("<4xii", b[:12])
    lumps = [struct.unpack("<ii8s", b[off + 16 * i : off + 16 * i + 16]) for i in range(n)]
    return b, [(p, s, nm.rstrip(b"\0").decode()) for p, s, nm in lumps]


def survey_static(path):
    b, lumps = read_wad(path)
    out = {}
    for i, (_, _, nm) in enumerate(lumps):
        if not (nm.startswith("MAP") and len(nm) == 5):
            continue
        lm = {lumps[j][2]: lumps[j] for j in range(i + 1, i + 11)}
        th = b[lm["THINGS"][0] : lm["THINGS"][0] + lm["THINGS"][1]]
        things = [struct.unpack("<hhhhh", th[k : k + 10]) for k in range(0, len(th), 10)]
        ld = b[lm["LINEDEFS"][0] : lm["LINEDEFS"][0] + lm["LINEDEFS"][1]]
        lines = [struct.unpack("<hhhhhhh", ld[k : k + 14]) for k in range(0, len(ld), 14)]
        vx = b[lm["VERTEXES"][0] : lm["VERTEXES"][0] + lm["VERTEXES"][1]]
        V = np.array([struct.unpack("<hh", vx[k : k + 4]) for k in range(0, len(vx), 4)])
        dm = [t for t in things if t[3] == 11]
        # things flagged multiplayer-only (flag 16) count too; skip "not in DM"? (vanilla has no such flag)
        w = {}
        for t in things:
            if t[3] in WEAPONS:
                w[WEAPONS[t[3]]] = w.get(WEAPONS[t[3]], 0) + 1
        out[nm.lower()] = dict(
            dm_starts=len(dm),
            coop_starts=sum(t[3] in (1, 2, 3, 4) for t in things),
            bbox=[int(np.ptp(V[:, 0])), int(np.ptp(V[:, 1]))],
            n_lines=len(lines),
            locked=sum(l[3] in LOCKED for l in lines),  # noqa: E741
            weapons=w,
        )
    return out


def dyn(args):
    m, secs = args
    from vzlib import Heuristic, make_game, step

    g = make_game(
        map_=m,
        bots=6,
        objects=False,
        timelimit_min=secs / 60 + 1,
        extra_args="-nomonsters +sv_noexit 1",
        seed=7,
    )
    g.new_episode()
    pol = Heuristic(np.random.default_rng(0))
    s = g.get_state()
    pos = []
    t0 = g.get_episode_time()
    while s is not None and g.get_episode_time() - t0 < secs * 35:
        gv = s.game_variables
        s, _ = step(g, pol.act(s, (gv[4], gv[5]), gv[7]), 2)
        if s is not None:
            pos.append((s.game_variables[4], s.game_variables[5]))
    # bot frag activity from scoreboard

    fr = [
        g.get_game_variable(getattr(vzd.GameVariable, f"PLAYER{i}_FRAGCOUNT")) for i in range(1, 8)
    ]
    P = np.array(pos)
    cov = len({(int(x // 128), int(y // 128)) for x, y in P})
    ego = (
        g.get_game_variable(vzd.GameVariable.FRAGCOUNT),
        g.get_game_variable(vzd.GameVariable.DEATHCOUNT),
    )
    g.close()
    return m, dict(
        frags_all_per_min=round(sum(max(0, f) for f in fr) / (secs / 60), 2),
        ego_frags=ego[0],
        ego_deaths=ego[1],
        ego_cells128=cov,
    )


if __name__ == "__main__":
    st = survey_static(os.path.join(os.path.dirname(vzd.__file__), "freedoom2.wad"))
    maps = [f"map{i:02d}" for i in range(1, 33)]
    with mp.get_context("spawn").Pool(16) as p:
        D = dict(p.map(dyn, [(m, 180) for m in maps]))
    for m in maps:
        print(m, json.dumps(st.get(m)), json.dumps(D.get(m)))
