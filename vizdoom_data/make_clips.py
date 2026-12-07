import json

import cv2
import imageio
import numpy as np
from vzlib import *  # noqa: F403

PROJ = {
    "Rocket",
    "PlasmaBall",
    "BFGBall",
    "DoomImpBall",
    "CacodemonBall",
    "BaronBall",
    "FatShot",
    "ArachnotronPlasma",
    "RevenantTracer",
    "BFGExtra",
}
COLS = [
    (255, 80, 80),
    (80, 200, 80),
    (80, 160, 255),
    (255, 200, 0),
    (220, 80, 220),
    (0, 220, 220),
    (255, 140, 0),
    (160, 160, 255),
    (200, 255, 120),
    (255, 120, 160),
]


def walls(s):
    L = []
    for sec in s.sectors:
        for l in sec.lines:  # noqa: E741
            if l.is_blocking:
                L.append((l.x1, l.y1, l.x2, l.y2))
    return L


def render(s, L, bounds, size=480, t=0, extra=""):
    x0, y0, x1, y1 = bounds
    sc = (size - 20) / max(x1 - x0, y1 - y0)
    P = lambda x, y: (int(10 + (x - x0) * sc), int(size - 10 - (y - y0) * sc))
    im = np.full((size, size, 3), 20, np.uint8)
    for a, b, c, d in L:
        cv2.line(im, P(a, b), P(c, d), (110, 110, 110), 1)
    for o in s.objects:
        p = P(o.position_x, o.position_y)
        if o.category in ("Health", "Armor", "Ammo", "Weapon"):
            cv2.circle(im, p, 1, (70, 110, 70), -1)
        elif o.name in PROJ:
            cv2.drawMarker(im, p, (0, 0, 255), cv2.MARKER_DIAMOND, 9, 2)
        elif o.name == "BulletPuff":
            cv2.circle(im, p, 2, (0, 200, 255), -1)
        elif o.name in ("DeadMarine", "DeadDoomPlayer"):
            cv2.drawMarker(im, p, (90, 90, 90), cv2.MARKER_TILTED_CROSS, 6, 1)
        elif o.category == "Self" or o.category == "Player":
            ego = o.category == "Self"
            col = (255, 255, 255) if ego else COLS[o.id % len(COLS)]
            cv2.circle(im, p, 6 if ego else 5, col, -1)
            a = np.radians(o.angle)
            q = P(o.position_x + np.cos(a) * 90, o.position_y + np.sin(a) * 90)
            cv2.line(im, p, q, col, 2)
            if not ego:
                cv2.putText(
                    im, str(o.id), (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1
                )
            if o.velocity_x or o.velocity_y:
                q2 = P(o.position_x + o.velocity_x * 8, o.position_y + o.velocity_y * 8)
                cv2.line(im, p, q2, (0, 255, 255), 1)
    gv = s.game_variables
    cv2.putText(
        im,
        f"t={t} hp={gv[0]:.0f} armor={gv[1]:.0f} frags={gv[11]:.0f} deaths={gv[12]:.0f} n_obj={len(s.objects)} {extra}",
        (8, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (255, 255, 255),
        1,
    )
    return im


def clip(name, wad, m, bots, seed, cheats, secs=10, skip=2, warm=800):
    g = make_game(  # noqa: F405
        wad=wad,
        map_=m,
        res="640x480",
        bots=bots,
        seed=seed,
        extra_args="-nomonsters" + (" +sv_cheats 1" if cheats else ""),
    )
    g.new_episode()
    if cheats:
        g.send_game_command("give all")
    pol = Heuristic(np.random.default_rng(seed), aggr=1.0)  # noqa: F405
    s = g.get_state()
    L = walls(s)
    xs = [v for a, b, c, d in L for v in (a, c)]
    ys = [v for a, b, c, d in L for v in (b, d)]
    bounds = (min(xs), min(ys), max(xs), max(ys))
    for _ in range(warm // skip):
        gv = s.game_variables
        s, _d = step(g, pol.act(s, (gv[4], gv[5]), gv[7]), skip)  # noqa: F405
    frames = []
    states = []
    fps = 35 / skip
    for i in range(int(secs * fps)):
        gv = s.game_variables
        a = pol.act(s, (gv[4], gv[5]), gv[7])
        img = cv2.resize(s.screen_buffer, (640, 480))
        top = render(s, L, bounds, 480, i * skip)
        frames.append(np.concatenate([img, cv2.resize(top, (640, 480))], 1))
        states.append(
            dict(
                tic=i * skip,
                action=a,
                gv=[float(x) for x in gv],
                objs=[
                    [
                        o.id,
                        o.name,
                        o.category,
                        round(o.position_x, 2),
                        round(o.position_y, 2),
                        round(o.position_z, 2),
                        round(o.velocity_x, 3),
                        round(o.velocity_y, 3),
                        round(o.velocity_z, 3),
                        round(o.angle, 2),
                    ]
                    for o in s.objects
                ],
            )
        )
        s, _d = step(g, a, skip)  # noqa: F405
        if s is None:
            break
    w = imageio.get_writer(
        f"clips/{name}.mp4",
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=2,
        quality=7,
    )
    for f in frames:
        w.append_data(f)
    w.close()
    with open(f"samples/{name}_states.jsonl", "w") as f:
        f.writelines(json.dumps(st) + "\n" for st in states)
    g.close()
    print(name, len(frames), "frames", fps, "fps")


if __name__ == "__main__":
    clip("clip1_freedoom2_map01_6bots_cheatweapons", "freedoom2.wad", "map01", 6, 11, True)
    clip("clip2_freedoom2_map04_8bots", "freedoom2.wad", "map04", 8, 12, False)
    clip("clip3_cig_map01_6bots_cheatweapons", "cig", "map01", 6, 13, True)
