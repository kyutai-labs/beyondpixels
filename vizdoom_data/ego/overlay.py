"""Sanity overlay of a generated episode: game frame | top-down state (from the stored record only).

    .venv-sf/bin/python -m ego.overlay <out_dir> <key> <start_frame> <n_frames> <dst.mp4>

Top-down: walls (map geometry), players as discs in their slot colour (ego ringed white, view ray),
dead slots as crosses, projectiles as red diamonds, the 8 nearest items as small squares; the header
shows the ego HUD state and the executed keys. Also projects every alive player into the ego's view
(Doom: 90 deg horizontal FOV) as a tick on the game frame, which checks the slot colours and positions
against the pixels.
"""

import gzip
import json
import math
import sys

import cv2
import numpy as np


def main(out, key, start, n, dst):
    ep = f"{out}/episodes/{key}"
    meta = json.load(open(ep + ".meta.json"))
    geo = json.load(open(f"{out}/maps/{meta['map']}.json"))
    recs = [json.loads(l) for l in gzip.open(ep + ".physics.jsonl.gz", "rt")]  # noqa: E741
    acts = [json.loads(l)["keys"] for l in open(ep + ".jsonl")]  # noqa: E741
    cap = cv2.VideoCapture(ep + ".mp4")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    x0, y0, x1, y1 = geo["bounds"]
    S = 480
    sc = (S - 20) / max(x1 - x0, y1 - y0)
    P = lambda x, y: (int(10 + (x - x0) * sc), int(S - 10 - (y - y0) * sc))
    base = np.full((S, S, 3), 20, np.uint8)
    for l in geo["lines"]:  # noqa: E741
        cv2.line(base, P(l[0], l[1]), P(l[2], l[3]), (110, 110, 110) if l[4] else (55, 55, 55), 1)
    w = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), 17.5, (640 + S, S))
    for t in range(start, min(start + n, len(recs))):
        ok, fr = cap.read()
        if not ok:
            break
        r = recs[t]
        im = base.copy()
        fr = cv2.resize(fr, (640, 480), interpolation=cv2.INTER_NEAREST)
        ego = r["players"][0]
        ea = math.atan2(ego["yaw"]["s"], ego["yaw"]["c"])
        for k, p in enumerate(r["players"]):
            if not p["present"]:
                continue
            c = p["color"]
            col = (int(c["b"] * 255), int(c["g"] * 255), int(c["r"] * 255))
            q = P(p["location"]["x"], p["location"]["y"])
            if p["alive"]:
                cv2.circle(im, q, 6, col, -1)
                if k == 0:
                    cv2.circle(im, q, 8, (255, 255, 255), 1)
                a = math.atan2(p["yaw"]["s"], p["yaw"]["c"])
                cv2.line(
                    im,
                    q,
                    P(
                        p["location"]["x"] + 120 * math.cos(a),
                        p["location"]["y"] + 120 * math.sin(a),
                    ),
                    col,
                    1,
                )
                cv2.putText(im, str(k), (q[0] + 7, q[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
                if k > 0:  # project into the ego view
                    dx, dy = (
                        p["location"]["x"] - ego["location"]["x"],
                        p["location"]["y"] - ego["location"]["y"],
                    )
                    rel = (math.atan2(dy, dx) - ea + math.pi) % (2 * math.pi) - math.pi
                    if abs(rel) < math.pi / 4:
                        u = int(320 - math.tan(rel) / math.tan(math.pi / 4) * 320)
                        cv2.line(fr, (u, 0), (u, 25), col, 3)
                        cv2.putText(
                            fr,
                            f"{k}:{int(math.hypot(dx, dy))}",
                            (u - 10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            col,
                            1,
                        )
            else:
                cv2.drawMarker(im, q, col, cv2.MARKER_TILTED_CROSS, 10, 2)
        for p in r["projectiles"]:
            if p["present"]:
                cv2.drawMarker(
                    im,
                    P(p["location"]["x"], p["location"]["y"]),
                    (0, 0, 255),
                    cv2.MARKER_DIAMOND,
                    9,
                    2,
                )
        for it in r["items"]:
            if it["present"]:
                cv2.drawMarker(
                    im,
                    P(it["location"]["x"], it["location"]["y"]),
                    (80, 160, 80),
                    cv2.MARKER_SQUARE,
                    5,
                    1,
                )
        e = r["ego"]
        wpn = next((k for k in range(1, 8) if e[f"weapon_{k}"]), 0)
        cv2.putText(
            im,
            f"t={t} hp={e['health']:.0f} ar={e['armor']:.0f} w={wpn} am={e['ammo']:.0f} f={e['frags']:.0f} d={e['deaths']:.0f} dead={int(e['dead'])}",
            (5, 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
        )
        cv2.putText(
            im,
            " ".join(a.replace("MOVE_", "").replace("SELECT_", "") for a in acts[t]),
            (5, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (200, 200, 0),
            1,
        )
        w.write(np.concatenate([fr, im], 1))
    w.release()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
