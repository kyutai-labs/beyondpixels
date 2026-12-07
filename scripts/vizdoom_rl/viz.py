"""Clips: a policy playing from held-out starts in the real engine. Left, the ego's 320x240 view
(HUD on); right, a top-down plot of the state the policy sees (map lines, the ego and its view
direction, live players, the 8 listed items, the nav target / combat line of sight), at 17.5 fps
(the policy acts every 2nd frame). An optional imagined rollout (states saved by imagine_traj in
diagnose.py) is drawn in the top-down panel as a faded trail.

    run_engine.sh scripts/vizdoom_rl/viz.py --task nav --policy <pt|scripted> --starts 3 17 --out <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess

import common as C
import cv2
import engine as E
import numpy as np
import real_env as R
import torch

from training.hub import resolve_path

W, Hh = 320, 240
TD = 240  # top-down panel size


def topdown(geo_lines, row, target, task, center, scale, trail=None, imag=None, label=""):
    img = np.full((TD, TD, 3), 255, np.uint8)

    def px(x, y):
        return (int(TD / 2 + (x - center[0]) * scale), int(TD / 2 - (y - center[1]) * scale))

    for x1, y1, x2, y2 in geo_lines:
        cv2.line(img, px(x1, y1), px(x2, y2), (120, 120, 120), 1, cv2.LINE_AA)
    if imag is not None:
        for p in imag:
            cv2.circle(img, px(*p), 2, (230, 170, 120), -1)
    if trail is not None:
        for p in trail:
            cv2.circle(img, px(*p), 1, (60, 160, 60), -1)
    for k in range(8):
        if row[C.I_PRESENT[k]] > 0.5:
            x, y = row[C.I_LOC[k][0]], row[C.I_LOC[k][1]]
            kind = int(np.argmax([row[c] for c in C.I_KIND[k]]))
            col = [(0, 0, 220), (220, 120, 0), (0, 160, 200), (120, 0, 120), (0, 200, 200)][kind]
            cv2.rectangle(
                img, (px(x, y)[0] - 2, px(x, y)[1] - 2), (px(x, y)[0] + 2, px(x, y)[1] + 2), col, -1
            )
    if task == "nav" and target is not None:
        cv2.drawMarker(img, px(target[0], target[1]), (0, 0, 255), cv2.MARKER_STAR, 12, 2)
    for k in range(1, 9):
        if row[C.P_PRESENT[k]] > 0.5 and row[C.P_ALIVE[k]] > 0.5:
            cv2.circle(img, px(row[C.P_LOC[k][0]], row[C.P_LOC[k][1]]), 4, (0, 0, 200), -1)
    ex, ey = row[C.P_LOC[0][0]], row[C.P_LOC[0][1]]
    c, s = row[C.P_YAW[0][0]], row[C.P_YAW[0][1]]
    cv2.circle(img, px(ex, ey), 5, (0, 150, 0), -1)
    cv2.line(img, px(ex, ey), px(ex + 60 * c, ey + 60 * s), (0, 150, 0), 2)
    cv2.putText(img, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def clip(task, spec, i, st, out_path, imag=None):
    key, f0 = st["key"][i], int(st["f0"][i])
    geo = C.MapGeometry()
    lines = geo.lines[int(st["map_id"][i])]
    lines = lines[lines[:, 0] < 1e5].numpy()
    eng = E.Engine(key, render_res="320x240")
    s = eng.goto(f0)
    row, var = R._row(eng, s, None, 0.0)
    tk = C.Task(task, geo)
    target = st["target"][i]
    tk.reset(row, st["map_id"][i : i + 1], target[None])
    pol = None
    if spec not in ("scripted", "random"):
        pol = C.Policy()
        pol.load_state_dict(torch.load(resolve_path(spec), map_location="cpu", weights_only=True))
    gen = torch.Generator().manual_seed(12345 + i)
    center = (float(row[0, C.P_LOC[0][0]]), float(row[0, C.P_LOC[0][1]]))
    scale = TD / 1400.0
    frames, trail = [], []
    prev_h = float(var.get("HEALTH", 0))

    def frame(s, row, t, label):
        scr = s.screen_buffer
        if scr.ndim == 3 and scr.shape[0] == 3:
            scr = np.transpose(scr, (1, 2, 0))
        scr = cv2.cvtColor(np.ascontiguousarray(scr), cv2.COLOR_RGB2BGR)
        trail.append((float(row[0, C.P_LOC[0][0]]), float(row[0, C.P_LOC[0][1]])))
        td = topdown(lines, row[0].numpy(), target.numpy(), task, center, scale, trail,
                     None if imag is None else imag[: t + 1], label)  # fmt: skip
        frames.append(
            np.concatenate([scr, td if td.shape[0] == Hh else cv2.resize(td, (Hh, Hh))], 1)
        )

    frame(s, row, 0, "t=0.0s")
    for t in range(tk.H):
        obs = C.observe(row, tk, t)
        if spec == "scripted":
            a = C.scripted(row, tk, t)
        elif spec == "random":
            a = torch.randint(0, C.N_ACTIONS, (1,), generator=gen)
        else:
            with torch.no_grad():
                a = C.sample(pol.pi(obs), gen)
        b = C.ACTION_TABLE[a[0]].tolist()
        for half in range(2):  # 2 dataset frames per policy step: record both
            s = eng.step(b, C.TICS // 2)
            row, var = R._row(eng, s, prev_h, 0.0)
            if half == 0:
                frame(s, row, t, f"t={(2 * t + 1) / 17.5:.1f}s")
        tk.step(row, a)
        prev_h = float(var.get("HEALTH", 0))
        status = "SUCCESS" if tk.success[0] else ("died" if tk.died[0] else "")
        frame(s, row, t + 1, f"t={(2 * t + 2) / 17.5:.1f}s {status}")
        if not tk.alive[0]:
            for _ in range(10):
                frames.append(frames[-1])
            break
    eng.close()
    import imageio_ffmpeg

    h, w = frames[0].shape[:2]
    p = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{w}x{h}", "-r", "17.5", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out_path],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()
    return dict(
        start=i, key=key, f0=f0, success=bool(tk.success[0]), died=bool(tk.died[0]), path=out_path
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--starts", type=int, nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    st = torch.load(C.ROOT / f"starts/{a.task}_test.pt", weights_only=False)
    res = [clip(a.task, a.policy, i, st, f"{a.out}/{a.name}_start{i}.mp4") for i in a.starts]
    print(json.dumps(res))


if __name__ == "__main__":
    main()
