"""Gravity and ball drag, fitted jointly from the clean free-flight windows of real exemplar chunks.

Pure ballistic flight drifted tens of uu off in under a second even in bounce-, wall- and car-free
windows, which is how the missing drag term was found; with drag accounted for, gravity refits to
-650 against the histogram median's -660 (OBSERVATIONS.md #9).
"""

import math

from ..sim.world import FIELD_X, FIELD_Y, vlen, vsub


def _cars_far(frame, min_dist=350):
    b = frame["ball"]["location"]
    return all(
        vlen(
            vsub(
                (c["location"]["x"], c["location"]["y"], c["location"]["z"]),
                (b["x"], b["y"], b["z"]),
            )
        )
        >= min_dist
        for c in frame["cars"]
    )


def _clean_ballistic(frame, margin=250):
    b = frame["ball"]["location"]
    return b["z"] > 130 and abs(b["x"]) < FIELD_X - margin and abs(b["y"]) < FIELD_Y - margin


def _find_windows(frames, min_len=10):
    windows, run = [], []
    for i, fr in enumerate(frames):
        if _cars_far(fr) and _clean_ballistic(fr):
            run.append(i)
        else:
            if len(run) >= min_len:
                windows.append(run)
            run = []
    if len(run) >= min_len:
        windows.append(run)
    return windows


def fit_gravity_and_drag(exemplars):
    """Two independent fits from the same clean windows: drag from horizontal speed decay
    (unaffected by gravity, which only acts on z), then gravity from vz's rate of change once
    drag's contribution to it is subtracted out. Returns (gravity, drag, diagnostics)."""
    drag_rates = []
    for ex in exemplars:
        frames = ex["frames"]
        for run in _find_windows(frames):
            s, e = run[0], run[-1]
            v0, v1 = frames[s]["ball"]["velocity"], frames[e]["ball"]["velocity"]
            sp0, sp1 = math.hypot(v0["x"], v0["y"]), math.hypot(v1["x"], v1["y"])
            if sp0 > 50:
                drag_rates.append(math.log(sp1 / sp0) / ((e - s) * 0.05))
    if not drag_rates:
        return None, None, {"n_windows": 0}
    drag = sum(drag_rates) / len(drag_rates)

    g_estimates = []
    for ex in exemplars:
        frames = ex["frames"]
        for run in _find_windows(frames):
            for i in range(len(run) - 1):
                a = frames[run[i]]["ball"]["velocity"]["z"]
                b = frames[run[i + 1]]["ball"]["velocity"]["z"]
                dvzdt = (b - a) / 0.05
                vz_mid = (a + b) / 2
                g_estimates.append(dvzdt - drag * vz_mid)
    gravity = sum(g_estimates) / len(g_estimates)
    diag = {
        "n_windows": len(drag_rates),
        "n_vz_samples": len(g_estimates),
        "drag_rate_per_s": round(drag, 5),
        "drag_min": round(min(drag_rates), 5),
        "drag_max": round(max(drag_rates), 5),
        "gravity_uu_s2": round(gravity, 2),
    }
    return round(gravity, 2), round(drag, 5), diag
