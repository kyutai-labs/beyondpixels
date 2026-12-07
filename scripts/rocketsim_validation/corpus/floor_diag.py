# ruff: noqa: UP031 - ported verbatim from the pre-release validation
"""Diagnostic: is the sub-frame-corrected floor restitution biased by contact phase?

If the correction is unbiased, the corrected ratio must not depend on where inside
the 50 ms sampling interval the bounce actually happened (u1).

Ported from the original validation code. (first 60 episodes of shard 00, as before).
Writes <out>/out_floor_diag.json.
"""

import argparse
import glob
import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure_physics as M


def diag(path):
    ep = M.load_episode(path)
    bl, bv = ep["bl"], ep["bv"]
    cars, present, score = ep["cars"], ep["present"], ep["score"]
    ok = M.valid_transition(bl, bv, score)
    live = present & ~(cars[:, :, 13] > 0.5)
    d = np.linalg.norm(cars[:, :, 0:3] - bl[None], axis=2)
    d = np.where(live, d, np.inf)
    near = np.nan_to_num(np.nanmin(d, axis=0), nan=np.inf)
    cand = np.flatnonzero(
        (bv[:-1, 2] < -300)
        & (bv[1:, 2] > 0)
        & ((bl[:-1, 2] < 130) | (bl[1:, 2] < 130))
        & ok
        & (near[:-1] > 300)
        & (near[1:] > 300)
    )
    rows = []
    g, R, DT = M.G_ASSUMED, M.BALL_R, M.DT
    for i in cand:
        vzb, vza = bv[i, 2], bv[i + 1, 2]
        z0, z1 = bl[i, 2], bl[i + 1, 2]
        D = vzb * vzb + 2 * g * (z0 - R)
        D2 = vza * vza + 2 * g * (z1 - R)
        if D < 0 or D2 < 0:
            continue
        u1 = (vzb + math.sqrt(D)) / g
        u2 = DT - (-vza + math.sqrt(D2)) / g
        if not (0 <= u1 <= DT and 0 <= u2 <= DT) or abs(u1 - u2) > 0.015:
            continue
        vzbc = vzb - g * u1
        vzac = vza + g * (DT - u2)
        if vzbc >= -50 or vzac <= 0:
            continue
        rows.append((u1, u2, (-vzac / vzbc) * math.exp(-M.DRAG_K * DT), -vza / vzb, abs(vzb)))
    return np.array(rows) if rows else np.zeros((0, 5))


def run(physics_dir, out_json=None, n_files=60, procs=30):
    files = sorted(glob.glob(os.path.join(physics_dir, "*.physics.jsonl")))[:n_files]
    with Pool(procs) as p:
        rs = [r for r in p.map(diag, files) if len(r)]
    a = np.concatenate(rs)
    out = {
        "n": len(a),
        "median_corrected": float(np.median(a[:, 2])),
        "median_naive": float(np.median(a[:, 3])),
        "median_abs_u1_minus_u2_s": float(np.median(np.abs(a[:, 0] - a[:, 1]))),
        "by_contact_phase": [],
    }
    print("N", len(a))
    print("median corrected %.4f  naive %.4f" % (out["median_corrected"], out["median_naive"]))
    print("median |u1-u2| %.5f s" % out["median_abs_u1_minus_u2_s"])
    print("\ncorrected ratio vs sub-frame contact time u1:")
    for lo in np.arange(0, 0.05, 0.005):
        m = (a[:, 0] >= lo) & (a[:, 0] < lo + 0.005)
        if m.sum() > 20:
            row = {
                "u1_lo": float(lo),
                "n": int(m.sum()),
                "median_corrected": float(np.median(a[m, 2])),
                "median_naive": float(np.median(a[m, 3])),
            }
            out["by_contact_phase"].append(row)
            print(
                "  u1 %.3f-%.3f N=%5d  med corr %.4f  med naive %.4f"
                % (lo, lo + 0.005, row["n"], row["median_corrected"], row["median_naive"])
            )
    if out_json:
        with open(out_json, "w") as f:
            json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("physics_dir")
    ap.add_argument("--json", default=None)
    ap.add_argument("--procs", type=int, default=30)
    a = ap.parse_args()
    run(a.physics_dir, a.json, procs=a.procs)
