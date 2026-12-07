"""RoLeSynth's car physics, measured on recorded matches (and, for checking, on generated ones).

    python scripts/fit_rolesynth_car.py --index <physics train index.json> --matches 300 \\
        --out packages/rlsynth/src/rlsynth/assets/car_fit.json
    python scripts/fit_rolesynth_car.py --index <generated mix index.json> --matches 100 \\
        --out <dir>/car_v7.json            # the same estimators on RoLeSynth's own output

One estimator per constant, every one a median over ground frame pairs selected by the KEYS that
were held (the corpus records them), so a constant is "what this input does", not a statistic of
how the bots happen to drive. Each comes with a 95% interval from a bootstrap over matches. A
frame pair (t, t+1) is used only if both frames are valid, the car is not demolished, and nothing
teleported it (a kickoff reset or a respawn moves a car > 300 uu in one frame).

    constant                    frames                                                estimator
    throttle_accel_uu_s2[bin]   ground, W only (no boost, brake, steer), not dodging   median d|v|/dt per 100 uu/s bin
    throttle_accel0_uu_s2,      the bins from 100 to 1400 uu/s                         least squares a = a0 (1 - v / fade)
      throttle_fade_uu_s
    throttle_top_speed_uu_s     W only, 1300-1600 uu/s, |d|v|/dt| < 30 (cruising)      median |v| (throttle stops pushing here)
    boost_accel_uu_s2           ground, W + boost, tank draining, 1500-2100 uu/s       median d|v|/dt (throttle adds 0 there)
    coast_decel_uu_s2           ground, no key, 300-1400 uu/s                          -median d|v|/dt
    brake_decel_uu_s2           ground, S only, moving forward faster than 300 uu/s    -median d|v|/dt
    max_speed_uu_s              all live frames                                        99.9th percentile of |v|
    supersonic_on_uu_s          is_supersonic 0 -> 1                                   median |v| at the onset
    boost_drain_per_s           boost held, tank 0.05-0.95 and dropping                median -d(tank)/dt
    jump_vz_uu_s[k]             has_jumped onset from the ground, k frames after       median vz
    dodge_dv_uu_s               is_dodging onset below 1200 uu/s (no speed cap)        median horizontal speed gain, 2 frames
    turn_rate_deg_s[bin]        ground, a steering key held, no powerslide             95th percentile of |yaw rate| (the limit)
    turn_held_deg_s[bin]        the same, the key held >= 3 frames (the response has    median |yaw rate| (full lock, sustained)
                                settled)
    yaw_response                a steering key pressed after 2 free frames and held 6,  median yaw rate on the press frame over its
                                800-1600 uu/s                                          median 3-5 frames later: the share of the
                                                                                       gap to full lock closed per frame

Yaw is the CAR's heading (from the rotation quaternion), not the direction of travel.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from rolesynth_matches import F, K, map_matches

DT = 0.05
SPEED_BINS = np.arange(0.0, 2401.0, 100.0)
JUMP_LAGS = 12


def yaw(q: np.ndarray) -> np.ndarray:
    """Heading of a car from its (x, y, z, w) quaternion."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def samples(m) -> dict[str, np.ndarray]:
    """Per-match samples for every estimator (runs in the reader's workers)."""
    out: dict[str, list] = {k: [] for k in ("thr", "boost", "coast", "brake", "speed", "ss_on",
                                            "drain", "jump", "dodge", "turn", "held",
                                            "onset")}  # fmt: skip
    for s in range(4):
        c, fl, ks = m.car[:, s], m.flags[:, s], m.keys[s]
        pos, vel, tank = c[:, :3], c[:, 3:6], c[:, 10]
        live = m.valid & ~fl[:, F["is_demolished"]]
        hop = np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1) < 300.0
        pair = live[:-1] & live[1:] & hop
        sxy = np.hypot(vel[:, 0], vel[:, 1])
        acc = np.diff(sxy) / DT
        ground = fl[:, F["is_on_ground"]] & ~fl[:, F["is_on_wall"]] & (pos[:, 2] < 50.0)
        g = pair & ground[:-1] & ground[1:] & ~fl[:-1, F["is_dodging"]] & ~fl[1:, F["is_dodging"]]
        W, S, B = ks[:-1, K["W"]], ks[:-1, K["S"]], ks[:-1, K["LShiftKey"]]
        steer = ks[:-1, K["A"]] | ks[:-1, K["D"]]
        slide = ks[:-1, K["LControlKey"]]
        dtank = np.diff(tank)
        v0 = sxy[:-1]
        fwd = vel[:-1, 0] * np.cos(yaw(c[:-1, 6:10])) + vel[:-1, 1] * np.sin(yaw(c[:-1, 6:10]))
        quiet = ~steer & ~slide
        sel = g & W & ~S & ~B & quiet & (dtank >= -1e-6)
        out["thr"].append(np.stack([v0[sel], acc[sel]], 1))
        sel = g & W & B & quiet & (dtank < -1e-6) & (v0 > 1500) & (v0 < 2100)
        out["boost"].append(acc[sel])
        sel = g & ~W & ~S & ~B & quiet & (v0 > 300) & (v0 < 1400)
        out["coast"].append(acc[sel])
        sel = g & S & ~W & ~B & quiet & (v0 > 300) & (fwd > 300)
        out["brake"].append(acc[sel])
        out["speed"].append(np.linalg.norm(vel[live], axis=1))
        ss = fl[:, F["is_supersonic"]]
        on = pair & ~ss[:-1] & ss[1:]
        out["ss_on"].append(np.linalg.norm(vel[1:][on], axis=1))
        sel = pair & B & (tank[:-1] > 0.05) & (tank[:-1] < 0.95) & (dtank < -1e-6)
        out["drain"].append(-dtank[sel] / DT)
        jumped = fl[:, F["has_jumped"]]
        onset = np.flatnonzero(pair & ground[:-1] & ~jumped[:-1] & jumped[1:]) + 1
        rows = [vel[t : t + JUMP_LAGS, 2] for t in onset if t + JUMP_LAGS <= len(vel)
                and live[t : t + JUMP_LAGS].all()]  # fmt: skip
        out["jump"].append(np.array(rows, np.float32).reshape(-1, JUMP_LAGS))
        dod = fl[:, F["is_dodging"]]
        onset = np.flatnonzero(pair & ~dod[:-1] & dod[1:])
        onset = onset[(onset + 2 < len(sxy)) & (sxy[onset] < 1200)]
        onset = onset[live[onset + 2]]
        out["dodge"].append(sxy[onset + 2] - sxy[onset])
        yr = np.degrees(np.angle(np.exp(1j * np.diff(yaw(c[:, 6:10]))))) / DT
        sel = g & steer & ~slide & (v0 > 50)
        out["turn"].append(np.stack([v0[sel], np.abs(yr[sel])], 1))
        side = (ks[:, K["D"]].astype(int) - ks[:, K["A"]].astype(int))[:-1]
        settled = np.zeros_like(sel)
        settled[3:] = (
            (side[3:] != 0)
            & (side[3:] == side[2:-1])
            & (side[2:-1] == side[1:-2])
            & (side[1:-2] == side[:-3])
        )
        sel = sel & settled
        out["held"].append(np.stack([v0[sel], np.abs(yr[sel])], 1))
        rows = []
        for t in np.flatnonzero((side[2:-6] != 0) & (side[1:-7] == 0) & (side[:-8] == 0)) + 2:
            if (side[t : t + 6] == side[t]).all() and g[t : t + 6].all() and 800 < v0[t] < 1600:
                rows.append(side[t] * yr[t : t + 6])
        out["onset"].append(np.array(rows, np.float32).reshape(-1, 6))
    return {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}


def estimate(s: dict[str, np.ndarray]) -> dict:
    """Pooled samples -> the constants (a flat dict of floats and per-bin lists)."""
    med = lambda x: float(np.median(x)) if len(x) else float("nan")
    r: dict = {}
    thr = s["thr"]
    curve = []
    for lo, hi in itertools.pairwise(SPEED_BINS):
        a = thr[(thr[:, 0] >= lo) & (thr[:, 0] < hi), 1]
        curve.append(med(a) if len(a) >= 50 else float("nan"))
    r["throttle_accel_uu_s2"] = curve
    mids = (SPEED_BINS[:-1] + SPEED_BINS[1:]) / 2
    fit = (mids > 100) & (mids < 1400) & np.isfinite(curve)
    slope, a0 = np.polyfit(mids[fit], np.asarray(curve)[fit], 1) if fit.sum() > 2 else (np.nan,) * 2
    r["throttle_accel0_uu_s2"] = float(a0)
    r["throttle_fade_uu_s"] = float(-a0 / slope)
    cruise = thr[(thr[:, 0] > 1300) & (thr[:, 0] < 1600) & (np.abs(thr[:, 1]) < 30), 0]
    r["throttle_top_speed_uu_s"] = med(cruise)
    r["boost_accel_uu_s2"] = med(s["boost"])
    r["coast_decel_uu_s2"] = -med(s["coast"])
    r["brake_decel_uu_s2"] = -med(s["brake"])
    r["max_speed_uu_s"] = float(np.percentile(s["speed"], 99.9)) if len(s["speed"]) else np.nan
    r["supersonic_on_uu_s"] = med(s["ss_on"])
    r["boost_drain_per_s"] = med(s["drain"])
    j = s["jump"].reshape(-1, JUMP_LAGS)
    r["jump_vz_uu_s"] = [med(j[:, k]) for k in range(JUMP_LAGS)] if len(j) else []
    r["dodge_dv_uu_s"] = med(s["dodge"])
    turn = []
    for lo, hi in itertools.pairwise(SPEED_BINS):
        a = s["turn"][(s["turn"][:, 0] >= lo) & (s["turn"][:, 0] < hi), 1]
        turn.append(float(np.percentile(a, 95)) if len(a) >= 50 else float("nan"))
    r["turn_rate_deg_s"] = turn
    held = []
    for lo, hi in itertools.pairwise(SPEED_BINS):
        a = s["held"][(s["held"][:, 0] >= lo) & (s["held"][:, 0] < hi), 1]
        held.append(med(a) if len(a) >= 50 else float("nan"))
    r["turn_held_deg_s"] = held
    on = s["onset"].reshape(-1, 6)
    r["yaw_response"] = float(np.median(on[:, 0]) / np.median(on[:, 3:6])) if len(on) else np.nan
    r["n"] = {k: len(v) for k, v in s.items()}
    return r


SCALARS = ("throttle_accel0_uu_s2", "throttle_fade_uu_s", "throttle_top_speed_uu_s", "boost_accel_uu_s2", "coast_decel_uu_s2",
           "brake_decel_uu_s2", "max_speed_uu_s", "supersonic_on_uu_s", "boost_drain_per_s",
           "dodge_dv_uu_s", "yaw_response")  # fmt: skip


def pool(per_match: list[dict], idx) -> dict[str, np.ndarray]:
    return {k: np.concatenate([per_match[i][k] for i in idx]) for k in per_match[0]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--index", required=True)
    ap.add_argument("--matches", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0, help="which matches (a hash of the match id)")
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    per_match = map_matches(a.index, a.matches, samples, seed=a.seed, workers=a.workers)
    n = len(per_match)
    fit = estimate(pool(per_match, range(n)))
    rng = np.random.default_rng(0)
    boots = [estimate(pool(per_match, rng.integers(0, n, n))) for _ in range(a.bootstrap)]
    fit["ci95"] = {
        k: [float(np.nanpercentile([b[k] for b in boots], q)) for q in (2.5, 97.5)] for k in SCALARS
    }
    for k in ("jump_vz_uu_s", "throttle_accel_uu_s2", "turn_rate_deg_s", "turn_held_deg_s"):
        arr = np.array([b[k] for b in boots], float)
        fit["ci95"][k] = np.nanpercentile(arr, [2.5, 97.5], axis=0).T.round(1).tolist()
    fit["source"] = {"index": a.index, "matches": n, "seed": a.seed, "bootstrap": a.bootstrap}
    fit["speed_bins_uu_s"] = SPEED_BINS.tolist()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(fit, indent=1) + "\n")
    for k in SCALARS:
        lo, hi = fit["ci95"][k]
        print(f"{k:28} {fit[k]:10.3f}  [{lo:.3f}, {hi:.3f}]")
    print("jump vz by frame:", np.round(fit["jump_vz_uu_s"], 0).tolist())
    print("throttle accel by 100 uu/s:", np.round(fit["throttle_accel_uu_s2"], 0).tolist())
    print("turn p95 deg/s by 100 uu/s:", np.round(fit["turn_rate_deg_s"], 0).tolist())
    print("turn held deg/s by 100 uu/s:", np.round(fit["turn_held_deg_s"], 0).tolist())
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
