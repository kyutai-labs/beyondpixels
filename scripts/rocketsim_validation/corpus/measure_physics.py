# ruff: noqa: C408, SIM102 - ported verbatim from the pre-release validation
"""Measure physical constants from a recorded Rocket-League-like game corpus.

Input: directories of `*.physics.jsonl` files (one per episode), 20 fps, or the corpus's
webdataset tars (`--tars`), whose `*.physics.jsonl` members are extracted first.
Output: a pickle of pooled per-episode samples, a printed report, and (`--json`) the summary
the Appendix G.2 table reads.

Usage:
    python measure_physics.py --tars <shard>.tar ... --stage <dir> --out <dir>/agg.pkl --json <dir>/out_corpus_physics.json
    python measure_physics.py /tmp/rlphys/s00 /tmp/rlphys/s01 --out /tmp/rlphys/agg.pkl
    python measure_physics.py --report /tmp/rlphys/agg.pkl

Ported from the original validation code. (scripts/rocketsim_validation/corpus/); the
measurements are unchanged. The validation ran on `role_multi_260605_576p_20fps_physics_train`
shards 00-01 (372 episodes, 3.35 M frames), a directory that no longer exists;
`..._physics_train_label_v4` carries the same episodes' `.physics.jsonl` members.
"""

import argparse
import glob
import json
import math
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

DT = 0.05
FPS = 20.0
BALL_R = 92.75  # measured (item 11), not the nominal 92
FIELD_X = 4096.0
FIELD_Y = 5120.0
FIELD_Z = 2044.0

# assumed only for the jump back-propagation and the bounce sub-frame correction;
# the gravity measurement itself is independent of this.
G_ASSUMED = 649.0  # measured (item 1)
DRAG_K = -0.0305  # measured (item 2), v(t) = v0 * exp(DRAG_K * t)


# ---------------------------------------------------------------- parsing
def read_frames(path):
    """The frames of one `*.physics.jsonl` (or rlsynth `game_*.jsonl`: its meta line is skipped;
    `.gz` is read as gzip)."""
    import gzip

    with gzip.open(path, "rt") if str(path).endswith(".gz") else open(path) as f:
        return [d for d in map(json.loads, filter(str.strip, f)) if "cars" in d]


def load_episode(path):
    """Return dict of numpy arrays for one episode."""
    return episode_arrays(read_frames(path))


def episode_arrays(frames):
    """Return dict of numpy arrays for one episode given as a list of frame dicts."""
    bl, bv, bw = [], [], []
    score = []
    pids = []
    car_rows = []  # list per frame: dict pid -> tuple
    for d in frames:
        b = d["ball"]
        bl.append((b["location"]["x"], b["location"]["y"], b["location"]["z"]))
        bv.append((b["velocity"]["x"], b["velocity"]["y"], b["velocity"]["z"]))
        aw = b.get("angular_velocity") or {"x": 0, "y": 0, "z": 0}
        bw.append((aw["x"], aw["y"], aw["z"]))
        g = d["game"]
        score.append((g.get("score_blue", 0), g.get("score_orange", 0)))
        row = {}
        for c in d["cars"]:
            pid = c["player_id"]
            r = c["rotation"]
            row[pid] = (
                c["location"]["x"],
                c["location"]["y"],
                c["location"]["z"],
                c["velocity"]["x"],
                c["velocity"]["y"],
                c["velocity"]["z"],
                r["x"],
                r["y"],
                r["z"],
                r["w"],
                float(c.get("boost_amount", 0.0)),
                float(bool(c.get("is_on_ground"))),
                float(bool(c.get("is_supersonic"))),
                float(bool(c.get("is_demolished"))),
                float(bool(c.get("has_jumped"))),
                float(bool(c.get("is_dodging"))),
                float(bool(c.get("is_on_wall"))),
            )
        car_rows.append(row)
        pids.append(set(row))

    n = len(bl)
    allpids = sorted(set().union(*pids)) if n else []
    NC = 17
    cars = np.full((len(allpids), n, NC), np.nan, dtype=np.float64)
    present = np.zeros((len(allpids), n), dtype=bool)
    for ci, pid in enumerate(allpids):
        for t in range(n):
            v = car_rows[t].get(pid)
            if v is not None:
                cars[ci, t] = v
                present[ci, t] = True
    return dict(
        n=n,
        bl=np.array(bl),
        bv=np.array(bv),
        bw=np.array(bw),
        score=np.array(score),
        cars=cars,
        present=present,
        pids=allpids,
    )


# ---------------------------------------------------------------- helpers
def valid_transition(pos, vel, score):
    """Boolean mask over transitions i->i+1: no teleport, no score change."""
    dp = np.linalg.norm(pos[1:] - pos[:-1], axis=1)
    vmax = np.maximum(np.linalg.norm(vel[:-1], axis=1), np.linalg.norm(vel[1:], axis=1))
    ok = dp <= 2.0 * vmax * DT + 5.0
    ok &= np.all(score[1:] == score[:-1], axis=1)
    return ok


def runs_from_mask(mask, minlen):
    """Yield (start, stop) index ranges where mask is True, length >= minlen."""
    idx = np.flatnonzero(np.diff(np.concatenate(([0], mask.view(np.int8), [0]))))
    for s, e in zip(idx[0::2], idx[1::2]):
        if e - s >= minlen:
            yield s, e


def yaw_from_quat(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


# ---------------------------------------------------------------- per-episode
def process(path):
    try:
        return process_frames(read_frames(path))
    except Exception as e:  # noqa: BLE001
        return {"err": f"{path}: {e}"}


def process_frames(frames, wall_reach_check=True):
    """Every per-episode sample, from a list of frame dicts.

    `wall_reach_check=False` drops the one engine-specific test (that the ball centre reaches
    `FIELD_X - BALL_R` between the two samples of a wall bounce), which rejects every bounce of an
    engine whose ball centre stops at the wall plane itself (rlsynth: |x| <= 4096); the bounce is
    then any sign flip of the normal velocity in the 250 uu band, with the same other filters.
    """
    ep = episode_arrays(frames)
    n = ep["n"]
    out = {
        k: []
        for k in (
            "grav_v",
            "grav_vbar",
            "grav_p",
            "drag_k",
            "dragz_k",
            "ff_pairs",  # (vx,vy,vz,ax,ay,az) pooled for global drag regression
            "floor_naive",
            "floor_corr",
            "floor_vzb",
            "floor_tang",
            "wallx_naive",
            "wallx_corr",
            "wally_naive",
            "wally_corr",
            "ball_speed",
            "ball_omega",
            "car_speed",
            "ss_true_min",
            "ss_false_max",
            "ss_true_speeds",
            "ss_false_speeds",
            "boost_drain",
            "accel",
            "yaw",
            "jump_vz",
            "rest_z",
            "ss_on",
            "ss_off",
            "touch",
        )
    }
    out["nframes"] = n
    out["err"] = None
    if n < 10:
        return out

    bl, bv, bw = ep["bl"], ep["bv"], ep["bw"]
    cars, present, score = ep["cars"], ep["present"], ep["score"]
    bspd = np.linalg.norm(bv, axis=1)
    out["ball_speed"] = bspd.astype(np.float32)
    out["ball_omega"] = np.linalg.norm(bw, axis=1).astype(np.float32)

    # ---- ball resting z
    m = (bspd < 10.0) & (bl[:, 2] < 120.0)
    out["rest_z"] = bl[m, 2].astype(np.float32)

    ok_b = valid_transition(bl, bv, score)

    # ---- distance of nearest live car to ball, per frame
    if cars.shape[0]:
        cpos = cars[:, :, 0:3]
        demo = cars[:, :, 13] > 0.5
        live = present & ~demo
        d = np.linalg.norm(cpos - bl[None, :, :], axis=2)
        d = np.where(live, d, np.inf)
        near = np.nanmin(d, axis=0)
    else:
        near = np.full(n, np.inf)
    near = np.nan_to_num(near, nan=np.inf)

    # =============== 1/2 free flight
    clear = (
        (bl[:, 2] > 250.0)
        & (near > 250.0)
        & (np.abs(bl[:, 0]) < FIELD_X - BALL_R - 30.0)
        & (np.abs(bl[:, 1]) < FIELD_Y - BALL_R - 30.0)
        & (bl[:, 2] < FIELD_Z - BALL_R - 30.0)
    )
    frame_ok = clear.copy()
    # a frame only usable inside a window if its outgoing transition is valid
    seg = clear[:-1] & clear[1:] & ok_b
    segmask = np.zeros(n, dtype=bool)
    segmask[:-1] |= seg
    segmask[1:] |= seg
    segmask &= frame_ok

    ffv, ffa = [], []
    for s, e in runs_from_mask(segmask, 4):
        # re-check every internal transition is valid
        if not np.all(ok_b[s : e - 1]):
            continue
        t = np.arange(e - s) * DT
        vz = bv[s:e, 2]
        z = bl[s:e, 2]
        # a_z from velocity (linear fit)
        A = np.stack([t, np.ones_like(t)], 1)
        out["grav_v"].append(np.linalg.lstsq(A, vz, rcond=None)[0][0])
        out["grav_vbar"].append(vz.mean())  # drag adds -k*vz to that slope
        # a_z from position (quadratic fit)
        A2 = np.stack([t * t, t, np.ones_like(t)], 1)
        out["grav_p"].append(2.0 * np.linalg.lstsq(A2, z, rcond=None)[0][0])
        # horizontal drag: fractional decay of |v_xy|
        vxy = np.linalg.norm(bv[s:e, 0:2], axis=1)
        if vxy.min() > 300.0:
            # no wall bounce inside window (sign flips)
            if not (
                np.any(np.diff(np.sign(bv[s:e, 0])) != 0)
                or np.any(np.diff(np.sign(bv[s:e, 1])) != 0)
            ):
                out["drag_k"].append(np.linalg.lstsq(A, np.log(vxy), rcond=None)[0][0])
        ffv.append(bv[s : e - 1])
        ffa.append((bv[s + 1 : e] - bv[s : e - 1]) / DT)
    if ffv:
        out["ff_pairs"] = np.concatenate(
            [np.concatenate(ffv, 0), np.concatenate(ffa, 0)], axis=1
        ).astype(np.float32)

    # =============== 3 floor bounce
    fb_n, fb_c, fb_v, fb_t = [], [], [], []
    cand = np.flatnonzero(
        (bv[:-1, 2] < -300.0)
        & (bv[1:, 2] > 0.0)
        & ((bl[:-1, 2] < 130.0) | (bl[1:, 2] < 130.0))
        & ok_b
        & (near[:-1] > 300.0)
        & (near[1:] > 300.0)
    )
    for i in cand:
        vzb, vza = bv[i, 2], bv[i + 1, 2]
        z0, z1 = bl[i, 2], bl[i + 1, 2]
        fb_n.append(-vza / vzb)
        fb_v.append(vzb)
        # tangential retention across the bounce (horizontal speed after / before), |v_xy| > 300
        vxy0, vxy1 = math.hypot(*bv[i, :2]), math.hypot(*bv[i + 1, :2])
        if vxy0 > 300.0:
            fb_t.append(vxy1 / vxy0)
        # sub-frame contact time from each side's parabola, z(t) = R
        #   incoming (t=0 at frame i):   z0 + vzb*t - g/2 t^2 = R
        #   outgoing (t=0 at frame i+1): z1 - vza*s - g/2 s^2 = R, contact at -s
        g = G_ASSUMED
        u1 = u2 = None
        disc = vzb * vzb + 2.0 * g * (z0 - BALL_R)
        if disc >= 0:
            cu = (vzb + math.sqrt(disc)) / g
            if 0.0 <= cu <= DT:
                u1 = cu
        disc2 = vza * vza + 2.0 * g * (z1 - BALL_R)
        if disc2 >= 0:
            cs = (-vza + math.sqrt(disc2)) / g
            if 0.0 <= cs <= DT:
                u2 = DT - cs
        if u1 is None or u2 is None or abs(u1 - u2) > 0.015:
            continue
        vzb_c = vzb - g * u1  # propagate down to contact
        vza_c = vza + g * (DT - u2)  # propagate back to contact
        if vzb_c < -50.0 and vza_c > 0.0:
            # undo aerodynamic drag: both samples sit DT apart around contact
            fb_c.append((-vza_c / vzb_c) * math.exp(-DRAG_K * DT))
    out["floor_naive"] = np.array(fb_n, dtype=np.float32)
    out["floor_corr"] = np.array(fb_c, dtype=np.float32)
    out["floor_vzb"] = np.array(fb_v, dtype=np.float32)
    out["floor_tang"] = np.array(fb_t, dtype=np.float32)

    # =============== 4 wall bounces
    airborne = bl[:, 2] > 200.0

    def wall_bounce(ax, limit, extra):
        naive, corr = [], []
        v = bv[:, ax]
        p = bl[:, ax]
        c = np.flatnonzero(
            (np.abs(v[:-1]) > 300.0)
            & (np.sign(v[:-1]) != np.sign(v[1:]))
            & (np.abs(p[:-1]) > limit - BALL_R - 250.0)
            & ok_b
            & (near[:-1] > 300.0)
            & (near[1:] > 300.0)
            & airborne[:-1]
            & airborne[1:]
            & extra[:-1]
            & extra[1:]
        )
        for i in c:
            vb, va = v[i], v[i + 1]
            s = math.copysign(1.0, vb)
            wall = s * (limit - BALL_R)
            if wall_reach_check:
                # must actually reach the wall between the samples
                if abs(p[i]) > abs(wall) + 40.0 or abs(p[i + 1]) > abs(wall) + 40.0:
                    continue
                u = (wall - p[i]) / vb
                if not (0.0 <= u <= DT):
                    continue
            naive.append(-va / vb)
            # no normal-direction acceleration; the only sub-frame bias is drag
            corr.append((-va / vb) * math.exp(-DRAG_K * DT))
        return np.array(naive, np.float32), np.array(corr, np.float32)

    # side walls (x): stay away from the curved corners in y
    exx = np.abs(bl[:, 1]) < 3500.0
    out["wallx_naive"], out["wallx_corr"] = wall_bounce(0, FIELD_X, exx)
    # back walls (y): avoid goal mouth (|x|<893, z<642) and the corners
    exy = (np.abs(bl[:, 0]) < 3000.0) & ((np.abs(bl[:, 0]) > 1100.0) | (bl[:, 2] > 750.0))
    out["wally_naive"], out["wally_corr"] = wall_bounce(1, FIELD_Y, exy)

    # =============== car-ball touches: |dv| > 500 uu/s with a live car within 250 uu, no score
    # change or teleport, and not a pure floor bounce (vz flips near the floor, v_xy kept).
    dvb = bv[1:] - bv[:-1]
    floor_flip = (bv[:-1, 2] < 0) & (bv[1:, 2] > 0) & (bl[1:, 2] < 130.0)
    floor_flip &= np.linalg.norm(dvb[:, :2], axis=1) < 200.0
    ti = np.flatnonzero(
        (np.linalg.norm(dvb, axis=1) > 500.0)
        & ok_b
        & (np.minimum(near[:-1], near[1:]) < 250.0)
        & ~floor_flip
    )
    # one event per contact: drop a detection that directly follows another
    ti = ti[np.concatenate(([True], np.diff(ti) > 1))] if len(ti) else ti
    va = bv[ti + 1]
    out["touch"] = (
        np.stack(
            [
                bl[ti, 2],  # ball height at the touch
                np.degrees(
                    np.arctan2(va[:, 2], np.linalg.norm(va[:, :2], axis=1))
                ),  # elevation after
                np.linalg.norm(va, axis=1),  # ball speed after
                np.linalg.norm(dvb[ti], axis=1),  # |dv|
            ],
            1,
        ).astype(np.float32)
        if len(ti)
        else np.zeros((0, 4), np.float32)
    )

    # =============== car-level quantities
    csp_all, drain_all = [], []
    acc_all, yaw_all, jump_all = [], [], []
    sst, ssf = [], []
    for ci in range(cars.shape[0]):
        pres = present[ci]
        c = cars[ci]
        demo = c[:, 13] > 0.5
        live = pres & ~demo
        pos, vel = c[:, 0:3], c[:, 3:6]
        spd = np.linalg.norm(vel, axis=1)
        vxy = np.linalg.norm(vel[:, 0:2], axis=1)
        csp_all.append(spd[live].astype(np.float32))
        ss = c[:, 12] > 0.5
        if n > 1:
            okss = (
                valid_transition(np.nan_to_num(pos, nan=0.0), np.nan_to_num(vel, nan=0.0), score)
                & live[:-1]
                & live[1:]
            )
            on = okss & ~ss[:-1] & ss[1:]
            off = okss & ss[:-1] & ~ss[1:]
            out["ss_on"].append(np.stack([spd[:-1][on], spd[1:][on]], 1).astype(np.float32))
            out["ss_off"].append(np.stack([spd[:-1][off], spd[1:][off]], 1).astype(np.float32))
        sst.append(spd[live & ss].astype(np.float32))
        ssf.append(spd[live & ~ss].astype(np.float32))

        okc = np.zeros(max(n - 1, 0), dtype=bool)
        if n > 1:
            safe = np.nan_to_num(pos, nan=0.0)
            okc = valid_transition(safe, np.nan_to_num(vel, nan=0.0), score)
            okc &= live[:-1] & live[1:]

        boost = c[:, 10]
        ground = c[:, 11] > 0.5
        dodging = c[:, 15] > 0.5
        onwall = c[:, 16] > 0.5
        hasj = c[:, 14] > 0.5

        # ---- 7 boost drain
        db = boost[1:] - boost[:-1]
        inc = db > 1e-9
        prev_inc = np.concatenate(([False], inc[:-1]))
        dm = okc & (db < -1e-9) & ~inc & ~prev_inc
        drain_all.append((-db[dm] / DT).astype(np.float32))

        # ---- 8 ground accel  (bucket by vxy[i]); flag boost-not-decreasing
        gm = (
            okc
            & ground[:-1]
            & ground[1:]
            & ~dodging[:-1]
            & ~dodging[1:]
            & ~onwall[:-1]
            & ~onwall[1:]
            & (pos[:-1, 2] < 50.0)
            & (pos[1:, 2] < 50.0)
        )
        if gm.any():
            a = (vxy[1:] - vxy[:-1])[gm] / DT
            v0 = vxy[:-1][gm]
            nb = db[gm] >= -1e-9  # boost NOT decreasing
            # boost untouched over frames i-2..i+2: no boosting, no pad pickup, no logging lag
            moved = np.concatenate(([1.0, 1.0], (np.abs(db) > 1e-9).astype(float), [1.0, 1.0]))
            still = np.convolve(moved, np.ones(4), "valid")[:-1] == 0
            acc_all.append(
                np.stack([v0, a, nb.astype(np.float64), still[gm].astype(np.float64)], 1).astype(
                    np.float32
                )
            )

            # ---- 9 yaw rate, same mask
            yq = yaw_from_quat(c[:, 6:10])
            dy = wrap(yq[1:] - yq[:-1])[gm] / DT
            yaw_all.append(np.stack([v0, np.degrees(np.abs(dy))], 1).astype(np.float32))

        # ---- 10 jump impulse
        jm = okc & ground[:-1] & ~ground[1:] & ~hasj[:-1] & hasj[1:] & ~dodging[1:]
        jump_all.append(vel[1:, 2][jm].astype(np.float32))

    def cat(xs):
        xs = [x for x in xs if len(x)]
        return np.concatenate(xs) if xs else np.zeros(0, np.float32)

    out["car_speed"] = cat(csp_all)
    out["ss_true_speeds"] = cat(sst)
    for k in ("ss_on", "ss_off"):
        v = [x for x in out[k] if len(x)]
        out[k] = np.concatenate(v) if v else np.zeros((0, 2), np.float32)
    out["ss_false_speeds"] = cat(ssf)
    out["boost_drain"] = cat(drain_all)
    out["jump_vz"] = cat(jump_all)
    out["accel"] = np.concatenate(acc_all) if acc_all else np.zeros((0, 4), np.float32)
    out["yaw"] = np.concatenate(yaw_all) if yaw_all else np.zeros((0, 2), np.float32)
    for k in ("grav_v", "grav_vbar", "grav_p", "drag_k"):
        out[k] = np.array(out[k], dtype=np.float64)
    out.pop("dragz_k")
    out.pop("ss_true_min", None)
    out.pop("ss_false_max", None)
    return out


# ---------------------------------------------------------------- reduce
ARRKEYS = [
    "grav_v",
    "grav_vbar",
    "grav_p",
    "drag_k",
    "ff_pairs",
    "floor_naive",
    "floor_corr",
    "floor_vzb",
    "floor_tang",
    "wallx_naive",
    "wallx_corr",
    "wally_naive",
    "wally_corr",
    "ball_speed",
    "ball_omega",
    "car_speed",
    "ss_true_speeds",
    "ss_false_speeds",
    "boost_drain",
    "accel",
    "yaw",
    "jump_vz",
    "rest_z",
    "ss_on",
    "ss_off",
    "touch",
]


def extract_physics(tars, stage):
    """Extract every `*.physics.jsonl` member of each tar into `stage/<tar stem>/`.

    Returns the per-tar directories. A tar already extracted (a `.done` marker) is skipped, so a
    rerun costs nothing. Members are streamed: the mp4s next to them are seeked over, not read.
    """
    import tarfile

    dirs = []
    for t in tars:
        d = os.path.join(stage, os.path.basename(t).removesuffix(".tar"))
        dirs.append(d)
        if os.path.exists(os.path.join(d, ".done")):
            continue
        os.makedirs(d, exist_ok=True)
        with tarfile.open(t, "r:") as tf:
            for m in tf:
                if m.isfile() and m.name.endswith(".physics.jsonl"):
                    src = tf.extractfile(m)
                    with open(os.path.join(d, os.path.basename(m.name)), "wb") as f:
                        f.write(src.read())
        open(os.path.join(d, ".done"), "w").close()
        print(f"extracted {t} -> {d}", file=sys.stderr)
    return dirs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--tars", nargs="*", default=[], help="webdataset tars to extract first")
    ap.add_argument("--stage", default="/tmp/rlphys", help="where --tars are extracted")
    ap.add_argument("--out", default="/tmp/rlphys/agg.pkl")
    ap.add_argument("--json", default=None, help="also write the summary as json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--report", default=None)
    a = ap.parse_args(argv)

    if a.report:
        with open(a.report, "rb") as f:
            agg = pickle.load(f)
        report(agg)
        if a.json:
            with open(a.json, "w") as f:
                json.dump(summarize(agg), f, indent=1)
        return

    files = []
    for d in list(a.dirs) + extract_physics(a.tars, a.stage):
        files += sorted(glob.glob(os.path.join(d, "*.physics.jsonl")))
    if a.limit:
        files = files[: a.limit]
    print(f"{len(files)} episodes", file=sys.stderr)

    acc = {k: [] for k in ARRKEYS}
    nep = 0
    nfr = 0
    with Pool(a.procs) as p:
        for i, r in enumerate(p.imap_unordered(process, files, chunksize=1)):
            if r.get("err"):
                print("ERR", r["err"], file=sys.stderr)
                continue
            nep += 1
            nfr += r["nframes"]
            for k in ARRKEYS:
                v = r.get(k)
                if v is not None and len(v):
                    acc[k].append(np.asarray(v))
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(files)}", file=sys.stderr)
    agg = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in acc.items()}
    agg["n_episodes"] = nep
    agg["n_frames"] = nfr
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump(agg, f)
    report(agg)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(summarize(agg), f, indent=1)
    return agg


def q(x, p):
    return float(np.percentile(x, p)) if len(x) else float("nan")


def report(g):
    P = print
    P(
        f"\n=== corpus: {g['n_episodes']} episodes, {g['n_frames']} frames "
        f"({g['n_frames'] * DT / 3600:.2f} h) ==="
    )

    gv, gp = g["grav_v"], g["grav_p"]
    P(f"\n[1] GRAVITY  (free-flight windows, N={len(gv)})")
    P(
        f"  from velocity fit: mean {gv.mean():.3f}  std {gv.std():.3f}  "
        f"median {np.median(gv):.3f}  sem {gv.std() / math.sqrt(len(gv)):.3f}"
    )
    P(
        f"  from position fit: mean {gp.mean():.3f}  std {gp.std():.3f}  "
        f"median {np.median(gp):.3f}  sem {gp.std() / math.sqrt(len(gp)):.3f}"
    )
    for nm, arr in (("velocity", gv), ("position", gp)):
        lo, hi = np.percentile(arr, [5, 95])
        t = arr[(arr >= lo) & (arr <= hi)]
        P(
            f"  {nm} 5-95% trimmed: mean {t.mean():.3f}  std {t.std():.3f}  N={len(t)}"
            f"  IQR [{q(arr, 25):.3f},{q(arr, 75):.3f}]"
        )

    dk = g["drag_k"]
    P(f"\n[2] BALL DRAG  per-window log|v_xy| slope, N={len(dk)}")
    P(
        f"  k = {dk.mean():.5f} /s  std {dk.std():.5f}  median {np.median(dk):.5f}  "
        f"sem {dk.std() / math.sqrt(max(len(dk), 1)):.5f}"
    )
    ff = g["ff_pairs"]
    if len(ff):
        P(f"  pooled robust per-axis estimates (N={len(ff)} free-flight frame pairs)")
        # gravity, drag-free: median a_z where |v_z| is small
        mz = np.abs(ff[:, 2]) < 60.0
        gz = np.median(ff[mz, 5].astype(np.float64))
        P(f"    pooled g (median a_z for |v_z|<60): {gz:.3f}  N={int(mz.sum())}")
        for ax, nm in enumerate("xyz"):
            v = ff[:, ax].astype(np.float64)
            aa = ff[:, 3 + ax].astype(np.float64)
            if nm == "z":
                aa = aa - gz
            m = np.abs(v) > 500.0
            if m.sum() < 20:
                continue
            ratio = aa[m] / v[m]
            P(
                f"    {nm}: median a/v = {np.median(ratio):.5f} /s   "
                f"IQR [{q(ratio, 25):.5f},{q(ratio, 75):.5f}]  N={int(m.sum())}"
            )

    for nm, key in (
        ("[3] FLOOR RESTITUTION", "floor"),
        ("[4a] SIDE-WALL (x) RESTITUTION", "wallx"),
        ("[4b] BACK-WALL (y) RESTITUTION", "wally"),
    ):
        na, co = g[key + "_naive"], g[key + "_corr"]
        P(f"\n{nm}")
        for lbl, arr in (("naive", na), ("corrected", co)):
            if len(arr) == 0:
                P(f"  {lbl}: N=0")
                continue
            P(
                f"  {lbl}: median {np.median(arr):.4f}  IQR [{q(arr, 25):.4f},{q(arr, 75):.4f}]"
                f"  mean {arr.mean():.4f}  N={len(arr)}"
            )

    bs, bo = g["ball_speed"], g["ball_omega"]
    P(f"\n[5] BALL CAPS  (N={len(bs)} frames)")
    P(f"  |v| max {bs.max():.2f}  p99.9 {q(bs, 99.9):.2f}  p99.99 {q(bs, 99.99):.2f}")
    P(f"  |w| max {bo.max():.4f} rad/s  p99.9 {q(bo, 99.9):.4f}  p99.99 {q(bo, 99.99):.4f}")

    cs = g["car_speed"]
    st, sf = g["ss_true_speeds"], g["ss_false_speeds"]
    P(f"\n[6] CAR CAPS / SUPERSONIC  (N={len(cs)} car-frames)")
    P(f"  |v| max {cs.max():.2f}  p99.9 {q(cs, 99.9):.2f}  p99.99 {q(cs, 99.99):.2f}")
    P(
        f"  supersonic=True : N={len(st)}  min |v| {st.min():.2f}  p0.1 {q(st, 0.1):.2f}  p1 {q(st, 1):.2f}"
    )
    P(
        f"  supersonic=False: N={len(sf)}  max |v| {sf.max():.2f}  p99.9 {q(sf, 99.9):.2f}  p99 {q(sf, 99):.2f}"
    )
    P("  P(supersonic | speed) scan (25 uu/s bins):")
    for lo in range(1900, 2301, 25):
        a = int(((st >= lo) & (st < lo + 25)).sum())
        b = int(((sf >= lo) & (sf < lo + 25)).sum())
        if a + b == 0:
            continue
        P(f"    {lo:4d}-{lo + 25:<5d} N={a + b:8d}  P={a / (a + b):.4f}")

    for k, lbl in (("ss_on", "False->True (onset)"), ("ss_off", "True->False (release)")):
        a = g.get(k)
        if a is not None and len(a):
            a = np.asarray(a)
            P(
                f"  supersonic {lbl}: N={len(a)}  speed before: median {np.median(a[:, 0]):.2f} "
                f"IQR [{q(a[:, 0], 25):.2f},{q(a[:, 0], 75):.2f}] min {a[:, 0].min():.2f} max {a[:, 0].max():.2f}"
            )
            P(
                f"      speed after : median {np.median(a[:, 1]):.2f} "
                f"IQR [{q(a[:, 1], 25):.2f},{q(a[:, 1], 75):.2f}] min {a[:, 1].min():.2f} max {a[:, 1].max():.2f}"
            )

    bd = g["boost_drain"]
    P(f"\n[7] BOOST DRAIN  N={len(bd)}")
    if len(bd):
        h, e = np.histogram(bd, bins=400, range=(0, 2.0))
        mi = h.argmax()
        P(f"  median {np.median(bd):.5f} /s  IQR [{q(bd, 25):.5f},{q(bd, 75):.5f}]")
        P(f"  mode bin [{e[mi]:.4f},{e[mi + 1]:.4f}] with {h[mi]} ({100 * h[mi] / len(bd):.1f}%)")
        core = bd[(bd > e[mi] - 0.02) & (bd < e[mi + 1] + 0.02)]
        P(f"  mean within +-0.02 of mode: {core.mean():.5f}  std {core.std():.5f}  N={len(core)}")

    ac = g["accel"]
    P(f"\n[8] CAR GROUND ACCEL vs SPEED  (N={len(ac)} frame pairs)")
    P(f"  {'bin (uu/s)':>14} {'N':>9} {'p95 a':>9} | {'N noboost':>10} {'p95 a':>9}")
    for lo in range(0, 2300, 100):
        m = (ac[:, 0] >= lo) & (ac[:, 0] < lo + 100)
        s = ac[m]
        if len(s) == 0:
            continue
        nb = s[s[:, 2] > 0.5]
        P(
            f"  {lo:5d}-{lo + 100:<8d} {len(s):9d} {q(s[:, 1], 95):9.1f} | "
            f"{len(nb):10d} {q(nb[:, 1], 95) if len(nb) else float('nan'):9.1f}"
        )

    yw = g["yaw"]
    P(f"\n[9] CAR YAW RATE vs SPEED  (N={len(yw)})")
    P(f"  {'bin (uu/s)':>14} {'N':>9} {'p95 deg/s':>10} {'p99 deg/s':>10} {'R@p95 (uu)':>11}")
    for lo in range(0, 2300, 100):
        m = (yw[:, 0] >= lo) & (yw[:, 0] < lo + 100)
        s = yw[m]
        if len(s) == 0:
            continue
        p95 = q(s[:, 1], 95)
        vmid = float(s[:, 0].mean())
        r = vmid / math.radians(p95) if p95 > 1e-6 else float("nan")
        P(f"  {lo:5d}-{lo + 100:<8d} {len(s):9d} {p95:10.1f} {q(s[:, 1], 99):10.1f} {r:11.1f}")

    jv = g["jump_vz"]
    P(f"\n[10] JUMP IMPULSE  N={len(jv)}")
    if len(jv):
        P(
            f"  vz on first airborne frame: median {np.median(jv):.2f}  "
            f"IQR [{q(jv, 25):.2f},{q(jv, 75):.2f}]  mean {jv.mean():.2f}  std {jv.std():.2f}"
        )
        P(
            f"  back-propagated (+{G_ASSUMED * 0.025:.1f} for mean sub-frame delay 25 ms): "
            f"median {np.median(jv) + G_ASSUMED * 0.025:.2f}"
        )
        P(
            f"  bounds: +0 (delay 0) -> {np.median(jv):.2f} ; "
            f"+{G_ASSUMED * 0.05:.1f} (delay 50 ms) -> {np.median(jv) + G_ASSUMED * 0.05:.2f}"
        )

    rz = g["rest_z"]
    P(f"\n[11] BALL RESTING z  N={len(rz)}")
    if len(rz):
        P(
            f"  median {np.median(rz):.4f}  IQR [{q(rz, 25):.4f},{q(rz, 75):.4f}]  "
            f"mean {rz.mean():.4f}  std {rz.std():.4f}"
        )


def summarize(g):
    """The corpus column of the Appendix G.2 table, as numbers (the report prints more)."""

    def med(x):
        return float(np.median(x)) if len(x) else None

    def trimmed_mean(x):
        lo, hi = np.percentile(x, [5, 95])
        return float(x[(x >= lo) & (x <= hi)].mean())

    ff = g["ff_pairs"]
    ratios = []
    for ax in (0, 1):  # horizontal axes: gravity does not touch them
        v, a = ff[:, ax].astype(np.float64), ff[:, 3 + ax].astype(np.float64)
        m = np.abs(v) > 500.0
        ratios.append(a[m] / v[m])
    ratios = np.concatenate(ratios) if len(ff) else np.zeros(0)
    out = {
        "n_episodes": int(g["n_episodes"]),
        "n_frames": int(g["n_frames"]),
        "hours": g["n_frames"] * DT / 3600,
        "n_car_frames": len(g["car_speed"]),
        "gravity_velocity_fit": {
            "median": med(g["grav_v"]),
            "mean": float(g["grav_v"].mean()),
            "trimmed_5_95_mean": trimmed_mean(g["grav_v"]),
            "n": len(g["grav_v"]),
        },
        "gravity_position_fit": {"median": med(g["grav_p"]), "n": len(g["grav_p"])},
        "ball_drag_per_s": {
            "median": med(g["drag_k"]),
            "mean": float(g["drag_k"].mean()),
            "n": len(g["drag_k"]),
            "pooled_xy_median": med(ratios),
            "n_pooled_xy": len(ratios),
        },
    }
    wall_corr = np.concatenate([g["wallx_corr"], g["wally_corr"]])
    out["wall_restitution_xy"] = {"corrected_median": med(wall_corr), "n": len(wall_corr)}
    for key in ("floor", "wallx", "wally"):
        out[f"{key}_restitution"] = {
            "naive_median": med(g[key + "_naive"]),
            "corrected_median": med(g[key + "_corr"]),
            "n_corrected": len(g[key + "_corr"]),
        }
    out["ball_rest_z"] = {"median": med(g["rest_z"]), "n": len(g["rest_z"])}
    out["ball_speed_max"] = float(g["ball_speed"].max())
    for k in ("ss_on", "ss_off"):
        a = np.asarray(g.get(k, np.zeros((0, 2))))
        out[f"supersonic_{k}"] = {
            "n": len(a),
            "speed_before_median": float(np.median(a[:, 0])) if len(a) else None,
            "speed_after_median": float(np.median(a[:, 1])) if len(a) else None,
        }
    bd = g["boost_drain"]
    if len(bd):
        h, e = np.histogram(bd, bins=400, range=(0, 2.0))
        mi = h.argmax()
        core = bd[(bd > e[mi] - 0.02) & (bd < e[mi + 1] + 0.02)]
        out["boost_drain_per_s"] = {
            "median": med(bd),
            "mode_core_mean": float(core.mean()),
            "mode_core_std": float(core.std()),
            "n": len(core),
        }
    ac = g["accel"]
    curve = {}
    for lo in range(0, 2300, 100):
        m = (ac[:, 0] >= lo) & (ac[:, 0] < lo + 100)
        s = ac[m]
        if len(s) == 0:
            continue
        nb = s[s[:, 2] > 0.5]
        curve[str(lo)] = {
            "n": len(s),
            "p95": q(s[:, 1], 95),
            "n_noboost": len(nb),
            "p95_noboost": q(nb[:, 1], 95) if len(nb) else None,
        }
    out["ground_accel_by_speed"] = curve
    yw = g["yaw"]
    turn = {}
    for lo in range(0, 2300, 100):
        m = (yw[:, 0] >= lo) & (yw[:, 0] < lo + 100)
        s = yw[m]
        if len(s) == 0:
            continue
        p95 = q(s[:, 1], 95)
        vmid = float(s[:, 0].mean())
        turn[str(lo)] = {
            "n": len(s),
            "p95_deg_s": p95,
            "p99_deg_s": q(s[:, 1], 99),
            "radius_at_p95_uu": vmid / math.radians(p95) if p95 > 1e-6 else None,
        }
    out["yaw_rate_by_speed"] = turn
    jv = g["jump_vz"]
    if len(jv):
        out["jump_vz_first_airborne"] = {
            "median": med(jv),
            "iqr": [q(jv, 25), q(jv, 75)],
            "n": len(jv),
        }
    return out


if __name__ == "__main__":
    main()
