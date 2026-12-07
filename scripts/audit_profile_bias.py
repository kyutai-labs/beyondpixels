"""Behaviour statistics of a data source: Table 17, Figure 5 left and middle-top, and the per-trait
calibration of RoLeSynth's SynthRoSc profile.

  collect   one source -> one bank (.npz) of per-MATCH summaries: counts, histograms, per-car
            values and every kickoff. Any webdataset index with physics members -- the recorded
            corpus, a generated run, a training mix -- is read the same way
            (`scripts/rolesynth_matches.py`): whole matches, chosen by a seeded hash of the match id.
  report    banks -> every metric, with a 95% percentile bootstrap over MATCHES (frames inside a
            match are autocorrelated, and its kickoffs and touches belong to it); with --reference,
            each source's gap to that source and a within / outside / undetermined 5% verdict;
            the data-volume flatness of the first source (Figure 5 left); figures.

    python scripts/audit_profile_bias.py collect --index <physics_train index.json> --matches 1000 \\
        --out /tmp/rosc_train.npz
    python scripts/audit_profile_bias.py collect --index <synth_rosc/test.json> \\
        --matches 1000 --out /tmp/synth_rosc.npz
    python scripts/audit_profile_bias.py report --source rosc_train=/tmp/rosc_train.npz \\
        --source synth_rosc=/tmp/synth_rosc.npz --reference rosc_train --bootstrap 1000 \\
        --out-json /tmp/audit.json

DEFINITIONS (Table 17; where the submitted code and the text disagreed, the text wins, and the old
code's quantity is kept as a diagnostic, named below):

  * Frames. A car-frame is LIVE if the frame is valid, the car is not demolished and the frame is
    not a kickoff (`kickoff_mask`: the ball within 100 uu of the centre spot, moving < 40 uu/s --
    the corpus has no phase field, so every source is held to this rule). MOVING = live with
    |v_xy| > 50 uu/s at t and t+1. Heading is the direction of travel; the turn rate dpsi is its
    change t -> t+1 in degrees per frame (20 fps).
  * idle: live frames below 50 uu/s. speed p90: of |v_xy| over live frames. supersonic: live
    frames above 2,100 uu/s (the game's 2,200 minus a margin for the corpus's speed noise).
  * ball chase: moving frames whose heading is within 30 deg of the ball. retreat: moving frames
    whose heading is within 30 deg of the car's OWN goal (the text's definition; the submitted
    code measured "moving away from the ball", cos < -0.5, kept as `retreat_from_ball_frac`).
  * floor coverage: entropy of live car-frames over 32 x 40 floor cells, normalised to 1.
  * turn variability: std of dpsi over moving frames. steering reversals: per (match, car), sign
    flips of the decisive turns (|dpsi| > 0.5 deg/frame) per second; median over (match, car).
    full lock: turning frames (|dpsi| > 1 deg/frame) above 0.85 x the car's turn limit AT ITS
    SPEED, the limit being the recorded cars' 95th-percentile yaw rate per 100 uu/s with a
    steering key held (`rlsynth/assets/car_fit.json`, `turn_rate_deg_s`). The submitted code
    used one cap for every speed (0.85 x 187.9 deg/s), kept as `turn_saturation_fixedcap_frac`.
  * coasting: moving frames with neither W nor S held. boost use at low / full tank: mean of the
    boost key (LShiftKey; the corpus bots never press LButton) on live frames with the tank
    below 25% / above 75%.
  * ball touches: ball |dv_xy| > 500 uu/s events per minute of play. demolitions: onsets of the
    `is_demolished` flag per 5 minutes of play (the submitted code counted >1,500 uu teleports,
    which also catch kickoff resets missed by the mask; kept as `teleports_per_5min`). A minute of
    play is 1,200 valid frames, replays excluded.
  * kickoffs: a kickoff starts at a rising edge of `kickoff_mask`; it is RELEASED when the first
    car has moved 100 uu (the corpus freezes the cars for a countdown, RoLeSynth v6 did not). A
    car rushes if it gains 400 uu toward the centre spot within 2 s of the release; the rush rate
    is the share of kickoffs where all four do. The opening spread is the std across kickoffs of
    the 61-frame (3.05 s) paths from the release, cars mirrored into one half and grouped by
    their spawn spot (Rocket League's diagonal, off-centre and back-centre spots), averaged over
    spots. (The submitted code anchored the paths at the reset, which on the corpus is frozen.)
  * between-car difference: (max - min) / mean of the four car slots' turn variability.
  * between-policy difference: Jensen-Shannon divergence (bits) of the steering choice
    {A, D, none, both}, conditioned on 72 states (ball bearing 8 x ball distance 3 x car speed
    3), between the first half of one car's match and the second half of ANOTHER car's, minus the
    same between the two halves of ONE car. Halves have equal sizes on both sides, so the
    finite-sample bias cancels: one fixed policy scores ~0, a policy zoo scores > 0.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from rolesynth_matches import F, K, map_matches

OPEN_FRAMES = 61  # 3.05 s at 20 fps
MOVING_UU_S = 50.0
COMMIT_UU = 400.0  # displacement toward the centre within 2 s that counts as rushing
COMMIT_F = 40  # the 2 s window, in frames
FREEZE_MOVE_UU = 100.0  # car displacement that ends the kickoff countdown freeze
FREEZE_MAX_F = 120  # longest countdown looked for (6 s)
BALL_STILL_UU_S = 40.0
BALL_CENTRE_UU = 100.0
FIRST_TOUCH_UU = 100.0  # ball displacement off the centre spot that ends a kickoff
FIELD_X, FIELD_Y = 4096.0, 5120.0
OCC_BINS = (32, 40)
SPEED_EDGES = np.arange(0.0, 2401.0, 10.0)
SUPERSONIC_UU_S = 2100.0
CONE_DEG = 30.0  # "heading points at": within this of the target's bearing
TURNING_DEG_F = 1.0
DECISIVE_DEG_F = 0.5
FULL_LOCK = 0.85
FIXED_CAP_DEG_F = 187.9 / 20.0  # the submitted code's single turn cap (corpus p99, deg/frame)
TOUCH_DV_UU_S = 500.0
TELEPORT_UU = 1500.0
#: Rocket League's kickoff spots, mirrored into blue's left half: diagonal, off-centre, back.
SPOTS = np.array([(-2048.0, -2560.0), (-256.0, -3840.0), (0.0, -4608.0)])
#: The between-policy states: ball bearing (8) x ball distance (3) x car speed (3).
JSD_DIST = (1000.0, 3000.0)
JSD_SPEED = (700.0, 1400.0)
JSD_STATES = 8 * 3 * 3

COUNTS = ("frames", "live", "idle", "moving", "chase", "retreat", "retreat_ball", "ss",
          "turning", "lock", "lock_fixed", "coast", "low", "low_key", "high", "high_key",
          "dpsi_n", "dpsi_s", "dpsi_ss", "touches", "demos", "teleports")  # fmt: skip
KICK = ("kick_go", "kick_teams", "kick_freeze", "kick_touch", "kick_spot", "kick_path")


def _turn_limit() -> tuple[np.ndarray, np.ndarray]:
    """(speed bin centres, deg/frame): the recorded cars' turn limit (module docstring)."""
    from rlsynth.assets import CAR_FIT

    fit = json.loads(Path(CAR_FIT).read_text())
    edges = np.asarray(fit["speed_bins_uu_s"])
    lim = np.asarray(fit["turn_rate_deg_s"], float) / 20.0
    ok = np.isfinite(lim)
    return ((edges[:-1] + edges[1:]) / 2)[ok], lim[ok]


TURN_LIMIT = _turn_limit()


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def kickoff_mask(ball_xy, ball_v, valid=None):
    """(T,2) ball position + velocity -> (T,) bool "this frame is a kickoff reset".

    THE kickoff definition for the whole harness: the recorded corpus carries no phase field, so a
    kickoff is the ball sitting still on the centre spot, and every source is measured by it.
    `scripts/build_kickoff_clip_bank.py` and `scripts/e1_input_matters.py` import this function."""
    m = (np.hypot(ball_xy[:, 0], ball_xy[:, 1]) < BALL_CENTRE_UU) & (
        np.hypot(ball_v[:, 0], ball_v[:, 1]) < BALL_STILL_UU_S
    )
    return m if valid is None else (m & valid)


def kickoff_starts(mask):
    """Rising edges of `kickoff_mask`; a mask that is already high at t=0 starts at 0."""
    return np.nonzero(np.diff(mask.astype(np.float32), prepend=0.0) > 0)[0]


# ---------------------------------------------------------------- collect: one match -> summary


def _kickoffs(loc, ball_xy, valid, starts) -> dict[str, list]:
    """Every kickoff of one match with a full 3 s after its release."""
    out = {k: [] for k in KICK}
    for t0 in starts:
        span = loc[t0 : t0 + FREEZE_MAX_F]
        if len(span) < 2 or np.isnan(span).any():
            continue
        moved = np.nonzero(np.linalg.norm(span - span[:1], axis=-1).max(1) > FREEZE_MOVE_UU)[0]
        if not len(moved):
            continue
        go = t0 + int(moved[0])
        if go + OPEN_FRAMES > len(loc) or not valid[go : go + OPEN_FRAMES].all():
            continue
        seg = loc[go : go + OPEN_FRAMES]  # (F, 4, 2)
        r = np.hypot(seg[..., 0], seg[..., 1])
        commit = (r[0][None] - r[: COMMIT_F + 1]).max(0) > COMMIT_UU
        start = loc[t0]
        blue = start[:, 1] < 0  # the spawn half IS the team at a kickoff
        out["kick_go"].append(int(commit.sum()))
        out["kick_teams"].append([int(commit[blue].sum()), int(commit[~blue].sum())])
        out["kick_freeze"].append((go - t0) * 0.05)
        b = ball_xy[go : go + OPEN_FRAMES]
        off = np.nonzero(np.hypot(b[:, 0], b[:, 1]) > FIRST_TOUCH_UU)[0]
        out["kick_touch"].append(off[0] * 0.05 if len(off) else np.nan)
        # mirror every car into blue's left half, then group by its spawn spot
        sy = np.where(start[:, 1] > 0, -1.0, 1.0)
        sx = np.where(start[:, 0] * sy > 0, -1.0, 1.0) * sy
        path = seg.transpose(1, 0, 2) * np.stack([sx, sy], -1)[:, None]  # (4, F, 2)
        out["kick_spot"].append(np.argmin(((path[:, 0, None] - SPOTS[None]) ** 2).sum(-1), 1))
        out["kick_path"].append(path.astype(np.float32))
    return out


def _steer_class(keys):
    a, d = keys[:, K["A"]], keys[:, K["D"]]
    return np.select([a & d, a, d], [3, 0, 1], default=2)


def summarize(m) -> dict:
    """One `rolesynth_matches.Match` -> the per-match sums every metric is built from."""
    T = m.frames
    c = dict.fromkeys(COUNTS, 0.0)
    c["frames"] = float(m.valid.sum())
    bxy, bv = m.ball[:, :2], m.ball[:, 3:5]
    kick = kickoff_mask(bxy, bv, m.valid)
    speed_hist = np.zeros(len(SPEED_EDGES) - 1)
    occ = np.zeros(OCC_BINS)
    flips = np.full(4, np.nan)
    slot = np.zeros((4, 3))
    jsd = np.zeros((4, 2, JSD_STATES, 4))
    lim_v, lim = TURN_LIMIT
    near_kick = np.convolve(kick.astype(float), np.ones(11), "same")[:-1] > 0
    for s in range(4):
        loc, vel = m.car[:, s, :2], m.car[:, s, 3:5]
        keys = m.keys[s]
        live = m.valid & ~kick & ~m.flags[:, s, F["is_demolished"]]
        speed = np.hypot(vel[:, 0], vel[:, 1])
        heading = np.degrees(np.arctan2(vel[:, 1], vel[:, 0]))
        mv = np.zeros(T, bool)  # moving
        mv[:-1] = live[:-1] & live[1:] & (speed[:-1] > MOVING_UU_S) & (speed[1:] > MOVING_UU_S)
        dpsi = np.full(T, np.nan)
        dpsi[:-1] = wrap_deg(np.diff(heading))
        dpsi[~mv] = np.nan
        gap = bxy - loc
        dist = np.hypot(gap[:, 0], gap[:, 1])
        bearing = wrap_deg(np.degrees(np.arctan2(gap[:, 1], gap[:, 0])) - heading)
        with np.errstate(invalid="ignore", divide="ignore"):
            toward = (vel * gap).sum(-1) / np.maximum(speed * dist, 1e-6)
        goal_y = -FIELD_Y if m.team[s] == 0 else FIELD_Y
        to_goal = wrap_deg(np.degrees(np.arctan2(goal_y - loc[:, 1], -loc[:, 0])) - heading)
        c["live"] += live.sum()
        c["idle"] += (live & (speed < MOVING_UU_S)).sum()
        c["moving"] += mv.sum()
        c["chase"] += (mv & (np.abs(bearing) < CONE_DEG)).sum()
        c["retreat"] += (mv & (np.abs(to_goal) < CONE_DEG)).sum()
        c["retreat_ball"] += (mv & (toward < -0.5)).sum()
        c["ss"] += (live & (speed > SUPERSONIC_UU_S)).sum()
        speed_hist += np.histogram(speed[live], SPEED_EDGES)[0]
        occ += np.histogram2d(loc[live, 0], loc[live, 1], bins=OCC_BINS,
                              range=[[-FIELD_X, FIELD_X], [-FIELD_Y, FIELD_Y]])[0]  # fmt: skip
        d = dpsi[mv]
        turning = np.abs(d) > TURNING_DEG_F
        c["turning"] += turning.sum()
        c["lock"] += (turning & (np.abs(d) > FULL_LOCK * np.interp(speed[mv], lim_v, lim))).sum()
        c["lock_fixed"] += (turning & (np.abs(d) > FULL_LOCK * FIXED_CAP_DEG_F)).sum()
        c["dpsi_n"] += len(d)
        c["dpsi_s"] += d.sum()
        c["dpsi_ss"] += (d**2).sum()
        slot[s] += (len(d), d.sum(), (d**2).sum())
        decisive = dpsi[np.abs(np.nan_to_num(dpsi)) > DECISIVE_DEG_F]
        if len(decisive) >= 40:
            flips[s] = (np.diff(np.sign(decisive)) != 0).sum() / (T / 20.0)
        c["coast"] += (mv & ~keys[:, K["W"]] & ~keys[:, K["S"]]).sum()
        tank, boost = m.car[:, s, 10], keys[:, K["LShiftKey"]]
        low, high = live & (tank < 0.25), live & (tank > 0.75)
        c["low"] += low.sum()
        c["low_key"] += (low & boost).sum()
        c["high"] += high.sum()
        c["high_key"] += (high & boost).sum()
        demo = m.flags[:, s, F["is_demolished"]] & m.valid
        c["demos"] += (demo[1:] & ~demo[:-1]).sum()
        hop = np.nan_to_num(np.hypot(*np.diff(loc, axis=0).T)) > TELEPORT_UU
        c["teleports"] += (hop & ~near_kick & m.valid[:-1] & m.valid[1:]).sum()
        # between-policy: the steering class per state, separately for each half of the match
        st = ((((bearing + 180.0) // 45.0) % 8) * 9 + np.digitize(dist, JSD_DIST) * 3
              + np.digitize(speed, JSD_SPEED))  # fmt: skip
        half = (np.arange(T) >= T // 2).astype(int)
        np.add.at(jsd[s], (half[mv], st[mv].astype(int), _steer_class(keys)[mv]), 1)
    dv = np.nan_to_num(np.hypot(*np.diff(bv, axis=0).T))
    spike = dv > TOUCH_DV_UU_S
    c["touches"] = float((spike & ~np.roll(spike, 1)).sum())
    out = {"counts": np.array([c[k] for k in COUNTS]), "speed_hist": speed_hist,
           "occ": occ.ravel(), "flips": flips, "slot": slot, "jsd": jsd}  # fmt: skip
    out.update(_kickoffs(m.car[:, :, :2], bxy, m.valid, kickoff_starts(kick)))
    return out


PER_MATCH = ("counts", "speed_hist", "occ", "flips", "slot", "jsd")


def collect(a) -> int:
    per = map_matches(a.index, a.matches, summarize, seed=a.seed, workers=a.workers)
    bank = {k: np.stack([p[k] for p in per]) for k in PER_MATCH}
    n_kick = [len(p["kick_go"]) for p in per]
    bank["kick_match"] = np.repeat(np.arange(len(per)), n_kick)
    for k in KICK:
        bank[k] = np.stack([np.asarray(x) for p in per for x in p[k]])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **bank, index=a.index, seed=a.seed)
    print(f"wrote {a.out}: {len(per)} matches, {sum(n_kick)} kickoffs")
    return 0


# ---------------------------------------------------------------- report


def _ent_bits(x: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(x > 0, x * np.log2(x), 0.0).sum(-1)


def _jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
    """Occupancy-weighted conditional JSD of two (states, 4) count tables, in bits."""
    n_p, n_q = p.sum(1), q.sum(1)
    ok = (n_p > 0) & (n_q > 0)
    if not ok.any():
        return float("nan")
    p, q = p[ok] / n_p[ok, None], q[ok] / n_q[ok, None]
    w = n_p[ok] + n_q[ok]
    js = _ent_bits((p + q) / 2) - (_ent_bits(p) + _ent_bits(q)) / 2
    return float((js * w).sum() / w.sum())


def _between_policy(jsd: np.ndarray, rng, pairs: int = 400) -> float:
    """JSD(half 1 of car i, half 2 of car j), i != j, minus JSD(half 1 of i, half 2 of i)."""
    cars = jsd.reshape(-1, 2, JSD_STATES, 4)
    cars = cars[(cars.sum((2, 3)) > 0).all(1)]
    if len(cars) < 4:
        return float("nan")
    n = min(pairs, len(cars))
    own = rng.choice(len(cars), n, replace=False)
    other = (own + rng.integers(1, len(cars), n)) % len(cars)
    within = np.mean([_jsd_bits(cars[i, 0], cars[i, 1]) for i in own])
    between = np.mean([_jsd_bits(cars[i, 0], cars[j, 1]) for i, j in zip(own, other, strict=True)])
    return float(between - within)


def _pct(hist: np.ndarray, q: float) -> float:
    cdf = np.cumsum(hist) / max(hist.sum(), 1)
    i = int(np.searchsorted(cdf, q))
    lo = cdf[i - 1] if i else 0.0
    return float(SPEED_EDGES[i] + 10.0 * (q - lo) / max(cdf[i] - lo, 1e-12))


def _std(n, s, ss):
    return np.sqrt(np.maximum(ss / n - (s / n) ** 2, 0.0))


def metrics(bank: dict, sel: np.ndarray | None = None, seed: int = 0) -> dict:
    """Every metric of the matches `sel` (indices into the bank, repeats allowed; None = all)."""
    n = len(bank["counts"])
    sel = np.arange(n) if sel is None else np.asarray(sel)
    c = dict(zip(COUNTS, bank["counts"][sel].sum(0), strict=True))
    nan = float("nan")

    def ratio(a, b):
        return float(c[a] / c[b]) if c[b] else nan

    minutes = c["frames"] / 1200.0
    r = {
        "matches": len(sel),
        "idle_frac": ratio("idle", "live"),
        "speed_p90_uu_s": _pct(bank["speed_hist"][sel].sum(0), 0.9),
        "supersonic_frac": ratio("ss", "live"),
        "chase_frac": ratio("chase", "moving"),
        "retreat_frac": ratio("retreat", "moving"),
        "retreat_from_ball_frac": ratio("retreat_ball", "moving"),
        "turn_std_deg_f": float(_std(c["dpsi_n"], c["dpsi_s"], c["dpsi_ss"])),
        "turn_flip_hz": float(np.nanmedian(bank["flips"][sel])),
        "turn_saturation_frac": ratio("lock", "turning"),
        "turn_saturation_fixedcap_frac": ratio("lock_fixed", "turning"),
        "coast_frac_keys": ratio("coast", "moving"),
        "boost_when_low": ratio("low_key", "low"),
        "boost_when_high": ratio("high_key", "high"),
        "touches_per_min": c["touches"] / minutes,
        "demolitions_per_5min": 5 * c["demos"] / minutes,
        "teleports_per_5min": 5 * c["teleports"] / minutes,
    }
    occ = bank["occ"][sel].sum(0)
    p = occ[occ > 0] / occ.sum()
    r["occupancy_entropy_norm"] = float(-(p * np.log2(p)).sum() / math.log2(occ.size))
    sl = bank["slot"][sel].sum(0)
    sd = _std(sl[:, 0], sl[:, 1], sl[:, 2])
    r["slot_turnstd_rel_spread"] = float((sd.max() - sd.min()) / sd.mean())
    r["between_policy_jsd_bits"] = _between_policy(bank["jsd"][sel], np.random.default_rng(seed))
    # kickoffs: those of the selected matches (a match drawn twice brings its kickoffs twice)
    bounds = np.searchsorted(bank["kick_match"], np.arange(n + 1))
    k = np.concatenate([np.arange(bounds[i], bounds[i + 1]) for i in sel]).astype(int)
    r["kickoffs"] = len(k)
    if not len(k):
        return r
    go = bank["kick_go"][k]
    touch = bank["kick_touch"][k]
    r["kickoff_all4_frac_go"] = float((go >= 4).mean())
    r["kickoff_committers_go_mean"] = float(go.mean())
    r["kickoff_both_teams_frac"] = float((bank["kick_teams"][k] >= 1).all(1).mean())
    r["kickoff_freeze_s_med"] = float(np.median(bank["kick_freeze"][k]))
    r["first_touch_s_med"] = float(np.nanmedian(touch)) if np.isfinite(touch).any() else nan
    r["no_touch_3s_frac"] = float(np.isnan(touch).mean())
    paths = bank["kick_path"][k].reshape(-1, OPEN_FRAMES, 2)
    spots = bank["kick_spot"][k].ravel()
    spreads = [
        paths[spots == s].std(0).mean() for s in range(len(SPOTS)) if (spots == s).sum() >= 4
    ]
    r["opening_path_spread_uu"] = float(np.mean(spreads)) if spreads else nan
    return r


#: The Table 17 rows, in the paper's order, then supersonic share (E.1 calibrates it too).
TABLE11 = ("turn_flip_hz", "turn_std_deg_f", "turn_saturation_frac", "coast_frac_keys",
           "boost_when_low", "boost_when_high", "touches_per_min", "speed_p90_uu_s",
           "idle_frac", "chase_frac", "retreat_frac", "occupancy_entropy_norm",
           "slot_turnstd_rel_spread", "between_policy_jsd_bits", "kickoff_all4_frac_go",
           "opening_path_spread_uu", "demolitions_per_5min", "supersonic_frac")  # fmt: skip


#: The bank being resampled, inherited by the forked workers rather than pickled into every task.
_BANK: dict = {}


def _boot_one(task):
    sel, seed = task
    return metrics(_BANK, sel, seed)


def bootstrap(bank: dict, n_boot: int, seed: int, jobs: int) -> list[dict]:
    """`n_boot` match resamples, all drawn up front so the result does not depend on scheduling."""
    import multiprocessing as mp

    rng = np.random.default_rng(seed)
    n = len(bank["counts"])
    tasks = [(rng.integers(0, n, n), seed + i) for i in range(n_boot)]
    _BANK.clear()
    _BANK.update(bank)
    if jobs > 1:
        with mp.get_context("fork").Pool(jobs) as pool:
            return pool.map(_boot_one, tasks, chunksize=4)
    return [_boot_one(t) for t in tasks]


def verdict(lo: float, hi: float, tol: float) -> str:
    """'within' if the whole CI of the relative gap lies in [-tol, tol], 'outside' if it lies
    wholly outside, 'undetermined' otherwise."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "undetermined"
    if -tol <= lo and hi <= tol:
        return "within"
    if hi < -tol or lo > tol:
        return "outside"
    return "undetermined"


def report(a) -> int:
    banks = {}
    for spec in (part for value in a.source for part in value.split()):
        name, path = spec.split("=", 1)
        banks[name] = dict(np.load(path, allow_pickle=False))
    out: dict = {"metrics": {}, "ci95": {}}
    boots = {}
    for name, bank in banks.items():
        out["metrics"][name] = metrics(bank, seed=a.bootstrap_seed)
        if a.bootstrap:
            boots[name] = bootstrap(bank, a.bootstrap, a.bootstrap_seed, a.bootstrap_jobs)
            out["ci95"][name] = {
                k: [float(np.nanpercentile([b[k] for b in boots[name]], q)) for q in (2.5, 97.5)]
                for k in out["metrics"][name]
            }
    if a.reference and boots:
        # The relative gap's CI: the two sources resampled independently, paired by draw order.
        ref, out["gap"] = boots[a.reference], {}
        for name in banks:
            if name == a.reference:
                continue
            out["gap"][name] = {}
            for k in TABLE11:
                rel = [b[k] / r[k] - 1 for b, r in zip(boots[name], ref, strict=True) if r[k]]
                lo, hi = np.nanpercentile(rel, [2.5, 97.5]) if rel else (np.nan, np.nan)
                point = out["metrics"][name][k] / out["metrics"][a.reference][k] - 1
                out["gap"][name][k] = {"rel": float(point), "ci95": [float(lo), float(hi)],
                                       "verdict": verdict(lo, hi, a.tolerance)}  # fmt: skip
        out["reference"], out["tolerance"] = a.reference, a.tolerance
    # Figure 5 left: the first source on a seeded random 25 / 50 / 100% of its matches.
    first = next(iter(banks))
    n = len(banks[first]["counts"])
    order = np.random.default_rng(a.flat_seed).permutation(n)
    out["flatness"] = {first: {}}
    for frac in (0.25, 0.5, 1.0):
        sub = np.sort(order[: max(1, round(n * frac))])
        m = metrics(banks[first], sub)
        keep = (
            "turn_std_deg_f",
            "opening_path_spread_uu",
            "occupancy_entropy_norm",
            "retreat_frac",
        )
        out["flatness"][first][f"{frac:.2f}"] = {k: m[k] for k in keep} | {"n_match": len(sub)}
    out["bootstrap"] = {"resamples": a.bootstrap, "unit": "match", "seed": a.bootstrap_seed}
    _print(out, list(banks))
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(out, indent=1))
    print(f"wrote {a.out_json}")
    if a.fig_dir:
        figures(banks, Path(a.fig_dir))
    return 0


def _print(out: dict, names: list[str]) -> None:
    w = 28 if out["ci95"] else 12
    print(f"{'metric':30}" + "".join(f"{n[: w - 1]:>{w}}" for n in names))
    for k in out["metrics"][names[0]]:
        cells = []
        for n in names:
            cell = f"{out['metrics'][n].get(k, float('nan')):.4g}"
            if out["ci95"]:
                lo, hi = out["ci95"][n].get(k, (np.nan, np.nan))
                cell += f" [{lo:.3g},{hi:.3g}]"
            v = out.get("gap", {}).get(n, {}).get(k)
            cell += (
                {"within": " =", "outside": " x", "undetermined": " ?"}[v["verdict"]] if v else ""
            )
            cells.append(cell.rjust(w))
        print(f"{k:30}" + "".join(cells))


def figures(banks: dict, fig_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    names = list(banks)
    fig, axes = plt.subplots(2, len(names), figsize=(3.6 * len(names), 8.4), squeeze=False)
    for j, n in enumerate(names):
        ax = axes[0, j]
        for path in banks[n]["kick_path"][:60]:
            for car in path:
                ax.plot(car[:, 0], car[:, 1], color="#0072B2", alpha=0.15, lw=1)
        ax.plot(0, 0, "o", color="#1a1a1a", ms=5)
        ax.set_title(f"{n}: 3 s after the release", fontsize=9)
        ax.set_xlim(-FIELD_X, FIELD_X), ax.set_ylim(-FIELD_Y, FIELD_Y), ax.set_aspect("equal")
        occ = banks[n]["occ"].sum(0).reshape(OCC_BINS)
        axes[1, j].imshow(np.log1p(occ).T, origin="lower", cmap="Blues", aspect="equal",
                          extent=[-FIELD_X, FIELD_X, -FIELD_Y, FIELD_Y])  # fmt: skip
        axes[1, j].set_title(f"{n}: car occupancy (log)", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "kickoffs_and_occupancy.png", dpi=140)
    print(f"wrote {fig_dir / 'kickoffs_and_occupancy.png'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--index", required=True, help="a webdataset index.json with physics members")
    c.add_argument("--matches", type=int, default=1000, help="0 = every match of the index")
    c.add_argument("--seed", type=int, default=0, help="which matches (a hash of the match id)")
    c.add_argument("--workers", type=int, default=16)
    c.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--source", action="append", required=True, metavar="name=bank.npz",
                   help="repeatable; one value may hold several whitespace-separated pairs")  # fmt: skip
    r.add_argument("--reference", help="the source the others are compared with (relative gaps)")
    r.add_argument("--tolerance", type=float, default=0.05, help="the 'within' band of a gap")
    r.add_argument("--flat-seed", type=int, default=0, help="seed of Figure 5 left's subsets")
    r.add_argument("--bootstrap", type=int, default=0, help="match resamples for 95%% CIs")
    r.add_argument("--bootstrap-seed", type=int, default=0)
    r.add_argument("--bootstrap-jobs", type=int, default=16)
    r.add_argument("--out-json", required=True)
    r.add_argument("--fig-dir")
    a = ap.parse_args()
    return collect(a) if a.cmd == "collect" else report(a)


if __name__ == "__main__":
    sys.exit(main() or 0)
