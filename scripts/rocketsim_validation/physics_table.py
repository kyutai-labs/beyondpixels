"""Table 11 with match-bootstrap CIs: one set of estimators on every trajectory source.

    collect  one pickle of per-match samples per source (the slow part, parallel over matches)
    report   estimates + 95% percentile-bootstrap CIs over matches -> <out>/table6.json

Sources (each named; any number of each kind):

    --rosc NAME=TAR[,TAR...]   recordings (`*_label_v4` webdataset tars), or rlsynth's packed
                               shards (`shards/*.tar`). One perspective per match_id (the four
                               are byte-identical up to `is_local`), goal-replay frames dropped. `--rosc-every K` keeps the matches whose
                               match_id hashes to 0 mod K (seeded, so any K-subset is the same).
    --rocketsim                RocketSim driven by the recorded keys of those same RoSc matches
                               (rocketsim_replay.py); adds the source `rocketsim_<NAME>`.
    --synth NAME=GLOB          rlsynth `game_*.jsonl` trajectories (v6, v7, ...); `--synth-per-dir`
                               caps the matches taken from each directory.
    --generate NAME=PROFILE:N  N fresh 300 s matches from the rlsynth on PYTHONPATH (no data).

Estimators: `corpus/measure_physics.process_frames` (unchanged, except the wall-bounce filter
runs without its engine-specific reach test, see there) gives the per-event samples; `estimate`
below reduces them with the paper's rules. One is new: `throttle_top_speed`, the p99 of the
post-step speed over accelerating ground rows whose boost tank does not move over frames i-2..i+2
(the paper's rule, the first 100 uu/s bin whose no-boost p95 is 0, only resolves a bin edge, and
its "boost not decreasing" flag lets pad pickups during boost through). `boost_accel` is the
paper's plateau, the p95 ground acceleration at 1500-1900 uu/s: in Rocket League throttle adds
nothing there, so it is the boost; in an engine whose throttle still pulls it is not.
validate_estimators.py proves each estimator on data with known constants.

    python physics_table.py collect --out D --rosc rosc_train=... --rocketsim --synth v6=...
    python physics_table.py report --out D
    python physics_table.py all ... --ball-replay     # + replay_ball.py on the same matches
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import pickle
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "corpus")]

import measure_physics as mp  # noqa: E402

DT = mp.DT
PLATEAU_BINS = (1500, 1600, 1700, 1800)


# ------------------------------------------------------------------ per-match samples
def merge(outs):
    """Concatenate the per-segment outputs of one match."""
    m = {"nframes": sum(o["nframes"] for o in outs)}
    for k in mp.ARRKEYS:
        xs = [np.asarray(o[k]) for o in outs if len(o[k])]
        m[k] = np.concatenate(xs) if xs else np.zeros((0,) + np.asarray(outs[0][k]).shape[1:])
    return m


def compact(m):
    """The samples the estimators need, small enough to keep for thousands of matches."""
    ff = np.asarray(m["ff_pairs"], np.float64).reshape(-1, 6)
    ratios = [
        ff[np.abs(ff[:, ax]) > 500.0, 3 + ax] / ff[np.abs(ff[:, ax]) > 500.0, ax] for ax in (0, 1)
    ]
    ac = np.asarray(m["accel"]).reshape(-1, 4)
    keep = (ac[:, 0] >= 1000) | ((ac[:, 0] >= 100) & (ac[:, 0] < 200))
    return {
        "nframes": m["nframes"],
        "grav_v": np.asarray(m["grav_v"], np.float32),
        "grav_vbar": np.asarray(m["grav_vbar"], np.float32),
        "drag": np.concatenate(ratios).astype(np.float32),
        "floor": np.asarray(m["floor_corr"], np.float32),
        "floor_naive": np.asarray(m["floor_naive"], np.float32),
        "floor_tang": np.asarray(m["floor_tang"], np.float32),
        "wall": np.concatenate([m["wallx_corr"], m["wally_corr"]]).astype(np.float32),
        "rest_z": np.asarray(m["rest_z"], np.float32),
        "drain": np.asarray(m["boost_drain"], np.float32),
        "jump": np.asarray(m["jump_vz"], np.float32),
        "accel": ac[keep].astype(np.float32),
        "car_frames": len(m["car_speed"]),
        "touch": np.asarray(m["touch"], np.float32).reshape(-1, 4),
    }


def measure(segments):
    return compact(merge([mp.process_frames(s, wall_reach_check=False) for s in segments]))


def split_live(frames):
    """Split a recording at its goal-replay frames (re-shown play is not new physics)."""
    segs, cur = [], []
    for f in frames:
        if f.get("is_replay"):
            if cur:
                segs.append(cur)
            cur = []
        else:
            cur.append(f)
    return [s for s in segs + [cur] if len(s) >= 10]


# ------------------------------------------------------------------ sources
def _keep(match_id, every):
    return int(hashlib.sha1(match_id.encode()).hexdigest(), 16) % every == 0


PHYSICS_EXT = ("physics.jsonl", "physics", "physics.gz")  # corpus; rlsynth plain; rlsynth >= v7


def _shard_index(tar):
    """The index entries of one shard: the corpus's `<shard>_index.json`, or rlsynth's
    `<part>_index.json` / `index.json` filtered to this tar."""
    t = Path(tar)
    for p in (
        t.with_name(t.stem + "_index.json"),
        t.with_name(t.stem.split("_")[0] + "_index.json"),
        t.with_name("index.json"),
    ):
        if p.exists():
            entries = json.loads(p.read_text())["entries"]
            return [e for e in entries if e.get("shard", t.name) == t.name]
    raise FileNotFoundError(f"no index next to {tar}")


def iter_rosc(tar, every=1, with_keys=False):
    """The selected matches of one shard: (match_id, frames, {player_id: [key sets]} | None).

    One perspective per match (the lowest key); with `with_keys`, only matches with all four
    perspectives, whose key logs are then read too. Reads the corpus's tars and rlsynth's packed
    shards alike (`.physics.jsonl`, `.physics` or `.physics.gz` members).
    """
    import gzip

    idx = _shard_index(tar)
    by_match = collections.defaultdict(list)
    for e in idx:
        by_match[e["gi_metadata"]["match_id"]].append(e)
    chosen = {
        m: sorted(es, key=lambda e: e["key"]) for m, es in by_match.items() if _keep(m, every)
    }
    if with_keys:
        chosen = {m: es for m, es in chosen.items() if len(es) == 4}
    phys = {es[0]["key"] for es in chosen.values()}
    keys = {e["key"] for es in chosen.values() for e in es} if with_keys else set()
    blobs = {}
    with tarfile.open(tar, "r:") as tf:
        for mem in tf:
            stem, _, ext = mem.name.partition(".")
            if ext in PHYSICS_EXT and stem in phys:
                b = tf.extractfile(mem).read()
                blobs[stem + ".physics"] = gzip.decompress(b) if ext.endswith(".gz") else b
            elif ext == "jsonl" and stem in keys:
                blobs[mem.name] = tf.extractfile(mem).read()
    for m, es in chosen.items():
        raw = blobs.pop(es[0]["key"] + ".physics").decode().splitlines()
        frames = [json.loads(x) for x in raw if x.strip()]
        kb = None
        if with_keys:
            kb = {
                e["gi_metadata"]["player_id"]: [
                    set(json.loads(x)["keys"])
                    for x in blobs.pop(e["key"] + ".jsonl").decode().splitlines()
                ]
                for e in es
            }
        yield m, frames, kb


def rocketsim_module():
    from common import init_flat_arena

    return init_flat_arena(Path(os.environ.get("RS_MESH_DIR", "/tmp")) / f"rsmesh_{os.getpid()}")


def _rosc_shard(tar, every, with_rocketsim):
    """All selected matches of one shard -> [(match_id, rosc record, rocketsim record | None)]."""
    if with_rocketsim:
        import rocketsim_replay

        rs = rocketsim_module()
    out = []
    for m, frames, kb in iter_rosc(tar, every, with_rocketsim):
        rec = measure(split_live(frames))
        rec["match_id"] = m
        sim = None
        if with_rocketsim:
            segs, errs = rocketsim_replay.replay_match(rs, frames, kb)
            sim = measure(segs)
            sim["match_id"], sim["replay_err"] = m, errs
        out.append((m, rec, sim))
    return out


def _synth_one(path):
    rec = measure([mp.read_frames(path)])
    rec["match_id"] = path
    return rec


def _generate_one(args):
    profile, seed = args
    from rlsynth.sim.run import generate_run
    from rlsynth.world_profile import variants

    t0 = time.perf_counter()
    _, frames, _ = generate_run(variants.load("ground_truth"), profile, duration_s=300.0, seed=seed)
    rec = measure([frames])
    rec["match_id"], rec["gen_s"] = f"{profile}:{seed}", time.perf_counter() - t0
    return rec


def collect(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    with ProcessPoolExecutor(a.procs) as ex:
        for spec in a.rosc:
            name, tars = spec.split("=", 1)
            tars = [t for x in tars.split(",") for t in sorted(glob.glob(x))]
            futs = [ex.submit(_rosc_shard, t, a.rosc_every, a.rocketsim) for t in tars]
            jobs.append((name, futs, "rosc"))
        for spec in a.synth:
            name, pat = spec.split("=", 1)
            per_dir = collections.defaultdict(list)
            for p in sorted(glob.glob(pat)):
                per_dir[os.path.dirname(p)].append(p)
            paths = [p for ps in per_dir.values() for p in ps[: a.synth_per_dir or None]]
            jobs.append((name, [ex.submit(_synth_one, p) for p in paths], "one"))
        for spec in a.generate:
            name, rest = spec.split("=", 1)
            profile, n = rest.split(":")
            futs = [ex.submit(_generate_one, (profile, a.seed0 + i)) for i in range(int(n))]
            jobs.append((name, futs, "one"))
        for name, futs, kind in jobs:
            recs, sims = [], []
            for f in futs:
                if kind == "one":
                    recs.append(f.result())
                    continue
                for _, rec, sim in f.result():
                    recs.append(rec)
                    if sim is not None:
                        sims.append(sim)
            for nm, rr in ((name, recs), (f"rocketsim_{name}", sims)):
                if rr:
                    (out / f"samples_{nm}.pkl").write_bytes(pickle.dumps(rr))
                    print(f"{nm}: {len(rr)} matches", flush=True)


# ------------------------------------------------------------------ estimators
class Pooled:
    """One sample pooled over matches, reweighted per bootstrap draw (weights = match counts)."""

    def __init__(self, arrays):
        lens = np.array([len(x) for x in arrays])
        vals = np.concatenate(arrays) if len(arrays) else np.zeros(0)
        self.order = np.argsort(vals, kind="stable")
        self.vals = vals[self.order].astype(np.float64)
        self.mi = np.repeat(np.arange(len(arrays)), lens)[self.order]

    def _w(self, w):
        return w[self.mi]

    def n(self, w):
        return float(self._w(w).sum())

    def quantile(self, w, q):
        ww = self._w(w)
        c = np.cumsum(ww)
        if len(c) == 0 or c[-1] == 0:
            return float("nan")
        return float(self.vals[min(np.searchsorted(c, q * c[-1]), len(c) - 1)])

    def mean(self, w, lo=-np.inf, hi=np.inf):
        ww = self._w(w) * ((self.vals >= lo) & (self.vals <= hi))
        return float((ww * self.vals).sum() / ww.sum()) if ww.sum() else float("nan")


def prepare(recs):
    def acc_sel(r, lo, boost):
        a = r["accel"]
        m = (a[:, 0] >= lo) & (a[:, 0] < lo + 100)
        if boost is not None:
            m &= (a[:, 2] < 0.5) if boost else (a[:, 2] > 0.5)
        return a[m]

    P = {
        k: Pooled([r[k] for r in recs])
        for k in (
            "grav_v",
            "drag",
            "floor",
            "floor_naive",
            "floor_tang",
            "wall",
            "rest_z",
            "drain",
            "jump",
        )
    }
    for lo in PLATEAU_BINS:
        P[f"acc{lo}"] = Pooled([acc_sel(r, lo, None)[:, 1] for r in recs])
    for lo in range(100, 2300, 100):
        P[f"accnb{lo}"] = Pooled([acc_sel(r, lo, False)[:, 1] for r in recs])
    top = []
    for r in recs:
        a = r["accel"]
        m = (a[:, 3] > 0.5) & (a[:, 1] > 50.0)
        top.append(a[m, 0] + a[m, 1] * DT)
    P["top"] = Pooled(top)
    P["_grav"] = [(r["grav_v"], r["grav_vbar"]) for r in recs]
    t = [r["touch"] for r in recs]
    P["touch_elev"] = Pooled([x[:, 1] for x in t])
    P["touch_speed"] = Pooled([x[:, 2] for x in t])
    P["touch_aerial"] = Pooled([(x[:, 0] > 300.0).astype(np.float64) for x in t])
    P["_touches"] = np.array([len(x) for x in t], np.float64)
    P["_car_min"] = np.array([r["car_frames"] * DT / 60.0 for r in recs])
    return P


def _gravity_dragcorr(per_match, w, k):
    """Per-window v_z slope plus k * mean v_z (dv_z/dt = g - k v_z), 5-95% trimmed mean."""
    vals = np.concatenate([s + k * vb for s, vb in per_match]).astype(np.float64)
    ww = np.repeat(w, [len(s) for s, _ in per_match])
    o = np.argsort(vals)
    vals, ww = vals[o], ww[o]
    c = np.cumsum(ww)
    lo = vals[np.searchsorted(c, 0.05 * c[-1])]
    hi = vals[min(np.searchsorted(c, 0.95 * c[-1]), len(c) - 1)]
    m = (vals >= lo) & (vals <= hi)
    return float((vals[m] * ww[m]).sum() / ww[m].sum())


def estimate(P, w):
    q = Pooled.quantile
    lo, hi = q(P["grav_v"], w, 0.05), q(P["grav_v"], w, 0.95)
    e = {
        "gravity": P["grav_v"].mean(w, lo, hi),
        "air_drag": -q(P["drag"], w, 0.5),
        "gravity_dragcorr": _gravity_dragcorr(P["_grav"], w, -q(P["drag"], w, 0.5)),
        "floor_restitution": q(P["floor"], w, 0.5),
        "floor_restitution_naive": q(P["floor_naive"], w, 0.5),
        "floor_tangential_retention": q(P["floor_tang"], w, 0.5),
        "wall_restitution": q(P["wall"], w, 0.5),
        "ball_rest_z": q(P["rest_z"], w, 0.5),
        "jump_vz": q(P["jump"], w, 0.5),
    }
    # boost drain: mean within +-0.02 of the modal 0.005-wide bin (the paper's estimator)
    d = P["drain"]
    if d.n(w):
        ww = d._w(w)
        h, edges = np.histogram(d.vals, bins=400, range=(0, 2.0), weights=ww)
        mi = h.argmax()
        e["boost_drain"] = d.mean(w, edges[mi] - 0.02 + 1e-12, edges[mi + 1] + 0.02 - 1e-12)
    else:
        e["boost_drain"] = float("nan")
    p95 = {k: q(P[k], w, 0.95) for k in P if k.startswith("acc")}
    e["boost_accel"] = float(np.mean([p95[f"acc{b}"] for b in PLATEAU_BINS]))
    e["throttle_top_speed"] = q(P["top"], w, 0.99)
    e["top_speed_bin_paper"] = next(
        (b for b in range(1000, 2300, 100) if p95[f"accnb{b}"] == 0.0), float("nan")
    )
    e["throttle_accel_100"] = p95["accnb100"]
    e["throttle_accel_1300"] = p95["accnb1300"]
    e["touch_elevation_deg"] = q(P["touch_elev"], w, 0.5)
    e["touch_ball_speed"] = q(P["touch_speed"], w, 0.5)
    e["touch_aerial_share"] = P["touch_aerial"].mean(w)
    e["touches_per_car_min"] = float((w * P["_touches"]).sum() / (w * P["_car_min"]).sum())
    return e


N_OF = {
    "gravity": "grav_v",
    "gravity_dragcorr": "grav_v",
    "air_drag": "drag",
    "floor_restitution": "floor",
    "floor_restitution_naive": "floor_naive",
    "floor_tangential_retention": "floor_tang",
    "wall_restitution": "wall",
    "ball_rest_z": "rest_z",
    "jump_vz": "jump",
    "boost_drain": "drain",
    "throttle_top_speed": "top",
    "touch_elevation_deg": "touch_elev",
}


def bootstrap(recs, B=1000, seed=0):
    P = prepare(recs)
    n = len(recs)
    w1 = np.ones(n)
    point = estimate(P, w1)
    rng = np.random.default_rng(seed)
    draws = collections.defaultdict(list)
    for _ in range(B):
        w = rng.multinomial(n, np.full(n, 1.0 / n)).astype(np.float64)
        for k, v in estimate(P, w).items():
            draws[k].append(v)
    out = {"n_matches": n, "hours": sum(r["nframes"] for r in recs) * DT / 3600}
    for k, v in point.items():
        d = np.array(draws[k], np.float64)
        d = d[np.isfinite(d)]
        out[k] = {
            "value": v,
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
            if len(d)
            else None,
        }
        if k in N_OF:
            out[k]["n_events"] = int(P[N_OF[k]].n(w1))
    if all("gen_s" in r for r in recs):
        g = np.array([r["gen_s"] for r in recs])
        out["gen_s_per_match_incl_measure"] = float(np.median(g))
    if all("replay_err" in r for r in recs):
        out["replay_error_uu"] = replay_summary(recs, B, seed)
    return out


def replay_summary(recs, B, seed):
    """Median car / ball position error of the RocketSim key replay, match-bootstrapped."""
    rng = np.random.default_rng(seed)
    res = {}
    for who in ("car", "ball"):
        for h in recs[0]["replay_err"][who]:
            per = [np.asarray(r["replay_err"][who][h]) for r in recs]
            P = Pooled(per)
            n = len(per)
            pt = P.quantile(np.ones(n), 0.5)
            bs = [
                P.quantile(rng.multinomial(n, np.full(n, 1 / n)).astype(float), 0.5)
                for _ in range(B // 5)
            ]
            res[f"{who}_{int(h) * DT:g}s"] = {
                "median": pt,
                "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                "p90": P.quantile(np.ones(n), 0.9),
                "n": int(P.n(np.ones(n))),
            }
    return res


def report(a):
    out = Path(a.out)
    table = {}
    for p in sorted(out.glob("samples_*.pkl")):
        name = p.stem.removeprefix("samples_")
        table[name] = bootstrap(pickle.loads(p.read_bytes()), a.bootstrap)
        print(
            name,
            json.dumps(
                {
                    k: v["value"] if isinstance(v, dict) and "value" in v else v
                    for k, v in table[name].items()
                    if k != "replay_error_uu"
                }
            ),
            flush=True,
        )
    (out / "table6.json").write_text(json.dumps(table, indent=1))
    return table


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("stage", choices=("collect", "report", "all"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--rosc", action="append", default=[])
    ap.add_argument("--rosc-every", type=int, default=1)
    ap.add_argument("--rocketsim", action="store_true")
    ap.add_argument("--synth", action="append", default=[])
    ap.add_argument("--synth-per-dir", type=int, default=0)
    ap.add_argument("--generate", action="append", default=[])
    ap.add_argument("--seed0", type=int, default=900001)
    ap.add_argument("--procs", type=int, default=min(28, os.cpu_count() or 1))
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument(
        "--ball-replay", action="store_true", help="also run replay_ball.py on the --rosc tars"
    )
    a = ap.parse_args(argv)
    # launcheon renders a swept list as ONE quoted token; accept space-separated specs too
    for k in ("rosc", "synth", "generate"):
        setattr(a, k, [x for arg in getattr(a, k) for x in arg.split()])
    if a.stage in ("collect", "all"):
        collect(a)
    if a.stage in ("report", "all"):
        report(a)
    if a.ball_replay:
        import replay_ball

        tars = [t for spec in a.rosc for t in spec.split("=", 1)[1].split(",")]
        replay_ball.run(a.out, tars, a.rosc_every, a.procs, a.bootstrap)


if __name__ == "__main__":
    main()
