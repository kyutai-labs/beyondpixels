"""Dataset statistics from the per-episode meta.json files (and a sample of state records).

.venv-sf/bin/python -m ego.dataset_stats GEN_OUT [--sample 40]
"""

import argparse
import collections
import glob
import gzip
import json
import random

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", nargs="+")
    p.add_argument(
        "--sample", type=int, default=40, help="episodes whose state records are scanned"
    )
    a = p.parse_args()
    metas = [
        m
        for m in (
            json.load(open(f))
            for s in a.src
            for f in sorted(glob.glob(f"{s}/episodes/*.meta.json"))
        )
        if not m.get("discard")
    ]
    n = len(metas)
    frames = sum(m["frames"] for m in metas)
    print(f"episodes {n}, frames {frames:,}, hours {frames / 17.5 / 3600:.1f}")
    for key, f in (
        ("map", lambda m: m["map"]),
        ("ego", lambda m: m["ego"]["name"]),
        ("n_bots", lambda m: len(m["bots"])),
    ):
        c = collections.Counter(f(m) for m in metas)
        print(key, dict(sorted(c.items(), key=lambda kv: str(kv[0]))))
    by = collections.defaultdict(list)
    for m in metas:
        by[m["ego"]["name"]].append(m)
    print(f"{'ego':28s} {'n':>4s} {'frags/10':>8s} {'deaths/10':>9s} {'atk':>5s} {'fwd':>5s}")
    for e, ms in sorted(by.items()):
        k = [10 / (x["frames"] / 17.5 / 60) for x in ms]
        print(
            f"{e:28s} {len(ms):4d} {np.mean([x['frags'] * kk for x, kk in zip(ms, k)]):8.2f} "
            f"{np.mean([x['deaths'] * kk for x, kk in zip(ms, k)]):9.2f} {np.mean([x['press_frac']['ATTACK'] for x in ms]):5.2f} "
            f"{np.mean([x['press_frac']['MOVE_FORWARD'] for x in ms]):5.2f}"
        )
    print(
        "tracker fixups/ep",
        np.mean([m["tracker_fixups"] for m in metas]),
        "ambiguous/ep",
        np.mean([m["tracker_ambiguous"] for m in metas]),
        "projectile overflow/ep",
        np.mean([m["projectile_overflow"] for m in metas]),
        "wall s/ep",
        np.mean([m["wall_s"] for m in metas]),
    )
    random.seed(0)
    acc = collections.Counter()
    nf = 0
    for m in random.sample(metas, min(a.sample, n)):
        src = next(s for s in a.src if glob.glob(f"{s}/episodes/{m['key']}.meta.json"))
        for line in gzip.open(f"{src}/episodes/{m['key']}.physics.jsonl.gz", "rt"):
            r = json.loads(line)
            nf += 1
            acc["ego_dead"] += r["ego"]["dead"]
            acc["players_present"] += sum(p["present"] for p in r["players"])
            acc["players_alive"] += sum(p["alive"] for p in r["players"])
            acc["projectiles"] += sum(p["present"] for p in r["projectiles"])
            acc["frames_with_projectile"] += any(p["present"] for p in r["projectiles"])
            acc["respawn_events"] += sum(p["just_respawned"] for p in r["players"])
            acc["damage_frames"] += r["ego"]["damage_taken"] > 0
    print(
        "per frame (sampled):", {k: round(v / max(1, nf), 4) for k, v in acc.items()}, "frames", nf
    )


if __name__ == "__main__":
    main()
