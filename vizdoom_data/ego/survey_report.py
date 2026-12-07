"""Summarise ego_survey results.jsonl: per agent, mean over maps/seeds. DEATHCOUNT reads 1 right after
the env's reset, so deaths are reported minus that offset."""

import collections
import json
import sys

import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1]) if '"error"' not in l]  # noqa: E741
by = collections.defaultdict(list)
for r in rows:
    by[r["agent"]].append(r)
print(
    f"{'agent':24s} {'n':>3s} {'frags':>6s} {'deaths':>6s} {'suic':>5s} {'hits':>6s} {'speed':>6s} {'still':>5s} {'turn':>6s} {'cells':>6s} {'atk':>5s} {'fwd':>5s} {'strf':>5s} {'spd':>5s} {'use':>5s} {'wsw/m':>5s} {'w>=3':>5s}"
)


def key(a):
    run, _, m = a.partition("@m")
    return (run, int(m) if m else -1)


for a in sorted(by, key=key):
    v = by[a]
    m = lambda f: np.mean([f(x) for x in v])
    pf = lambda b: m(lambda x: x["press_frac"][b])
    print(
        f"{a:24s} {len(v):3d} {m(lambda x: x['frags_per10']):6.2f} {m(lambda x: x['deaths_per10'] - 10 / x['minutes']):6.2f} "
        f"{m(lambda x: x['suicides']):5.2f} {m(lambda x: x['hits']):6.1f} {m(lambda x: x['speed']):6.1f} {m(lambda x: x['still_frac']):5.2f} "
        f"{m(lambda x: x['turn_deg_s']):6.1f} {m(lambda x: x['cells_per_life']):6.1f} {pf('ATTACK'):5.2f} {pf('MOVE_FORWARD'):5.2f} "
        f"{pf('MOVE_LEFT') + pf('MOVE_RIGHT'):5.2f} {pf('SPEED'):5.2f} {pf('USE'):5.2f} {m(lambda x: x['weapon_switches_per_min']):5.1f} "
        f"{m(lambda x: sum(f for w, f in x['weapon_frac'].items() if int(w) >= 3)):5.2f}"
    )
