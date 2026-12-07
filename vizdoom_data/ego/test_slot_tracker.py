"""Evaluate SlotTracker.

1. On the old feasibility samples (samples/*_states.jsonl, no ground truth): invariants only.
2. On fresh recordings from ego/record_slots.py, against ground truth names from the ZDoom console log:
   - link error rate: a respawn link (old id -> new id put in the same slot) is wrong if the two ids
     belong to different players;
   - identity error rate: fraction of labelled ids whose player differs from the slot's owner (the player of
     the slot's first labelled id); a wrong link that is never repaired keeps counting here.

  .venv/bin/python -m ego.test_slot_tracker --gt DIR [--no_frags]
"""

import argparse
import collections
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import vizdoom as vzd  # noqa: E402

from ego.slot_tracker import SlotTracker  # noqa: E402

BOTNAMES = re.findall(
    r"name\s+(\S+)", open(os.path.join(os.path.dirname(vzd.__file__), "bots.cfg")).read()
)
NAMES = sorted(set(BOTNAMES) | {"Ego"}, key=len, reverse=True)


def line_name(l):  # noqa: E741
    for n in NAMES:
        if l.startswith(n + " ") or l.startswith(n + "'"):
            return n
    return None


def check_invariants(path):
    R = [json.loads(l) for l in open(path)]  # noqa: E741
    m = re.search(r"_(\d+)bots", path)
    tr = SlotTracker(n_players=int(m.group(1)) + 1 if m else None)
    bad = 0
    resp = 0
    for r in R:
        pl = [(o[0], o[2], o[3], o[4], o[5], o[9]) for o in r["objs"] if o[2] in ("Player", "Self")]
        out = tr.update(r["tic"], pl)
        ids = [s["obj_id"] for s in out if s["alive"]]
        bad += len(ids) != len(set(ids)) or sum(s["alive"] for s in out) != len(pl)
        resp += sum(s["just_respawned"] for s in out)
    return dict(
        file=os.path.basename(path),
        frames=len(R),
        slots=len(tr.slots),
        new_id_events=resp,
        ambiguous=tr.n_ambiguous,
        invariant_violations=bad,
    )


def ground_truth(R, win=0):
    """id -> name, from join lines and obituaries matched to new / vanished ids within +-win steps."""
    joins, deaths, news, gones = [], [], [], []
    prev = set()
    for t, r in enumerate(R):
        ids = {p[0] for p in r["players"] if p[1] == "Player"}
        news += [(t, i) for i in ids - prev]
        gones += [(t, i) for i in prev - ids]
        prev = ids
        for l in r["console"]:  # noqa: E741
            n = line_name(l)
            if n is None or n == "Ego":
                continue
            (joins if "joined the game" in l else deaths).append((t, n))
    gt = {}
    amb = 0
    for evs, objs in ((joins, news), (deaths, gones)):
        used = set()
        for t, n in evs:
            cand = [(tt, i) for tt, i in objs if abs(tt - t) <= win and (tt, i) not in used]
            others = [e for e in evs if abs(e[0] - t) <= win and e != (t, n)]
            if len(cand) == 1 and not others:
                used.add(cand[0])
                gt[cand[0][1]] = n
            else:
                amb += 1
    return gt, amb


def eval_file(path, use_frags=True):
    lines = open(path).read().splitlines()
    meta = json.loads(lines[0])
    R = [json.loads(l) for l in lines[1:]]  # noqa: E741
    gt, amb = ground_truth(R)
    tr = SlotTracker(n_players=meta["bots"] + 1)
    seq = collections.defaultdict(list)  # slot -> ids in order
    for r in R:
        out = tr.update(
            r["tic"], [tuple(p) for p in r["players"]], r["frags"] if use_frags else None
        )
        for s in out:
            if s["obj_id"] is not None and (
                not seq[s["slot"]] or seq[s["slot"]][-1] != s["obj_id"]
            ):
                seq[s["slot"]].append(s["obj_id"])
    links = wrong = 0
    ids_lab = ids_wrong = 0
    for k, ids in seq.items():
        if k == 0:
            continue
        lab = [n for n in (gt.get(i) for i in ids) if n]
        owner = lab[0] if lab else None
        # consecutive *labelled* ids of a slot (unlabelled ids in between are skipped, so a wrong link hidden
        # behind an unlabelled id still counts)
        for a, b in zip(lab, lab[1:]):
            links += 1
            wrong += a != b
        for n in lab:
            ids_lab += 1
            ids_wrong += n != owner
    # respawn links where neither end is labelled are not counted
    n_resp = sum(max(0, len(v) - 1) for k, v in seq.items() if k)
    return dict(
        file=os.path.basename(path),
        bots=meta["bots"],
        respawns=n_resp,
        links_checked=links,
        link_errors=wrong,
        ids_labelled=ids_lab,
        id_errors=ids_wrong,
        gt_ambiguous_events=amb,
        tracker_ambiguous=tr.n_ambiguous,
        fixups=tr.fixups,
        slots=len(tr.slots),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gt")
    p.add_argument("--no_frags", action="store_true")
    p.add_argument("--samples", default=os.path.join(ROOT, "samples"))
    a = p.parse_args()
    for f in sorted(glob.glob(os.path.join(a.samples, "*_states.jsonl"))):
        print("SAMPLE", json.dumps(check_invariants(f)))
    if a.gt:
        tot = collections.Counter()
        for f in sorted(glob.glob(os.path.join(a.gt, "slots_*.jsonl"))):
            r = eval_file(f, not a.no_frags)
            print("GT", json.dumps(r))
            for k in (
                "respawns",
                "links_checked",
                "link_errors",
                "ids_labelled",
                "id_errors",
                "fixups",
                "tracker_ambiguous",
                "gt_ambiguous_events",
            ):
                tot[k] += r[k]
        tot["link_error_rate"] = round(tot["link_errors"] / max(1, tot["links_checked"]), 4)
        tot["id_error_rate"] = round(tot["id_errors"] / max(1, tot["ids_labelled"]), 4)
        print("TOTAL", json.dumps(tot))


if __name__ == "__main__":
    main()
