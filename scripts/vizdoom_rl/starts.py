"""Draw the tasks' start windows from vizdoom_v1's raw episodes (common.py for the tasks).

A start is dataset frame f0 of an episode: 39 context frames at the model's stride (f0 - 76, ...,
f0 - 2, f0; the last is the start state), the ego's keys pooled over each model step (OR over the
2 frames after each context frame, as the training loader does), and the H model steps the dataset
ego actually played after it (its keys and, for the held-out set, the frames). f0 is limited to
[78, 4080] (the first ~4 minutes of an episode) so that the real engine can be reset there by
replay in ~2 s; the ego is alive at f0 and through the context.

Train starts come from train-split episodes (idx >= 90), held-out starts from the 59 test-split
episodes (idx 0-59). Candidates are taken every 9 frames (~0.5 s), filtered by the task, then
subsampled uniformly per episode.

    run_engine.sh scripts/vizdoom_rl/starts.py --task nav --split test --per-episode 18 --out ...
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random

import common as C
import engine as E
import torch

F0_MAX = 4080
AVAIL = 612  # 35 s at 17.5 fps (items respawn 30 s after a pickup)


def episode_starts(key: str, task: str, per_episode: int, seed: int, keep_future: bool):
    meta = E.load_meta(key)
    recs = E.load_records(key)
    acts = E.load_actions(key)
    n = len(recs)
    rows = torch.tensor([C.record_to_row(r) for r in recs], dtype=torch.float32)
    keys = torch.tensor([E.keys_to_buttons(a) for a in acts], dtype=torch.float32)
    pooled = torch.maximum(keys[:-1], keys[1:])  # pooled[f] = keys after frames f and f+1
    H = C.HORIZON[task]
    geo = GEO
    map_id = C.MAPS.index(meta["map"])
    live = (rows[:, C.P_PRESENT] > 0.5) & (rows[:, C.P_ALIVE] > 0.5)  # (n, 9)
    ppos = rows[:, [c for k in range(9) for c in C.P_LOC[k][:2]]].view(n, 9, 2)

    def _touched(f0, spot):
        """A tracked live player within 40 units of `spot` in the last AVAIL frames."""
        a = max(0, f0 - AVAIL)
        near = (ppos[a : f0 + 1] - spot).norm(dim=-1) < 40
        return bool((near & live[a : f0 + 1]).any())

    cands = []
    lo = C.STRIDE * (C.N_CONTEXT - 1)
    hi = min(F0_MAX, n - C.STRIDE * H - 2)
    for f0 in range(lo, hi, 9):
        ctx = list(range(f0 - lo, f0 + 1, C.STRIDE))
        s = rows[ctx]
        if (s[:, C.EGO["dead"]] > 0.5).any() or not torch.isfinite(s).all():
            continue
        s0 = s[-1:]
        if task == "nav":
            pos, _ = C.ego_pose(s0)
            loc, kind, present = C.items(s0)
            d = (loc[0] - pos[0]).norm(dim=-1)
            best = None
            for k in range(8):
                if not present[0, k]:
                    continue
                kk = int(kind[0, k, :3].argmax()) if kind[0, k, :3].max() > 0.5 else None
                if kk is None or kk == 2:
                    continue
                if kk == 0 and s0[0, C.EGO["health"]] >= 100:
                    continue
                if kk == 1 and s0[0, C.EGO["armor"]] >= 100:
                    continue
                if C.NAV_D[0] <= d[k] <= C.NAV_D[1]:
                    spot = loc[0, k]
                    if _touched(f0, spot):
                        break  # the nearest eligible item may be hidden (picked recently): skip the start
                    best = (float(spot[0]), float(spot[1]), kk)
                    break  # items are sorted by distance: the nearest eligible one
            if best is None:
                continue
            target = best
        else:
            if s0[0, C.EGO["ammo"]] < 1:
                continue
            _, dist, _, _ = C.nearest_enemy(s0, geo, torch.tensor([map_id]))
            if not dist[0] <= C.COMBAT_D:
                continue
            target = (0.0, 0.0, -1)
        cands.append((f0, ctx, target))
    rng = random.Random(f"{seed}-{key}")
    if len(cands) > per_episode:
        cands = sorted(rng.sample(cands, per_episode))
    out = []
    for f0, ctx, target in cands:
        fut = [f0 + C.STRIDE * k for k in range(1, H + 1)]
        item = dict(
            key=key, idx=meta["idx"], f0=f0, map_id=map_id, target=target,
            context=rows[ctx], context_keys=pooled[ctx], future_keys=pooled[[f0] + fut[:-1]],
        )  # fmt: skip
        if keep_future:
            item["future"] = rows[fut]
        out.append(item)
    return out


GEO = None


def _init():
    global GEO
    torch.set_num_threads(1)
    GEO = C.MapGeometry()


def _job(args):
    return episode_starts(*args)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--task", choices=C.HORIZON, required=True)
    ap.add_argument("--split", choices=("train", "test"), required=True)
    ap.add_argument("--episodes", type=int, default=None, help="train: this many random episodes")
    ap.add_argument("--per-episode", type=int, required=True)
    ap.add_argument("--n", type=int, default=None, help="keep this many starts (random)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(E.EPISODES)]
    rows = [r for r in rows if not r["discard"]]
    if a.split == "test":
        eps = [r["key"] for r in rows if r["idx"] < 60]
    else:
        eps = sorted(r["key"] for r in rows if r["idx"] >= 90)
        random.Random(a.seed).shuffle(eps)
        eps = sorted(eps[: a.episodes])
    keep_future = a.split == "test"
    with mp.get_context("spawn").Pool(a.procs, initializer=_init) as pool:
        parts = pool.map(
            _job, [(k, a.task, a.per_episode, a.seed, keep_future) for k in eps], chunksize=1
        )
    items = [it for p in parts for it in p]
    if a.n is not None and len(items) > a.n:
        items = random.Random(a.seed).sample(items, a.n)
        items.sort(key=lambda it: (it["key"], it["f0"]))
    out = {
        "task": a.task, "split": a.split, "names": C.NAMES,
        "key": [it["key"] for it in items],
        "f0": torch.tensor([it["f0"] for it in items]),
        "map_id": torch.tensor([it["map_id"] for it in items]),
        "target": torch.tensor([it["target"] for it in items], dtype=torch.float32),
        "context": torch.stack([it["context"] for it in items]),
        "context_keys": torch.stack([it["context_keys"] for it in items]).to(torch.uint8),
        "future_keys": torch.stack([it["future_keys"] for it in items]).to(torch.uint8),
        "episodes": len(eps), "episodes_with_starts": sum(bool(p) for p in parts),
    }  # fmt: skip
    if keep_future:
        out["future"] = torch.stack([it["future"] for it in items])
    torch.save(out, a.out)
    print(
        f"{a.task}/{a.split}: {len(items)} starts from {out['episodes_with_starts']}/{len(eps)} episodes -> {a.out}"
    )


if __name__ == "__main__":
    main()
