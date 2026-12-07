"""Check the replay reset (engine.py) against the stored dataset.

check   per episode: (a) capture the warm-up buttons with the ego policy (cached); (b) a fresh
        engine replays warm-up + logged buttons step by step with the generator's slot tracker
        and record builder, every frame compared with the stored record (slot-tracked player
        positions, alive flags, the ego's HUD, the 8 nearest items); (c) the fast reset
        (Engine.goto, no state updates on the way) to a few frames, compared slot-free.
probe   game.save / game.load at a frame: the same engine after a save, and a fresh engine
        after a load, against the stored records (the snapshot path we do NOT use).

  run_engine.sh scripts/vizdoom_rl/replay.py check --keys vzd_1_000000 ... --out x.json
"""

from __future__ import annotations

import argparse
import json
import time

import engine as E
import numpy as np


def compare(a: dict, b: dict) -> dict:
    pe, slot_mismatch = 0.0, 0
    for pa, pb in zip(a["players"], b["players"]):
        if pa["present"] != pb["present"] or pa["alive"] != pb["alive"]:
            slot_mismatch += 1
            continue
        if pa["present"]:
            pe = max(pe, max(abs(pa["location"][c] - pb["location"][c]) for c in "xyz"))
    hud = [k for k in a["ego"] if a["ego"][k] != b["ego"][k]]
    ie = 0.0
    for ia, ib in zip(a["items"], b["items"]):
        if ia["present"] != ib["present"]:
            ie = float("inf")
        elif ia["present"]:
            ie = max(ie, max(abs(ia["location"][c] - ib["location"][c]) for c in "xyz"))
    pr = 0.0
    for qa, qb in zip(a["projectiles"], b["projectiles"]):
        if qa["present"] != qb["present"]:
            pr = float("inf")
        elif qa["present"]:
            pr = max(pr, max(abs(qa["location"][c] - qb["location"][c]) for c in "xyz"))
    return dict(player_err=pe, slot_mismatch=slot_mismatch, hud=hud, item_err=ie, proj_err=pr)


def free_err(s, rec) -> float:
    """Slot-free: max over live players of the distance to the nearest stored live player."""
    a = np.array([(p["x"], p["y"], p["z"]) for p in E.engine_players(s)])
    b = np.array(
        [[p["location"][c] for c in "xyz"] for p in rec["players"] if p["present"] and p["alive"]]
    )
    if len(a) < len(b):  # the record keeps dead slots' corpses out of `alive`; engine may lag
        return float("inf")
    d = np.abs(a[:, None] - b[None]).max(-1)
    return float(d.min(0).max())


def tracked_replay(key: str, tol: float = 1.0) -> dict:
    """(b): step-by-step replay with the generator's bookkeeping, all frames compared."""
    from ego.generate import EGO_COLOR, N_PROJ, PROJ, ProjectileSlots, bot_colors, build_record
    from ego.slot_tracker import SlotTracker

    meta, actions, recs = E.load_meta(key), E.load_actions(key), E.load_records(key)
    t0 = time.time()
    warm = E.get_warmup(key, meta)
    t_warm = time.time() - t0
    eng = E.Engine(key, meta, actions, warm, render_res="160x120")
    g = eng.game
    bots = [b["name"] for b in meta["bots"]]
    bc = bot_colors()
    colors = [EGO_COLOR] + [bc[b] for b in bots]
    tracker = SlotTracker(n_players=1 + len(bots))
    projs = ProjectileSlots(N_PROJ)
    names = eng.var_names
    info = {}
    prev_health, base_fd = None, None
    n_bad, worst, first_bad = 0, dict(player_err=0.0, item_err=0.0, proj_err=0.0), None
    hud_bad, slot_bad = 0, 0
    nw = len(warm)
    t1 = time.time()
    for step in range(nw + len(recs)):
        s = g.get_state()
        f = step - nw
        if s is not None:
            players = [
                (o.id, o.category, o.position_x, o.position_y, o.position_z, o.angle)
                for o in s.objects
                if o.category in ("Player", "Self")
            ]
            frags = [float(info.get(f"PLAYER{i}_FRAGCOUNT", 0)) for i in range(1, 2 + len(bots))]
            tr = tracker.update(s.tic, players, frags)
        if f >= 0:
            pr = projs.update([o for o in s.objects if o.name in PROJ])
            rec = build_record(
                step, s, info, tr, {o.id: o for o in s.objects}, colors, pr, prev_health,
                1 + len(bots), None,
            )  # fmt: skip
            if base_fd is None:
                base_fd = (rec["ego"]["frags"], rec["ego"]["deaths"])
            rec["ego"]["deaths"] -= base_fd[1]
            d = compare(rec, recs[f])
            for k in worst:
                worst[k] = max(worst[k], d[k])
            bad = bool(
                d["player_err"] > tol or d["slot_mismatch"] or d["hud"] or d["item_err"] > tol
            )
            hud_bad += bool(d["hud"])
            slot_bad += bool(d["slot_mismatch"])
            n_bad += bad
            if bad and first_bad is None:
                first_bad = dict(frame=f, **d)
        prev_health = float(info.get("HEALTH", 0)) if info else None
        b = warm[step] if f < 0 else E.keys_to_buttons(actions[f])
        g.set_action(b)
        g.advance_action(E.SKIP, True)
        st = g.get_state()
        info = dict(zip(names, st.game_variables)) if st is not None else info
    dt = time.time() - t1
    eng.close()
    return dict(
        key=key, map=meta["map"], ego=meta["ego"]["name"], n_bots=len(bots), frames=len(recs),
        warmup_steps=nw, warmup_capture_s=round(t_warm, 1), steps_per_s=round((nw + len(recs)) / dt),
        frames_bad=n_bad, frames_hud_mismatch=hud_bad, frames_slot_mismatch=slot_bad,
        max_err=worst, first_bad=first_bad,
    )  # fmt: skip


def fast_resets(key: str, frames: list[int]) -> list[dict]:
    """(c): Engine.goto(frame) in a fresh engine, slot-free position error and HUD at that frame."""
    recs = E.load_records(key)
    out = []
    for f in frames:
        if f >= len(recs):
            continue
        t0 = time.time()
        eng = E.Engine(key)
        t_init = time.time() - t0
        s = eng.goto(f)
        v = eng.variables()
        r = recs[f]["ego"]
        hud_ok = (
            v["HEALTH"] == r["health"]
            and v["ARMOR"] == r["armor"]
            and v["SELECTED_WEAPON_AMMO"] == r["ammo"]
        )
        out.append(
            dict(
                frame=f,
                err=free_err(s, recs[f]),
                hud_ok=bool(hud_ok),
                init_s=round(t_init, 2),
                reset_s=round(time.time() - t0, 2),
            )  # fmt: skip
        )
        eng.close()
    return out


def probe_save(key: str, frame: int, cont: int, tmpdir: str) -> dict:
    recs = E.load_records(key)
    eng = E.Engine(key)
    eng.goto(frame)
    path = f"{tmpdir}/{key}_{frame}.zds"
    eng.game.save(path)
    same = []
    for k in range(cont):
        s = eng.step(E.keys_to_buttons(eng.actions[frame + k]))
        same.append(free_err(s, recs[frame + k + 1]))
    eng.close()
    eng2 = E.Engine(key)
    eng2.goto(0)
    eng2.game.load(path)
    eng2.game.set_action([0.0] * 11)
    s = eng2.game.get_state()
    n_players = sum(1 for o in s.objects if o.category in ("Player", "Self"))
    loaded = []
    for k in range(cont):
        s = eng2.step(E.keys_to_buttons(eng2.actions[frame + k]))
        loaded.append(free_err(s, recs[frame + k + 1]))
    v = eng2.variables()
    eng2.close()
    n_rec = sum(p["present"] for p in recs[frame]["players"])
    return dict(
        key=key, frame=frame, after_save_same_engine=same[:10], after_load_fresh_engine=loaded[:10],
        players_after_load=n_players, players_in_record=n_rec,
        ammo_after_load=v["SELECTED_WEAPON_AMMO"], ammo_in_record=recs[frame + cont]["ego"]["ammo"],
    )  # fmt: skip


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--keys", nargs="+", required=True)
    c.add_argument("--fast-frames", type=int, nargs="+", default=[0, 1000, 5000, 10000])
    c.add_argument("--out", default=None)
    p = sub.add_parser("probe")
    p.add_argument("--key", required=True)
    p.add_argument("--frame", type=int, default=300)
    p.add_argument("--cont", type=int, default=20)
    p.add_argument("--tmpdir", required=True)
    p.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "probe":
        r = probe_save(a.key, a.frame, a.cont, a.tmpdir)
        print(json.dumps(r))
        if a.out:
            json.dump(r, open(a.out, "w"), indent=1)
        return
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(min(len(a.keys), 32)) as pool:
        tr = pool.map(tracked_replay, a.keys)
        fr = pool.starmap(fast_resets, [(k, a.fast_frames) for k in a.keys])
    res = []
    for t, f in zip(tr, fr):
        t["fast_resets"] = f
        print(json.dumps(t), flush=True)
        res.append(t)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
