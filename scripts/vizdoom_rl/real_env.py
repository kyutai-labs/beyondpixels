"""The real environment: ViZDoom itself, reset to a start by replay (engine.py), played by a policy
on CPU worker processes (one engine each, built-in bots, no ports).

An episode: a fresh engine of the start's dataset episode, replayed to frame f0 (the start state;
its live players are checked against the stored start, slot-free), then H policy steps, each
holding the chosen keys for 4 tics (one model step). The state the policy and the task see is the
model-layout vector built from the engine (players after the ego in object-id order), so the
observation, reward and success are computed by the same common.py code as in imagination. The
engine also reports what the state cannot: damage dealt (DAMAGECOUNT), hits (HITCOUNT), frags
(FRAGCOUNT), and, for nav, whether the target object itself was picked up (its object id gone).

`run(jobs)` maps episodes over a process pool; a job is (start index, policy spec, sampling seed,
record). Policy specs: "random", "scripted", "keys" (the dataset ego's logged pooled keys), or a
path to a saved policy state_dict (loaded once per worker per path).
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time

import common as C
import engine as E
import numpy as np
import torch

from training.hub import resolve_path

_W: dict = {}


def light_starts(st: dict) -> dict:
    """What the workers need of a start set (no context windows)."""
    return {
        "task": st["task"], "key": st["key"], "f0": st["f0"], "map_id": st["map_id"],
        "target": st["target"], "s0": st["context"][:, -1].clone(),
        "future_keys": st["future_keys"],
    }  # fmt: skip


def _init(starts: dict, task: str):
    torch.set_num_threads(1)
    _W.update(
        starts=starts, task=task, geo=C.MapGeometry(), policies={}, meta={}, actions={}, warm={}
    )


def _policy(spec: str):
    pol = _W["policies"].get(spec)
    if pol is None:
        pol = C.Policy()
        pol.load_state_dict(torch.load(resolve_path(spec), map_location="cpu", weights_only=True))
        pol.eval()
        _W["policies"] = {spec: pol}  # one at a time: specs change per training iteration
    return pol


def engine_record(eng: E.Engine, s, var: dict, prev_health, deaths0) -> dict:
    """The dataset record of the engine's current state, slot-free (generate.build_record's
    fields; projectiles left empty: nothing here reads them)."""
    from ego.generate import N_ITEMS, N_PLAYERS, N_PROJ, empty_player

    players = []
    ps = E.engine_players(s)  # the ego first
    # games can hold more than 9 players; like the dataset's 9 slots, keep the ego and 8 others
    # (here: the 8 nearest to the ego, so the observation's nearest enemies are always present)
    ex0, ey0 = ps[0]["x"], ps[0]["y"]
    ps = ps[:1] + sorted(ps[1:], key=lambda p: (p["x"] - ex0) ** 2 + (p["y"] - ey0) ** 2)
    for p in ps[:N_PLAYERS]:
        q = empty_player()
        alive = not (p["ego"] and var.get("DEAD", 0))
        q.update(
            present=True, alive=alive,
            location={"x": p["x"], "y": p["y"], "z": p["z"]},
            velocity={"x": p["vx"], "y": p["vy"], "z": p["vz"]} if alive else {"x": 0.0, "y": 0.0, "z": 0.0},
            yaw={"c": p["c"], "s": p["s"]},
        )  # fmt: skip
        players.append(q)
    while len(players) < N_PLAYERS:
        players.append(empty_player())
    ex, ey = players[0]["location"]["x"], players[0]["location"]["y"]
    its = E.engine_items(s, ex, ey)
    items = []
    for i in range(N_ITEMS):
        d = dict(present=False, health=False, armor=False, ammo=False, weapon=False, powerup=False,
                 location={"x": 0.0, "y": 0.0, "z": 0.0})  # fmt: skip
        if i < len(its):
            _, cat, _, x, y, z, _ = its[i]
            d.update(present=True, location={"x": x, "y": y, "z": z})
            d[cat] = True
        items.append(d)
    proj = dict(present=False, rocket=False, plasma=False, bfg=False,
                location={"x": 0.0, "y": 0.0, "z": 0.0}, velocity={"x": 0.0, "y": 0.0, "z": 0.0})  # fmt: skip
    h = float(var.get("HEALTH", 0))
    ego = dict(
        health=max(h, 0.0) if var.get("DEAD", 0) else h, armor=float(var.get("ARMOR", 0)),
        ammo=float(var.get("SELECTED_WEAPON_AMMO", 0)), frags=float(var.get("FRAGCOUNT", 0)),
        deaths=float(var.get("DEATHCOUNT", 0)) - deaths0, attack_ready=bool(var.get("ATTACK_READY", 0)),
        dead=bool(var.get("DEAD", 0)),
        damage_taken=max(0.0, prev_health - h) if prev_health is not None else 0.0,
    )  # fmt: skip
    w = int(var.get("SELECTED_WEAPON", 0))
    for k in range(1, 8):
        ego[f"weapon_{k}"] = w == k
    return dict(game={"n_players": sum(p["present"] for p in players)}, ego=ego, players=players,
                projectiles=[dict(proj) for _ in range(N_PROJ)], items=items)  # fmt: skip


def _row(eng, s, prev_health, deaths0):
    var = dict(zip(eng.var_names, s.game_variables))
    rec = engine_record(eng, s, var, prev_health, deaths0)
    return torch.tensor([C.record_to_row(rec)], dtype=torch.float32), var


def _start_error(s, s0) -> float:
    """Slot-free: max over the stored start's live players of the distance to the nearest live
    player object in the engine (all of them, not only the 9 kept in the state)."""
    a = torch.tensor([(p["x"], p["y"], p["z"]) for p in E.engine_players(s)])
    b = [s0[C.P_LOC[k]] for k in range(9) if s0[C.P_PRESENT[k]] > 0.5 and s0[C.P_ALIVE[k]] > 0.5]
    if not b:
        return 0.0
    b = torch.stack(b)
    if len(a) < len(b):
        return float("inf")
    return float((a[:, None] - b[None]).abs().amax(-1).amin(0).max())


def play(job) -> dict:
    i, spec, seed, record = job
    st = _W["starts"]
    task_name = _W["task"]
    key, f0 = st["key"][i], int(st["f0"][i])
    if key not in _W["meta"]:
        _W["meta"] = {key: E.load_meta(key)}
        _W["actions"] = {key: E.load_actions(key)}
        _W["warm"] = {key: E.get_warmup(key, _W["meta"][key])}
    t0 = time.time()
    eng = E.Engine(key, _W["meta"][key], _W["actions"][key], _W["warm"][key])
    s = eng.goto(f0)
    t_reset = time.time() - t0
    row, var = _row(eng, s, None, 0.0)
    deaths0 = float(var.get("DEATHCOUNT", 0))
    row, var = _row(eng, s, None, deaths0)
    reset_err = _start_error(s, st["s0"][i])
    map_id = st["map_id"][i : i + 1]
    task = C.Task(task_name, _W["geo"])
    target = st["target"][i : i + 1]
    task.reset(row, map_id, target)
    v0 = {k: float(var.get(k, 0)) for k in ("DAMAGECOUNT", "HITCOUNT", "FRAGCOUNT")}
    target_id = None
    if task_name == "nav":
        tx, ty = float(target[0, 0]), float(target[0, 1])
        for o in s.objects:
            if (
                abs(o.position_x - tx) < 1.0
                and abs(o.position_y - ty) < 1.0
                and o.category not in ("Player", "Self")
            ):
                target_id = o.id
                break
    gen = torch.Generator().manual_seed(int(seed))
    pol = _policy(spec) if spec not in ("random", "scripted", "keys") else None
    buf = {k: [] for k in ("obs", "act", "logp", "val", "rew", "done")}
    ret, picked, prev_h = 0.0, False, float(var.get("HEALTH", 0))
    acts, traj = [], [row[0].clone()]
    for t in range(task.H):
        obs = C.observe(row, task, t)
        if spec == "random":
            a = torch.randint(0, C.N_ACTIONS, (1,), generator=gen)
            buttons = C.ACTION_TABLE[a[0]].tolist()
        elif spec == "scripted":
            a = C.scripted(row, task, t)
            buttons = C.ACTION_TABLE[a[0]].tolist()
        elif spec == "keys":
            a = torch.zeros(1, dtype=torch.long)
            buttons = st["future_keys"][i, t].float().tolist()
        else:
            with torch.no_grad():
                logits = pol.pi(obs)
                a = C.sample(logits, gen)
                if record:
                    buf["logp"].append(float(torch.log_softmax(logits, -1)[0, a[0]]))
                    buf["val"].append(float(pol.value(obs)[0]))
            buttons = C.ACTION_TABLE[a[0]].tolist()
        s = eng.step(buttons, C.TICS)
        if s is None:  # episode end of the underlying 10-min game (never within our windows)
            break
        row, var = _row(eng, s, prev_h, deaths0)
        prev_h = float(var.get("HEALTH", 0))
        r, done = task.step(row, a)
        if target_id is not None and not picked:
            picked = all(o.id != target_id for o in s.objects)
        if record:
            buf["obs"].append(obs[0])
            buf["act"].append(int(a[0]))
            buf["rew"].append(float(r[0]))
            buf["done"].append(bool(done[0]) or t == task.H - 1)
        acts.append(int(a[0]))
        traj.append(row[0].clone())
        ret += float(r[0])
        if not task.alive[0]:
            break
    eng.close()
    out = dict(
        i=i, key=key, f0=f0, success=bool(task.success[0]), died=bool(task.died[0]), ret=ret,
        reached=bool(task.reached[0]),
        steps=len(acts), reset_err=reset_err, reset_s=round(t_reset, 3),
        damage=float(var.get("DAMAGECOUNT", 0)) - v0["DAMAGECOUNT"],
        hits=float(var.get("HITCOUNT", 0)) - v0["HITCOUNT"],
        frags=float(var.get("FRAGCOUNT", 0)) - v0["FRAGCOUNT"],
        target_found=target_id is not None, picked=picked, actions=acts,
    )  # fmt: skip
    if record:
        out["buf"] = {
            "obs": torch.stack(buf["obs"]), "act": torch.tensor(buf["act"]),
            "logp": torch.tensor(buf["logp"]), "val": torch.tensor(buf["val"]),
            "rew": torch.tensor(buf["rew"]), "done": torch.tensor(buf["done"]),
        }  # fmt: skip
    if os.environ.get("VZRL_KEEP_TRAJ"):
        out["traj"] = torch.stack(traj)
    return out


class RealPool:
    def __init__(self, starts: dict, task: str, procs: int):
        self.pool = mp.get_context("spawn").Pool(
            procs, initializer=_init, initargs=(light_starts(starts), task)
        )

    def run(self, jobs, chunksize: int = 1):
        # episodes of one dataset episode go to the same worker when consecutive (meta cache)
        return list(self.pool.imap(play, jobs, chunksize=chunksize))

    def close(self):
        self.pool.close()
        self.pool.join()


def summarize(res: list[dict]) -> dict:
    f = lambda k: float(np.mean([r[k] for r in res]))  # noqa: E731
    out = {
        "real/success": f("success"), "real/return": f("ret"), "real/died": f("died"),
        "real/damage_rate": float(np.mean([r["damage"] > 0 for r in res])),
        "real/frag_rate": float(np.mean([r["frags"] > 0 for r in res])),
        "real/picked": f("picked"), "real/reached": f("reached"), "reset_err_max": max(r["reset_err"] for r in res),
        "reset_err_gt1": float(np.mean([r["reset_err"] > 1.0 for r in res])),
        "reset_s": f("reset_s"), "n": len(res),
    }  # fmt: skip
    return out
