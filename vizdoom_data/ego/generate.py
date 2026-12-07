"""Paired ViZDoom deathmatch data: per-episode video + per-step state (fixed slots) + executed actions.

One episode = a random curated Freedoom2 map, 4-8 engine bots (random bots.cfg presets, i.e. random
skill), an ego drawn from the ego mix (ego/ego_mix.json), 10 minutes at 17.5 fps (frameskip 2 of the
35 tics/s engine), 320x240 RGB with the HUD on. Everything about an episode follows from its index and
the generation seed, so any episode can be regenerated bit for bit (same vizdoom build).

Per episode, written to <out>/episodes/<key>.{mp4,jsonl,physics.jsonl.gz,meta.json} (meta last, so a
present meta.json means the episode is complete):

  <key>.mp4                 h264 yuv420p crf 20, 17.5 fps (35/2), GOP 35, 320x240
  <key>.jsonl               one line per frame, {"keys": [button names held over the next 2 tics]}:
                            the EXECUTED button vector (game.get_last_action()), not the policy's index
  <key>.physics.jsonl.gz    one line per frame, the state record (schema below), frame t = the state the
                            screen of frame t shows; action t is applied after frame t
  <key>.meta.json           episode metadata (map, bots and their skills, ego spec, seeds, counts, stats)

and once per map <out>/maps/<map>.json: static geometry (blocking/two-sided lines, sector heights at t=0).

State record (fixed slots, padded with present=0 entries, every value a number or bool):
  game:        time (s), n_players
  ego:         health, armor, ammo (selected weapon), frags, deaths, weapon_1..weapon_7 (one-hot,
               Doom weapon slots), attack_ready, damage_taken (health lost this step), dead
  players[9]:  slot 0 = ego, slots 1..8 = bots in join order (slot_tracker: persistent across respawns)
               present, alive, just_respawned, location{x,y,z}, velocity{x,y,z} (units/tic),
               yaw{c,s} (cos/sin of the view angle), color{r,g,b} (0-1, the bot's bots.cfg colour)
               a dead slot keeps its death position (where the corpse lies), zero velocity
  projectiles[12]: present, rocket, plasma, bfg, location{x,y,z}, velocity{x,y,z}; a projectile keeps
               its slot while it lives (lowest free slot on spawn; overflow is dropped and counted)
  items[8]:    the 8 pickups nearest to the ego: present, health, armor, ammo, weapon, powerup,
               location{x,y,z}, sorted by distance
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FPS_NUM, FPS_DEN = 35, 2
N_PLAYERS, N_PROJ, N_ITEMS = 9, 12, 8
BUTTONS = [
    "MOVE_FORWARD",
    "MOVE_BACKWARD",
    "MOVE_RIGHT",
    "MOVE_LEFT",
    "TURN_LEFT",
    "TURN_RIGHT",
    "ATTACK",
    "SPEED",
    "USE",
    "SELECT_NEXT_WEAPON",
    "SELECT_PREV_WEAPON",
]
PROJ = {"Rocket": "rocket", "PlasmaBall": "plasma", "BFGBall": "bfg"}
ITEM_CATS = {
    "Health": "health",
    "Armor": "armor",
    "Ammo": "ammo",
    "Weapon": "weapon",
    "Powerup": "powerup",
}
# Doom item class names -> category, for builds whose objects carry no useful category
ITEM_NAMES = {
    "health": {"Stimpack", "Medikit", "HealthBonus", "Soulsphere", "Megasphere"},
    "armor": {"GreenArmor", "BlueArmor", "ArmorBonus"},
    "ammo": {
        "Clip",
        "ClipBox",
        "Shell",
        "ShellBox",
        "RocketAmmo",
        "RocketBox",
        "Cell",
        "CellPack",
        "Backpack",
    },
    "weapon": {
        "Shotgun",
        "SuperShotgun",
        "Chaingun",
        "RocketLauncher",
        "PlasmaRifle",
        "BFG9000",
        "Chainsaw",
    },
    "powerup": {"InvulnerabilitySphere", "BlurSphere", "RadSuit", "Infrared", "Berserk", "Allmap"},
}
NAME2CAT = {n: c for c, ns in ITEM_NAMES.items() for n in ns}


def ffmpeg_exe():
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


class VideoWriter:
    def __init__(self, path, w=320, h=240, crf=17):
        self.p = subprocess.Popen(
            [
                ffmpeg_exe(),
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{w}x{h}",
                "-r",
                f"{FPS_NUM}/{FPS_DEN}",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                str(crf),
                "-g",
                "35",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "1",
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                path,
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, rgb):
        self.p.stdin.write(np.ascontiguousarray(rgb).tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError("ffmpeg failed")


def hex_color(s):
    s = s.replace(" ", "")
    return [int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]


def bot_colors():
    import re

    from ego.episode_env import BOTS_CFG

    out = {}
    for block in re.findall(r"\{([^}]*)\}", open(BOTS_CFG).read()):
        kv = dict(re.findall(r"^\s*(\w+)\s+(.+?)\s*$", block, re.MULTILINE))
        out[kv["name"]] = hex_color(kv["color"].strip('"'))
    return out


EGO_COLOR = [0.0, 1.0, 0.0]  # colorset 0 (green marine)


STORM_WINDOW, STORM_RESPAWNS = 350, 40  # 20 s
MIN_FRAMES = 1050  # an episode cut by the storm guard below 1 min is discarded (meta "discard")


def truncate_episode(tmp, n, crf):
    """Keep the first n frames of an episode's parts (re-encodes the video). Returns n."""
    if n < MIN_FRAMES:  # discarded anyway: just empty the parts
        for p in tmp.values():
            open(p, "wb").close()
        return 0
    for ext in (".jsonl",):
        lines = open(tmp[ext]).readlines()[:n]
        open(tmp[ext], "w").writelines(lines)
    with gzip.open(tmp[".physics.jsonl.gz"], "rt") as f:
        lines = f.readlines()[:n]
    with gzip.open(tmp[".physics.jsonl.gz"], "wt", compresslevel=6) as f:
        f.writelines(lines)
    src = tmp[".mp4"]
    dst = src + ".cut"
    subprocess.run(
        [
            ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-i",
            src,
            "-frames:v",
            str(n),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            str(crf),
            "-g",
            "35",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            "-movflags",
            "+faststart",
            "-f",
            "mp4",
            dst,
        ],
        check=True,
    )
    os.replace(dst, src)
    return n


def map_geometry(state):
    lines, sectors = [], []
    for sec in state.sectors:
        sectors.append(
            dict(id=sec.id, floor=round(sec.floor_height, 2), ceiling=round(sec.ceiling_height, 2))
        )
        for l in sec.lines:  # noqa: E741
            lines.append(
                [
                    round(l.x1, 2),
                    round(l.y1, 2),
                    round(l.x2, 2),
                    round(l.y2, 2),
                    int(l.is_blocking),
                    sec.id,
                ]
            )
    xs = [v for l in lines for v in (l[0], l[2])]  # noqa: E741
    ys = [v for l in lines for v in (l[1], l[3])]  # noqa: E741
    return dict(bounds=[min(xs), min(ys), max(xs), max(ys)], lines=lines, sectors=sectors)


def _xyz(x, y, z, nd=2):
    return {"x": round(float(x), nd), "y": round(float(y), nd), "z": round(float(z), nd)}


class ProjectileSlots:
    def __init__(self, n):
        self.n = n
        self.by_id = {}
        self.overflow = 0

    def update(self, objs):
        cur = {o.id: o for o in objs}
        for oid in list(self.by_id):
            if oid not in cur:
                del self.by_id[oid]
        free = sorted(set(range(self.n)) - set(self.by_id.values()))
        over = False
        for oid in sorted(cur):
            if oid not in self.by_id:
                if free:
                    self.by_id[oid] = free.pop(0)
                else:
                    over = True
        self.overflow += over  # frames with at least one projectile left out
        out = [None] * self.n
        for oid, k in self.by_id.items():
            out[k] = cur[oid]
        return out


def empty_player():
    return dict(
        present=False,
        alive=False,
        just_respawned=False,
        location=_xyz(0, 0, 0),
        velocity=_xyz(0, 0, 0),
        yaw={"c": 0.0, "s": 0.0},
        color={"r": 0.0, "g": 0.0, "b": 0.0},
    )


def build_record(
    t, s, info, tracker_out, obj_by_id, colors, proj, prev_health, n_players, n_bots_joined
):
    gvs = info
    ego = dict(
        health=float(gvs.get("HEALTH", 0)),
        armor=float(gvs.get("ARMOR", 0)),
        ammo=float(gvs.get("SELECTED_WEAPON_AMMO", 0)),
        frags=float(gvs.get("FRAGCOUNT", 0)),
        deaths=float(gvs.get("DEATHCOUNT", 0)),
        attack_ready=bool(gvs.get("ATTACK_READY", 0)),
        dead=bool(gvs.get("DEAD", 0)),
        damage_taken=float(max(0.0, prev_health - float(gvs.get("HEALTH", 0))))
        if prev_health is not None
        else 0.0,
    )
    w = int(gvs.get("SELECTED_WEAPON", 0))
    for k in range(1, 8):
        ego[f"weapon_{k}"] = w == k
    players = []
    for k in range(N_PLAYERS):
        p = empty_player()
        if k < len(tracker_out) and tracker_out[k]["x"] is not None:
            tk = tracker_out[k]
            o = obj_by_id.get(tk["obj_id"]) if tk["alive"] else None
            a = math.radians(tk["angle"] or 0.0)
            # the ego's object ("Self") outlives its death: its liveness is the DEAD game variable
            alive = bool(tk["alive"]) and not (k == 0 and gvs.get("DEAD", 0))
            p.update(
                present=True,
                alive=alive,
                just_respawned=bool(tk["just_respawned"]),
                location=_xyz(tk["x"], tk["y"], tk["z"]),
                velocity=_xyz(o.velocity_x, o.velocity_y, o.velocity_z, 3)
                if (o is not None and alive)
                else _xyz(0, 0, 0),
                yaw={"c": round(math.cos(a), 4), "s": round(math.sin(a), 4)},
            )
            c = colors[k] if k < len(colors) else [0.0, 0.0, 0.0]
            p["color"] = {"r": round(c[0], 3), "g": round(c[1], 3), "b": round(c[2], 3)}
        players.append(p)
    projectiles = []
    for o in proj:
        if o is None:
            projectiles.append(
                dict(
                    present=False,
                    rocket=False,
                    plasma=False,
                    bfg=False,
                    location=_xyz(0, 0, 0),
                    velocity=_xyz(0, 0, 0),
                )
            )
        else:
            kind = PROJ[o.name]
            projectiles.append(
                dict(
                    present=True,
                    rocket=kind == "rocket",
                    plasma=kind == "plasma",
                    bfg=kind == "bfg",
                    location=_xyz(o.position_x, o.position_y, o.position_z),
                    velocity=_xyz(o.velocity_x, o.velocity_y, o.velocity_z, 3),
                )
            )
    ex, ey = (players[0]["location"]["x"], players[0]["location"]["y"])
    its = []
    for o in s.objects:
        cat = NAME2CAT.get(o.name) or ITEM_CATS.get(o.category)
        if cat:
            its.append(((o.position_x - ex) ** 2 + (o.position_y - ey) ** 2, cat, o))
    its.sort(key=lambda z: z[0])
    items = []
    for i in range(N_ITEMS):
        d = dict(
            present=False,
            health=False,
            armor=False,
            ammo=False,
            weapon=False,
            powerup=False,
            location=_xyz(0, 0, 0),
        )
        if i < len(its):
            _, cat, o = its[i]
            d.update(present=True, location=_xyz(o.position_x, o.position_y, o.position_z))
            d[cat] = True
        items.append(d)
    return dict(
        game=dict(time=round(t / 17.5, 4), n_players=n_players),
        ego=ego,
        players=players,
        projectiles=projectiles,
        items=items,
    )


def episode_plan(idx, gen_seed, mix, maps):
    """Everything random about episode idx, from (gen_seed, idx) only."""
    from ego.episode_env import pick_bots

    r = np.random.default_rng([gen_seed, idx])
    map_ = maps[int(r.integers(len(maps)))]
    nb = int(r.integers(4, 9))
    bots = pick_bots(r, nb)
    w = np.array([e["weight"] for e in mix], dtype=float)
    ego = mix[int(r.choice(len(mix), p=w / w.sum()))]
    return dict(idx=idx, map=map_, bots=bots, ego=ego, seed=int(r.integers(2**31 - 1)))


def run_episode(plan, out, minutes, gen_seed, crf, warmup_s=5.0):
    import torch

    torch.set_num_threads(1)
    from ego.agents import make_agent
    from ego.episode_env import bot_presets, make_episode_env
    from ego.slot_tracker import SlotTracker

    key = f"vzd_{gen_seed}_{plan['idx']:06d}"
    ep_dir = os.path.join(out, "episodes")
    if os.path.exists(os.path.join(ep_dir, key + ".meta.json")):
        return dict(key=key, skipped=True)
    t0 = time.time()
    spec = plan["ego"]
    agent = make_agent(spec, plan["seed"])
    cfg = getattr(agent, "cfg", None) or getattr(getattr(agent, "inner", None), "cfg", None)
    env = make_episode_env(
        plan["map"],
        plan["bots"],
        plan["seed"],
        minutes,
        render_res="320x240",
        objects=True,
        cfg=cfg,
    )
    if hasattr(agent, "bind"):
        agent.bind(env)
    obs, info = env.reset(seed=plan["seed"])
    agent.reset()
    game = env.unwrapped.game
    assert game.get_screen_width() == 320 and game.get_screen_height() == 240

    bc = bot_colors()
    tracker = SlotTracker(n_players=1 + len(plan["bots"]))
    projs = ProjectileSlots(N_PROJ)
    tmp = {
        e: os.path.join(ep_dir, f".{key}{e}.part") for e in (".mp4", ".jsonl", ".physics.jsonl.gz")
    }
    vw = VideoWriter(tmp[".mp4"], crf=crf)
    fa = open(tmp[".jsonl"], "w")
    fp = gzip.open(tmp[".physics.jsonl.gz"], "wt", compresslevel=6)
    n = 0
    step = 0
    prev_health = None
    names_seen = {}
    warm = int(warmup_s * 17.5)  # minimum warmup; recording starts once spawns have settled
    # player colours by join order: ego first, then bots in the order they were added (= tracker slots,
    # bots join in addbot order; the tracker's free-slot joins follow object ids, i.e. join order)
    colors = [EGO_COLOR] + [bc[b] for b in plan["bots"]]
    stats = dict(press=np.zeros(len(BUTTONS)), dist=0.0)
    geom_path = os.path.join(out, "maps", plan["map"] + ".json")
    s = game.get_state()
    base_fd = None
    spawn_hist = []  # (step, spawns) over the last STORM_WINDOW steps, recorded or not
    recording = False
    warm_used = None
    respawns = []  # frame indices of every player (re)spawn, for the telefrag-storm guard
    storm_cut = None
    pending = None  # (frame, record) of the current step, written once its action is known
    while True:
        s = game.get_state()
        if s is not None:
            players = [
                (o.id, o.category, o.position_x, o.position_y, o.position_z, o.angle)
                for o in s.objects
                if o.category in ("Player", "Self")
            ]
            frags = [
                float(info.get(f"PLAYER{i}_FRAGCOUNT", 0)) for i in range(1, 2 + len(plan["bots"]))
            ]
            tr = tracker.update(s.tic, players, frags)
            spawn_hist.append((step, sum(p["just_respawned"] for p in tr)))
            while spawn_hist and spawn_hist[0][0] <= step - STORM_WINDOW:
                spawn_hist.pop(0)
            if not recording:
                # Start once the join/spawn scramble has settled: >= 5 s in, and < 8 (re)spawns over
                # the last 10 s. Some starts never settle (a telefrag storm): give up after 60 s.
                calm = sum(c for st, c in spawn_hist if st > step - 175) < 8
                if step >= warm and calm:
                    recording = True
                    warm_used = step
                elif step > 60 * 17.5:
                    storm_cut = 0
                    break
            if not os.path.exists(geom_path) and step == 0:
                os.makedirs(os.path.dirname(geom_path), exist_ok=True)
                g = map_geometry(s)
                with open(geom_path + f".{os.getpid()}", "w") as f:
                    json.dump(g, f)
                os.replace(geom_path + f".{os.getpid()}", geom_path)
            for o in s.objects:
                names_seen[(o.name, o.category)] = names_seen.get((o.name, o.category), 0) + 1
        a = agent.act(obs, info, game)
        if s is not None and recording:
            obj_by_id = {o.id: o for o in s.objects}
            pr = projs.update([o for o in s.objects if o.name in PROJ])
            rec = build_record(
                step, s, info, tr, obj_by_id, colors, pr, prev_health, 1 + len(plan["bots"]), None
            )
            # FRAGCOUNT/DEATHCOUNT do not start at 0 after the env's reset (DEATHCOUNT reads 1): count from
            # the first recorded frame, as the HUD's frag counter does not show deaths anyway
            if base_fd is None:
                base_fd = (rec["ego"]["frags"], rec["ego"]["deaths"])
            rec["ego"]["deaths"] -= base_fd[1]
            frame = s.screen_buffer
            if frame.ndim == 3 and frame.shape[0] == 3:
                frame = np.transpose(frame, (1, 2, 0))
            pending = (frame, rec)
            # Telefrag storm: with many players some maps fall into a loop where every spawn lands on a
            # player standing on a start spot and telefrags it (thousands of deaths in 10 min, nothing
            # moves). Normal play is < 10 (re)spawns per 20 s; at 40 the episode is cut 1 s before the
            # window began and ended.
            respawns.extend([n] * sum(p["just_respawned"] for p in rec["players"]))
            while respawns and respawns[0] <= n - STORM_WINDOW:
                respawns.pop(0)
            if len(respawns) >= STORM_RESPAWNS:
                storm_cut = max(0, respawns[0] - 18)
                break
        prev_health = float(info.get("HEALTH", 0)) if info else None
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            break
        if pending is not None:
            ex = game.get_last_action()
            keys = [b for b, v in zip(BUTTONS, ex) if v]
            vw.write(pending[0])
            fa.write(json.dumps({"keys": keys}) + "\n")
            fp.write(json.dumps(pending[1]) + "\n")
            stats["press"] += np.asarray(ex[: len(BUTTONS)]) != 0
            n += 1
            pending = None
        step += 1
    # counted from the first recorded frame (the HUD's frag counter, in the records, is absolute)
    final = dict(
        frags=float(info.get("FRAGCOUNT", 0)) - (base_fd or (0, 0))[0],
        deaths=float(info.get("DEATHCOUNT", 0)) - (base_fd or (0, 0))[1],
    )
    env.close()
    vw.close()
    fa.close()
    fp.close()
    if storm_cut is not None:
        n = truncate_episode(tmp, storm_cut, crf)
        last = None
        if n:
            with gzip.open(tmp[".physics.jsonl.gz"], "rt") as f:
                last = json.loads(f.readlines()[-1])
        final = dict(
            frags=last["ego"]["frags"] - base_fd[0] if last else 0.0,
            deaths=last["ego"]["deaths"] if last else 0.0,
        )
    for e, p in tmp.items():
        os.replace(p, os.path.join(ep_dir, key + e))
    presets = bot_presets()
    meta = dict(
        key=key,
        idx=plan["idx"],
        gen_seed=gen_seed,
        episode_seed=plan["seed"],
        map=plan["map"],
        bots=[dict(name=b, **presets[b], color=bc[b]) for b in plan["bots"]],
        ego=spec,
        frames=n,
        fps=FPS_NUM / FPS_DEN,
        width=320,
        height=240,
        warmup_steps=warm_used,
        minutes=minutes,
        tracker_fixups=tracker.fixups,
        tracker_ambiguous=tracker.n_ambiguous,
        projectile_overflow=projs.overflow,
        press_frac={b: round(float(p / max(1, n)), 4) for b, p in zip(BUTTONS, stats["press"])},
        object_names={f"{k[0]}|{k[1]}": v for k, v in sorted(names_seen.items())},
        storm_cut=storm_cut,
        discard=n < MIN_FRAMES,
        wall_s=round(time.time() - t0, 1),
        **final,
    )
    with open(os.path.join(ep_dir, f".{key}.meta.json.part"), "w") as f:
        json.dump(meta, f)
    os.replace(
        os.path.join(ep_dir, f".{key}.meta.json.part"), os.path.join(ep_dir, key + ".meta.json")
    )
    return dict(
        key=key,
        frames=n,
        wall_s=meta["wall_s"],
        map=plan["map"],
        ego=spec["name"],
        frags=final["frags"],
        deaths=final["deaths"],
    )


def safe(args):
    try:
        return run_episode(*args)
    except Exception:
        return dict(error=traceback.format_exc(), plan=args[0]["idx"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--mix", default=os.path.join(ROOT, "ego", "ego_mix.json"))
    p.add_argument("--gen_seed", type=int, default=1)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--n", type=int, required=True)
    p.add_argument(
        "--stride",
        type=int,
        default=1,
        help="with --offset: this process takes idx = start + offset + k*stride",
    )
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--minutes", type=float, default=10.0)
    p.add_argument("--crf", type=int, default=20)
    p.add_argument("--procs", type=int, default=os.cpu_count())
    a = p.parse_args()
    from ego.sfenv import MAPS_ALL

    mix = json.load(open(a.mix))["mix"]
    os.makedirs(os.path.join(a.out, "episodes"), exist_ok=True)
    idxs = list(range(a.start + a.offset, a.start + a.n, a.stride))
    plans = [episode_plan(i, a.gen_seed, mix, MAPS_ALL) for i in idxs]
    t0 = time.time()
    nf = 0
    with mp.get_context("spawn").Pool(min(a.procs, len(plans)), maxtasksperchild=2) as pool:
        for i, r in enumerate(
            pool.imap_unordered(safe, [(pl, a.out, a.minutes, a.gen_seed, a.crf) for pl in plans])
        ):
            if "error" in r:
                print("ERROR", r["plan"], r["error"][-1500:], flush=True)
            else:
                nf += r.get("frames", 0)
                print(
                    f"[{i + 1}/{len(plans)} {time.time() - t0:.0f}s {nf / 17.5 / 3600:.2f}h] {r}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
