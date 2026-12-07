"""ViZDoom reset-to-a-dataset-state by deterministic replay, and the engine side of the real env.

An episode of vizdoom_v1 follows from (gen_seed, idx): the generator (vizdoom-feasibility
ego/generate.py) builds the Sample Factory env stack around one map with named bots, resets it
with the episode seed and lets the ego policy act, logging the EXECUTED buttons from the first
recorded frame on (meta.warmup_steps unlogged warm-up steps before it). Replay:

  1. once per episode, `capture_warmup`: rebuild that env, run the ego policy itself through the
     warm-up (deterministic given its seed) and keep the executed button vectors;
  2. any number of times, `goto(frame)`: a FRESH engine (same map, bots, seed, game args), the
     warm-up buttons then the logged buttons, `advance_action(2, update_state=False)` per step (the
     game logic does not depend on the render size or on reading the state), the last step with a
     state update. Frame n of the dataset is the state after warmup_steps + n steps.

Engine snapshots (game.save/load) do not work for these games: saving perturbs the following tics
and loading drops bots and the ego's inventory (checked in replay.py), hence replay. Reusing an
engine through env.reset adds a duplicate bot, hence a fresh engine per reset (~0.3 s).

Run with the audited engine venv and the generator's code on the path (see run_engine.sh); engines
run on compute nodes only, single process, built-in bots, no network game, no ports.
"""

from __future__ import annotations

import gzip
import json
import math
import os

_DATA = os.environ.get("VIZDOOM_DATA", f"{os.environ.get('DATA_ROOT', 'data')}/vizdoom_v1")
RAW = f"{_DATA}/raw/gen1/episodes"
EPISODES = f"{_DATA}/vizdoom_v1_episodes.jsonl"
MAPS = f"{_DATA}/raw/gen1/maps"
OUT = os.environ.get(
    "VIZDOOM_RL_ROOT", f"{os.environ.get('LOG_ROOT', 'runs')}/vizdoom/rl_imagination"
)
WARM = f"{OUT}/warmup"
BUTTONS = [
    "MOVE_FORWARD", "MOVE_BACKWARD", "MOVE_RIGHT", "MOVE_LEFT", "TURN_LEFT", "TURN_RIGHT",
    "ATTACK", "SPEED", "USE", "SELECT_NEXT_WEAPON", "SELECT_PREV_WEAPON",
]  # fmt: skip
SKIP = 2  # tics per dataset frame (17.5 fps of the 35 tics/s engine)


def keys_to_buttons(keys) -> list[float]:
    k = set(keys)
    return [float(b in k) for b in BUTTONS]


def load_meta(key: str) -> dict:
    return json.load(open(f"{RAW}/{key}.meta.json"))


def load_actions(key: str) -> list[list[str]]:
    return [json.loads(line)["keys"] for line in open(f"{RAW}/{key}.jsonl")]


def load_records(key: str) -> list[dict]:
    with gzip.open(f"{RAW}/{key}.physics.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f]


def make_env(meta: dict, render_res: str = "160x120", cfg=None):
    """The generator's env stack for this episode (same game args), reset with its seed."""
    from ego.episode_env import default_cfg, make_episode_env

    seed = meta["episode_seed"]
    cfg = cfg or default_cfg(seed, meta["minutes"])
    env = make_episode_env(
        meta["map"], [b["name"] for b in meta["bots"]], seed, meta["minutes"],
        render_res=render_res, objects=True, cfg=cfg,
    )  # fmt: skip
    obs, info = env.reset(seed=seed)
    return env, obs, info


def capture_warmup(meta: dict) -> list[list[float]]:
    """Run the generator's warm-up with the ego policy (as ego/generate.py does: act on the
    320x240-render observation, one env.step per frame) and return the executed buttons."""
    import torch

    torch.set_num_threads(1)
    from ego.agents import make_agent

    agent = make_agent(meta["ego"], meta["episode_seed"])
    cfg = getattr(agent, "cfg", None) or getattr(getattr(agent, "inner", None), "cfg", None)
    env, obs, info = make_env(meta, "320x240", cfg)  # bind() below never touches the game
    if hasattr(agent, "bind"):
        agent.bind(env)
    agent.reset()
    game = env.unwrapped.game
    out = []
    for _ in range(meta["warmup_steps"]):
        a = agent.act(obs, info, game)
        obs, _, te, tu, info = env.step(a)
        out.append([float(v) for v in game.get_last_action()])
        assert not (te or tu)
    env.close()
    return out


def warmup_path(key: str) -> str:
    return f"{WARM}/{key}.json"


def get_warmup(key: str, meta: dict | None = None) -> list[list[float]]:
    p = warmup_path(key)
    if os.path.exists(p):
        return json.load(open(p))
    w = capture_warmup(meta or load_meta(key))
    os.makedirs(WARM, exist_ok=True)
    tmp = f"{p}.{os.getpid()}"
    json.dump(w, open(tmp, "w"))
    os.replace(tmp, p)
    return w


class Engine:
    """A fresh engine of one episode, replayed to a dataset frame."""

    def __init__(self, key: str, meta=None, actions=None, warm=None, render_res="160x120"):
        self.key = key
        self.meta = meta or load_meta(key)
        self.actions = actions if actions is not None else load_actions(key)
        self.warm = warm if warm is not None else get_warmup(key, self.meta)
        assert len(self.warm) == self.meta["warmup_steps"]
        self.env, _, _ = make_env(self.meta, render_res)
        self.game = self.env.unwrapped.game
        self.var_names = [str(v).split(".")[-1] for v in self.game.get_available_game_variables()]
        self.frame = -len(self.warm)

    def goto(self, frame: int):
        """Replay to dataset frame `frame` (from wherever the engine is, forward only)."""
        g = self.game
        seq = []
        while self.frame < frame:
            f = self.frame
            seq.append(self.warm[f + len(self.warm)] if f < 0 else keys_to_buttons(self.actions[f]))
            self.frame += 1
        for i, b in enumerate(seq):
            g.set_action(b)
            g.advance_action(SKIP, i == len(seq) - 1)
        return g.get_state()

    def variables(self) -> dict:
        return dict(zip(self.var_names, self.game.get_state().game_variables))

    def step(self, buttons, tics: int = SKIP):
        """Policy step: hold `buttons` for `tics` tics, with a state update."""
        self.game.set_action(list(map(float, buttons)))
        self.game.advance_action(tics, True)
        return self.game.get_state()

    def close(self):
        self.env.close()


# --- engine state -> dataset record (slot-free: players in object order, ego first) --------------
def engine_players(s) -> list[dict]:
    """Ego ("Self") first, then the other live players; positions, yaw, velocity."""
    out = []
    for o in s.objects:
        if o.category in ("Player", "Self"):
            a = math.radians(o.angle)
            out.append(
                dict(
                    ego=o.category == "Self",
                    id=o.id,
                    x=o.position_x,
                    y=o.position_y,
                    z=o.position_z,
                    vx=o.velocity_x,
                    vy=o.velocity_y,
                    vz=o.velocity_z,
                    c=math.cos(a),
                    s=math.sin(a),
                )  # fmt: skip
            )
    out.sort(key=lambda p: (not p["ego"], p["id"]))
    return out


def engine_items(s, ex, ey) -> list[tuple]:
    from ego.generate import ITEM_CATS, NAME2CAT

    its = []
    for o in s.objects:
        cat = NAME2CAT.get(o.name) or ITEM_CATS.get(o.category)
        if cat:
            its.append(
                (
                    (o.position_x - ex) ** 2 + (o.position_y - ey) ** 2,
                    cat,
                    o.id,
                    o.position_x,
                    o.position_y,
                    o.position_z,
                    o.name,
                )
            )
    its.sort(key=lambda z: z[0])
    return its


def _warm_one(key):
    import torch

    torch.set_num_threads(1)
    try:
        return key, len(get_warmup(key)), None
    except Exception as e:  # noqa: BLE001
        return key, 0, repr(e)


if __name__ == "__main__":
    import argparse
    import multiprocessing as mp

    import torch

    ap = argparse.ArgumentParser(
        description="capture the warm-up buttons of every episode of start sets"
    )
    ap.add_argument("--starts", nargs="+", required=True)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    keys = sorted({k for p in a.starts for k in torch.load(p, weights_only=False)["key"]})
    keys = [k for k in keys if not os.path.exists(warmup_path(k))]
    print(f"{len(keys)} episodes to capture", flush=True)
    with mp.get_context("spawn").Pool(a.procs) as pool:
        for k, n, err in pool.imap_unordered(_warm_one, keys):
            if err:
                print("ERROR", k, err, flush=True)
    print("done", flush=True)
