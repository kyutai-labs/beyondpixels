"""One deathmatch episode in the SF ego env stack, with a chosen map and a chosen set of named bots.

The ego policies were trained in sfenv.EgoDoomEnv with `addbot` (a random bots.cfg preset each time).
Here the bots are named so an episode is reproducible and its bot skills are known.
"""

from __future__ import annotations

import os
import re

import gymnasium as gym
import numpy as np
import vizdoom as vzd
from sample_factory.utils.attr_dict import AttrDict

from ego.sfenv import MAP_SUBSETS, EgoDoomEnv, make_ego_env

BOTS_CFG = os.path.join(os.path.dirname(vzd.__file__), "bots.cfg")


def bot_presets() -> dict[str, dict]:
    """name -> {aiming, perfection, reaction, isp} from vizdoom's bots.cfg."""
    txt = open(BOTS_CFG).read()
    out = {}
    for block in re.findall(r"\{([^}]*)\}", txt):
        kv = dict(re.findall(r"^\s*(\w+)\s+(.+?)\s*$", block, re.MULTILINE))
        out[kv["name"]] = {k: int(kv[k]) for k in ("aiming", "perfection", "reaction", "isp")}
    return out


class NamedBotsEnv(EgoDoomEnv):
    bot_names: list[str] = []

    def reset(self, **kwargs):
        # VizdoomEnvMultiplayer.reset adds num_bots random bots; with num_bots=0 it only runs
        # `removebots`, and we add the named ones. (Adding random bots, then `removebots` and the named
        # bots in the same tic left the ego alone with bots that never fought: ~0 frags, ~0 hits.)
        n = self.num_bots
        self.num_bots = 0
        try:
            obs, info = super().reset(**kwargs)
        finally:
            self.num_bots = n
        for name in self.bot_names:
            self.game.send_game_command(f"addbot {name}")
        return obs, info


class Decimate2(gym.Wrapper):
    """Policy input from a 320x240 render: keep every 2nd pixel, i.e. what a 160x120 render (the
    resolution the ego policies were trained at) samples, before SF's nearest resize to 128x72. A plain
    nearest resize of the 320x240 frame cut r2's hits ~3x."""

    mode = "decimate"

    def _f(self, obs):
        if obs is None:
            return obs
        if self.mode == "area":
            import cv2

            return cv2.resize(
                obs, (obs.shape[1] // 2, obs.shape[0] // 2), interpolation=cv2.INTER_AREA
            )
        return obs[::2, ::2]

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        return self._f(obs), info

    def step(self, a):
        obs, r, te, tr, info = self.env.step(a)
        return self._f(obs), r, te, tr, info


def default_cfg(seed=0, minutes=10.0):
    from ego.train_ego import parse

    cfg = AttrDict(vars(parse(["--experiment=gen", "--device=cpu"], evaluation=True)))
    cfg.ego_timelimit = minutes
    cfg.seed = seed
    return cfg


def make_episode_env(
    map_: str,
    bot_names: list[str],
    seed: int,
    minutes: float = 10.0,
    render_res: str = "320x240",
    objects: bool = True,
    cfg=None,
    decimate: bool = False,
):
    """The SF wrapper stack (as in training) around one map with named bots. `cfg` is the ego
    policy's config (wrapper resolutions); defaults are those of train_ego."""
    from ego import sfenv

    cfg = AttrDict(dict(cfg or default_cfg(seed, minutes)))
    cfg.ego_timelimit, cfg.seed = minutes, seed
    cfg.ego_bots_min = cfg.ego_bots_max = len(bot_names)
    MAP_SUBSETS["_one"] = [map_]
    cfg.ego_maps = "_one"
    orig = sfenv.EgoDoomEnv
    sfenv.EgoDoomEnv = NamedBotsEnv
    NamedBotsEnv.bot_names = list(bot_names)
    try:
        env = make_ego_env(
            cfg,
            AttrDict(worker_index=0, vector_index=0),
            action="ours",
            objects=objects,
            render_res=render_res,
        )
    finally:
        sfenv.EgoDoomEnv = orig
    if decimate and render_res == "320x240":
        from sample_factory.envs.env_wrappers import ResizeWrapper

        w = env
        while not isinstance(w, ResizeWrapper):
            w = w.env
        w.env = Decimate2(w.env)
    return env


def pick_bots(rng: np.random.Generator, n: int) -> list[str]:
    names = sorted(bot_presets())
    return [names[i] for i in rng.choice(len(names), size=n, replace=False)]
