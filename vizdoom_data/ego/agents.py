"""Ego agents that act in the SF ego env (sfenv.EgoDoomEnv, factored "ours" action space).

Every agent maps (obs, info, game) -> a factored action tuple; the env turns it into the
11-button vector the engine executes (and `game.get_last_action()` reads back). Three kinds:

  * SFPolicy:   a Sample Factory checkpoint (ours: train_dir/<run>/checkpoint_p0/milestones/*.pth);
  * Scripted:   vzlib.Heuristic, its button vector converted to the factored space;
  * Epsilon:    wraps any agent; with prob eps per step starts a "sticky" random action held
                for 1-8 steps (frameskip 2: 0.06-0.46 s), like a human fumble rather than i.i.d. jitter.

All of them are deterministic given their seed.
"""

from __future__ import annotations

import glob
import json
import os
import re
from os.path import basename, dirname, join

import numpy as np

#: Where the ego policies live; relative checkpoint paths (ego_mix*.json) resolve against it.
EGO_ROOT = os.environ.get("EGO_ROOT", "ego_policies")
TRAIN_DIR = join(EGO_ROOT, "ego_sf2/train_dir")


def milestones(run: str, train_dir: str = TRAIN_DIR) -> list[str]:
    """The milestone checkpoints of `run`, in training order."""
    return sorted(
        glob.glob(join(train_dir, run, "checkpoint_p0", "milestones", "checkpoint_*.pth"))
    )


def ckpt_frames(path: str) -> int:
    return int(re.match(r"checkpoint_\d+_(\d+)\.pth", basename(path)).group(1))


def run_config(ckpt: str) -> dict:
    """config.json of the run a checkpoint (milestone or rolling) belongs to."""
    d = dirname(ckpt)
    for _ in range(3):
        if os.path.isfile(join(d, "config.json")):
            return json.load(open(join(d, "config.json")))
        d = dirname(d)
    raise FileNotFoundError(f"no config.json above {ckpt}")


# vzlib.Heuristic's button order -> factored tuple (sfenv.ego_action_space)
_H = {
    n: i for i, n in enumerate(["F", "Bk", "L", "R", "TL", "TR", "ATK", "USE", "SPD", "NW", "PW"])
}


def buttons_to_tuple(a) -> list[int]:
    fwd = 1 if a[_H["F"]] else (2 if a[_H["Bk"]] else 0)
    strafe = 1 if a[_H["R"]] else (2 if a[_H["L"]] else 0)
    turn = 1 if a[_H["TL"]] else (2 if a[_H["TR"]] else 0)
    wpn = 1 if a[_H["NW"]] else (2 if a[_H["PW"]] else 0)
    return [fwd, strafe, turn, int(a[_H["ATK"]]), int(a[_H["SPD"]]), int(a[_H["USE"]]), wpn]


class Agent:
    name = "agent"
    needs_objects = False

    def reset(self):
        pass

    def act(self, obs, info, game) -> list[int]:
        raise NotImplementedError


class SFPolicy(Agent):
    """A Sample Factory actor-critic, stochastic (samples its action distribution, as in training)."""

    def __init__(self, ckpt: str, seed: int = 0, device: str = "cpu"):
        import torch
        from sample_factory.model.model_utils import get_rnn_size
        from sample_factory.utils.attr_dict import AttrDict

        from ego.train_ego import parse, register

        register()
        base = vars(parse(["--experiment=eval", "--device=cpu"], evaluation=True))
        base.update(run_config(ckpt))
        cfg = AttrDict(base)
        cfg.device = device
        self.cfg, self.ckpt = cfg, ckpt
        self.name = f"{basename(dirname(dirname(dirname(ckpt))))}@{ckpt_frames(ckpt) / 1e9:.2f}B"
        # SF checkpoints: tensors, OrderedDict and numpy scalars/dtypes only (see hf_checkpoints.txt)
        import numpy.core.multiarray as ma

        torch.serialization.add_safe_globals(
            [
                ma.scalar,
                np.dtype,
                type(np.dtype("float64")),
                type(np.dtype("int64")),
                type(np.dtype("float32")),
            ]
        )
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        self._torch = torch
        self._spaces = None
        self._sd = ck["model"]
        self.rnn_size = get_rnn_size(cfg)
        self.gen = torch.Generator().manual_seed(seed)
        self.ac = None

    def bind(self, env):
        """Build the network for env's spaces (needs an env, so done lazily once)."""
        from sample_factory.model.actor_critic import create_actor_critic

        if self.ac is None:
            self.ac = create_actor_critic(self.cfg, env.observation_space, env.action_space)
            self.ac.load_state_dict(self._sd)
            self.ac.eval()
            self.keys = list(env.observation_space.keys())
        self.reset()

    def reset(self):
        self.rnn = self._torch.zeros([1, self.rnn_size])

    def act(self, obs, info, game):
        torch = self._torch
        from sample_factory.algo.utils.rl_utils import prepare_and_normalize_obs

        with torch.no_grad():
            o = {k: torch.as_tensor(np.asarray(obs[k]))[None] for k in self.keys}
            o = prepare_and_normalize_obs(self.ac, o)
            x = self.ac.forward_head(o)
            x, self.rnn = self.ac.forward_core(x, self.rnn)
            self.ac.forward_tail(
                x, values_only=False, sample_actions=False
            )  # sets the action distribution
            dist = self.ac.action_distribution()
            # sample with our own generator so a run is reproducible
            acts = []
            for d in dist.distributions:
                p = d.probs[0]
                acts.append(int(torch.multinomial(p, 1, generator=self.gen)))
        return acts


class Scripted(Agent):
    """vzlib.Heuristic (chase + shoot the nearest player, wander otherwise). It reads player
    positions from the objects list, i.e. it sees through walls: a scripted, not a fair, player."""

    needs_objects = True

    def __init__(self, seed=0, name="heur", **kw):
        from vzlib import Heuristic

        self.kw, self.seed, self.name = kw, seed, name
        self.h = Heuristic(np.random.default_rng(seed), **kw)

    def reset(self):
        from vzlib import Heuristic

        self.h = Heuristic(np.random.default_rng(self.seed), **self.kw)

    def act(self, obs, info, game):
        s = game.get_state()
        if s is None:
            return [0] * 7
        a = self.h.act(
            s, (info.get("POSITION_X", 0.0), info.get("POSITION_Y", 0.0)), info.get("ANGLE", 0.0)
        )
        return buttons_to_tuple(a)


NVEC = [3, 3, 3, 2, 2, 2, 3]


class Epsilon(Agent):
    def __init__(self, inner: Agent, eps: float, seed: int = 0):
        self.inner, self.eps = inner, eps
        self.r = np.random.default_rng(seed + 7919)
        self.name = f"{inner.name}+eps{eps:g}"
        self.needs_objects = inner.needs_objects
        self.hold, self.cur = 0, None

    def bind(self, env):
        if hasattr(self.inner, "bind"):
            self.inner.bind(env)

    def reset(self):
        self.inner.reset()
        self.hold = 0

    def act(self, obs, info, game):
        a = self.inner.act(
            obs, info, game
        )  # always step the inner agent (keeps its RNN state live)
        if self.hold <= 0 and self.r.random() < self.eps:
            self.hold = int(self.r.integers(1, 9))
            self.cur = [int(self.r.integers(n)) for n in NVEC]
            self.cur[5] = 0  # no random USE (opens doors / lifts: fine, but not by noise)
        if self.hold > 0:
            self.hold -= 1
            return list(self.cur)
        return a


def make_agent(spec: dict, seed: int) -> Agent:
    """spec: {"kind": "sf", "ckpt": path} | {"kind": "scripted", "params": {...}}, optional "eps"."""
    if spec["kind"] == "sf":
        a = SFPolicy(join(EGO_ROOT, spec["ckpt"]), seed=seed)
    elif spec["kind"] == "scripted":
        a = Scripted(seed=seed, name=spec.get("name", "heur"), **spec.get("params", {}))
    else:
        raise ValueError(spec)
    if spec.get("eps", 0) > 0:
        a = Epsilon(a, spec["eps"], seed=seed)
    return a
