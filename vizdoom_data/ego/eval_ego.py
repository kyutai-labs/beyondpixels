"""Play a Sample Factory checkpoint (released or ours) as the ego, or our scripted Heuristic, and measure
frags/deaths per 10 min. Optionally write a clip (screen | top-down state panel) plus a states jsonl with the
per-step button vector actually executed by the engine (game.get_last_action(), applied for each of the
`frameskip` tics of the step), not the policy's discrete index.

    .venv-sf/bin/python -m ego.eval_ego --ckpt hf_ckpt/az --stock 1 --minutes 10
    .venv-sf/bin/python -m ego.eval_ego --ckpt hf_ckpt/az --maps map01,map04 --minutes 10 --clip_map map04
    .venv-sf/bin/python -m ego.eval_ego --heuristic 1 --maps map01,map04 --minutes 10
"""

import argparse
import json
import os
import sys
import time
from os.path import join

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def find_game(env):
    return env.unwrapped


def load_policy(ckpt_dir, env, cfg):
    import torch
    from sample_factory.model.actor_critic import create_actor_critic

    from ego.train_ego import register

    register()
    path = join(ckpt_dir, "ckpt.pth") if os.path.isfile(join(ckpt_dir, "ckpt.pth")) else ckpt_dir
    # Released checkpoints: only tensors, OrderedDict and numpy scalar/dtype (checked with pickletools).
    import numpy.core.multiarray as ma

    torch.serialization.add_safe_globals([ma.scalar, np.dtype, type(np.dtype("float64"))])
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sd = ck["model"]
    space = env.observation_space
    if not any(k.startswith("encoder.measurements_head") for k in sd):
        # released SF deathmatch checkpoints are image-only (no measurements head): drop that input
        import gymnasium as gym

        space = gym.spaces.Dict({"obs": space["obs"]})
        sd = {k: v for k, v in sd.items() if ".measurements." not in k}
    ac = create_actor_critic(cfg, space, env.action_space)
    ac.load_state_dict(sd)
    ac.eval()
    ac.input_keys = list(space.keys())
    return ac


def make_cfg(ckpt_dir, a):
    from sample_factory.utils.attr_dict import AttrDict

    from ego.train_ego import parse

    base = vars(parse(["--experiment=eval", "--device=cpu"], evaluation=True))
    if ckpt_dir:
        cj = (
            join(ckpt_dir, "cfg.json")
            if os.path.isdir(ckpt_dir)
            else join(os.path.dirname(os.path.dirname(ckpt_dir)), "config.json")
        )
        base.update(json.load(open(cj)))
    cfg = AttrDict(base)
    cfg.ego_timelimit = a.minutes
    cfg.ego_bots_min = cfg.ego_bots_max = a.bots
    cfg.seed = a.seed
    cfg.device = "cpu"
    return cfg


def run_policy(a, map_, clip_secs):
    import torch
    from sample_factory.algo.utils.rl_utils import prepare_and_normalize_obs
    from sample_factory.utils.attr_dict import AttrDict

    from ego.sfenv import MAP_SUBSETS, make_ego_env

    cfg = make_cfg(a.ckpt, a)
    action = (
        "sf"
        if a.stock or cfg.get("env") == "doom_deathmatch_bots"
        else cfg.get("ego_action", "ours")
    )
    MAP_SUBSETS["_eval"] = [map_]
    cfg.ego_maps = "_eval"
    env = make_ego_env(
        cfg,
        AttrDict(worker_index=0, vector_index=0),
        action=action,
        stock=a.stock,
        objects=True,
        render_res=None if a.stock else a.render_res,
    )
    ac = load_policy(a.ckpt, env, cfg)
    base = find_game(env)
    torch.manual_seed(a.seed)
    obs, _ = env.reset()
    g = base.game
    from sample_factory.model.model_utils import get_rnn_size

    rnn = torch.zeros([1, get_rnn_size(cfg)])
    out = dict(steps=0)
    rec = Recorder(g, a, map_, clip_secs, base.current_map)
    t0 = time.time()
    with torch.no_grad():
        while True:
            o = {k: torch.as_tensor(np.asarray(obs[k]))[None] for k in ac.input_keys}
            po = ac(prepare_and_normalize_obs(ac, o), rnn)
            rnn = po["new_rnn_states"]
            act = po["actions"][0].cpu().numpy()
            obs, r, term, trunc, info = env.step(list(act) if act.ndim else int(act))
            out["steps"] += 1
            if term or trunc:
                out.update(frags=info.get("FRAGCOUNT"), deaths=info.get("DEATHCOUNT"))
                break
            rec.after_step(policy_index=act.tolist())
    rec.close()
    env.close()
    out["wall_s"] = round(time.time() - t0, 1)
    return out


def run_heuristic(a, map_, clip_secs):
    import vizdoom as vzd
    from vzlib import Heuristic, make_game, step

    g = make_game(
        map_=map_,
        bots=a.bots,
        timelimit_min=a.minutes,
        seed=a.seed,
        res=a.render_res,
        extra_args="-nomonsters +sv_noexit 1 +sv_nojump 1",
    )
    g.new_episode()
    pol = Heuristic(np.random.default_rng(a.seed))
    s = g.get_state()
    rec = Recorder(g, a, map_, clip_secs, map_)
    n = 0
    while s is not None:
        gv = s.game_variables
        s, _ = step(g, pol.act(s, (gv[4], gv[5]), gv[7]), 2)
        n += 1
        if s is not None:
            rec.after_step()
    out = dict(
        steps=n,
        frags=g.get_game_variable(vzd.GameVariable.FRAGCOUNT),
        deaths=g.get_game_variable(vzd.GameVariable.DEATHCOUNT),
    )
    rec.close()
    g.close()
    return out


class Recorder:
    """Writes executed buttons for every step (to <name>_actions.jsonl) and, for the first clip_secs of
    game time after a warmup, a screen|top-down clip plus full per-object states."""

    def __init__(self, g, a, map_, clip_secs, cur_map):
        self.g, self.a, self.clip_secs = g, a, clip_secs
        tag = a.tag or ("heuristic" if a.heuristic else os.path.basename(os.path.normpath(a.ckpt)))
        self.name = f"{tag}_{'stock' if a.stock else map_}"
        os.makedirs(a.out, exist_ok=True)
        self.buttons = [str(b).split(".")[-1] for b in g.get_available_buttons()]
        self.fa = open(join(a.out, f"{self.name}_actions.jsonl"), "w")
        self.fa.write(json.dumps(dict(buttons=self.buttons, frameskip=2, map=cur_map)) + "\n")
        self.frames, self.states, self.L, self.i = [], [], None, 0

    def after_step(self, policy_index=None):
        g = self.g
        self.i += 1
        s = g.get_state()
        if s is None:
            return
        ex = g.get_last_action()
        self.fa.write(
            json.dumps(
                dict(
                    tic=g.get_episode_time(),
                    exec=[round(float(x), 3) for x in ex],
                    idx=policy_index,
                )
            )
            + "\n"
        )
        warm = int(self.a.clip_warmup * 17.5)
        if self.clip_secs and warm <= self.i < warm + int(self.clip_secs * 17.5):
            import cv2
            from make_clips import render, walls

            if self.L is None:
                self.L = walls(s)
                xs = [v for q in self.L for v in (q[0], q[2])]
                ys = [v for q in self.L for v in (q[1], q[3])]
                self.bounds = (min(xs), min(ys), max(xs), max(ys))
            img = s.screen_buffer
            if img.ndim == 3 and img.shape[0] == 3:
                img = np.transpose(img, (1, 2, 0))
            gvd = dict(
                zip(
                    [str(v).split(".")[-1] for v in g.get_available_game_variables()],
                    s.game_variables,
                )
            )

            # make_clips.render expects vzlib's game-variable order for its header line
            class S:
                pass

            S.objects, S.sectors = s.objects, s.sectors
            S.game_variables = [
                gvd.get(k, 0)
                for k in (
                    "HEALTH",
                    "ARMOR",
                    "SELECTED_WEAPON",
                    "SELECTED_WEAPON_AMMO",
                    "POSITION_X",
                    "POSITION_Y",
                    "POSITION_Z",
                    "ANGLE",
                    "VELOCITY_X",
                    "VELOCITY_Y",
                    "VELOCITY_Z",
                    "FRAGCOUNT",
                    "DEATHCOUNT",
                )
            ]
            top = render(S, self.L, self.bounds, 480, s.tic)
            self.frames.append(np.concatenate([cv2.resize(img, (640, 480)), top], 1))
            self.states.append(
                dict(
                    tic=s.tic,
                    buttons_exec=[round(float(x), 3) for x in ex],
                    policy_index=policy_index,
                    gv={k: float(v) for k, v in gvd.items()},
                    objs=[
                        [
                            o.id,
                            o.name,
                            o.category,
                            round(o.position_x, 2),
                            round(o.position_y, 2),
                            round(o.position_z, 2),
                            round(o.velocity_x, 3),
                            round(o.velocity_y, 3),
                            round(o.velocity_z, 3),
                            round(o.angle, 2),
                        ]
                        for o in s.objects
                    ],
                )
            )

    def close(self):
        self.fa.close()
        if self.frames:
            import imageio

            w = imageio.get_writer(
                join(self.a.out, f"{self.name}.mp4"),
                fps=17.5,
                codec="libx264",
                pixelformat="yuv420p",
                macro_block_size=2,
                quality=7,
            )
            for f in self.frames:
                w.append_data(f)
            w.close()
            with open(join(self.a.out, f"{self.name}_states.jsonl"), "w") as f:
                f.writelines(json.dumps(st) + "\n" for st in self.states)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt")
    p.add_argument("--heuristic", type=int, default=0)
    p.add_argument("--stock", type=int, default=0)
    p.add_argument("--maps", default="map01")
    p.add_argument("--minutes", type=float, default=10.0)
    p.add_argument("--bots", type=int, default=6)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--render_res", default="320x240")
    p.add_argument("--clip_map", default="")
    p.add_argument("--clip_secs", type=float, default=12.0)
    p.add_argument("--clip_warmup", type=float, default=60.0)
    p.add_argument("--out", default=join(ROOT, "smoke"))
    p.add_argument("--tag", default="")
    a = p.parse_args()
    if a.stock:
        a.bots = 7
    maps = ["stock"] if a.stock else a.maps.split(",")
    for m in maps:
        cs = a.clip_secs if (m == a.clip_map or (a.stock and a.clip_map == "stock")) else 0
        r = (run_heuristic if a.heuristic else run_policy)(a, m, cs)
        k = 10.0 / a.minutes
        r.update(
            map=m,
            bots=a.bots,
            minutes=a.minutes,
            frags_per10=round(r["frags"] * k, 2),
            deaths_per10=round(r["deaths"] * k, 2),
            who="heuristic" if a.heuristic else a.ckpt,
        )
        print("RESULT", json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
