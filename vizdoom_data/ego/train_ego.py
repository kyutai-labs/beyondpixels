"""Train an ego deathmatch policy with Sample Factory 2 (APPO), template = SF's doom_deathmatch_bots.

    .venv-sf/bin/python -m ego.train_ego --experiment=r0 --train_dir=<out>/train_dir --seed=0 \
        --ego_maps=all --ego_shaping=default ...
"""

import sys

from sample_factory.algo.utils.context import global_model_factory
from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
from sample_factory.envs.env_utils import register_env
from sample_factory.train import run_rl
from sf_examples.vizdoom.doom.doom_model import make_vizdoom_encoder
from sf_examples.vizdoom.doom.doom_params import add_doom_env_args, doom_override_defaults

from ego.sfenv import add_ego_args, make_ego_env

ENV = "doom_ego_dm"


def _make(full_env_name, cfg=None, env_config=None, render_mode=None):
    return make_ego_env(
        cfg,
        env_config,
        render_mode=render_mode,
        action=cfg.ego_action,
        stock=cfg.ego_stock,
        objects=cfg.ego_objects,
        render_res=cfg.ego_render_res,
    )


def register():
    register_env(ENV, _make)
    global_model_factory().register_encoder_factory(make_vizdoom_encoder)


def add_eval_side_args(p):
    p.add_argument("--ego_action", default="ours", choices=["ours", "sf"])
    p.add_argument("--ego_stock", default=False, type=lambda s: s.lower() in ("1", "true"))
    p.add_argument("--ego_objects", default=False, type=lambda s: s.lower() in ("1", "true"))
    p.add_argument("--ego_render_res", default="160x120")


def parse(argv=None, evaluation=False):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not any(x.startswith("--env") for x in argv):
        argv = [f"--env={ENV}"] + argv
    parser, _ = parse_sf_args(argv=argv, evaluation=evaluation)
    add_doom_env_args(parser)
    doom_override_defaults(parser)
    add_ego_args(parser)
    add_eval_side_args(parser)
    # SF doom_deathmatch_bots recipe (Petrenko et al.), frameskip 2 = 17.5 fps like our dataset
    parser.set_defaults(
        env=ENV,
        algo="APPO",
        use_rnn=True,
        gamma=0.995,
        env_frameskip=2,
        batch_size=2048,
        res_w=128,
        res_h=72,
        wide_aspect_ratio=False,
        normalize_input=True,
        normalize_returns=True,
        with_vtrace=False,
        num_policies=1,
        save_every_sec=300,
        keep_checkpoints=3,
        save_milestones_sec=1800,
        with_wandb=False,
        decorrelate_envs_on_one_worker=True,
    )
    return parse_full_cfg(parser, argv)


def _patch_train_for_seconds():
    """SF 2.1.1 never updates Runner.total_train_seconds, so --train_for_seconds is ignored. Use wall time
    of this process (per resume) instead."""
    import time

    from sample_factory.algo.runners.runner import Runner

    t0 = time.time()
    orig = Runner._should_end_training

    def _should_end_training(self):
        # SF's own seconds check counts the time of the run's earlier sessions too (a fine-tune resumed
        # from a 46 h run stopped at its first check): hide it, and use this process's wall time.
        secs = self.cfg.train_for_seconds
        self.cfg.train_for_seconds = 10**12
        try:
            done = orig(self)
        finally:
            self.cfg.train_for_seconds = secs
        return done or (time.time() - t0) > secs

    Runner._should_end_training = _should_end_training


def main():
    register()
    _patch_train_for_seconds()
    cfg = parse()
    return run_rl(cfg)


if __name__ == "__main__":
    sys.exit(main())
