"""App. L.1: the 100 h pilot, the three world models at reduced size.

Inputs:  vizdoom_v1pilot, the pilot codec and latents.
Outputs: <run>/checkpoint-<step>/ per model.
Compute: 1 node per model, 40k steps.

The paper recipes (sweeps/paper/t1_vwm.py, t2_transition.py, t2_renderer.py, t3_dswm.py) with the
Doom overrides of _vizdoom.py, scaled for a 100 h pilot (6.3M frames vs ~1,300 h of Rocket Science):
the video models at hidden 1024 x 12 layers (~0.25B instead of ~1.2B), batch 3 x 8 GPUs (one node
instead of two), 40k steps instead of 250k; the transition model at the paper's size and recipe,
20k steps instead of 50k. Everything else (clip geometry, context, losses, sampler, codec latents,
RoPE arms) is the paper's. Doom-specific: no ball, so the renderer's RoPE arm is ego-only (the
paper's ego+ball arm minus the ball) and the DSWM's anchor RoPE phases ego/players.

    VIZDOOM_STAGE=vwm|transition|renderer|dswm uv run python sweeps/vizdoom/p1_train.py cmd|submit
"""

import copy
import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
import _vizdoom as V
from _paper import CFG, grid, run_dir, stage, transition_schedule

PILOT = os.environ.get("VIZDOOM_PILOT", f"{V.VIZDOOM_DATA}")
# p0_latents.py's run dir for VIZDOOM_DATASET_NAME=vizdoom_v1pilot, encoded with PILOT_CODEC
LATENTS = os.environ.get("VIZDOOM_TRAIN_LATENTS", f"{V.VIZDOOM_DATA}/vizdoom_v1pilot_latents")
LOG = f"{V.LOG_ROOT}/p1_train"
SMALL = {f"{CFG}.hidden_dim": 1024, f"{CFG}.n_layers": 12, f"{CFG}.n_head": 16}
STEPS = 40_000


def _paper_sweep(name: str) -> dict:
    return copy.deepcopy(importlib.import_module(name).sweep)


# The pilot's own codec (s0_codec_ft step 15k), latents and stats; the full-size runs use the final codec.
PILOT_CODEC = os.environ.get("VIZDOOM_PILOT_CODEC") or (
    f"{run_dir(importlib.import_module('s0_codec_ft').EXPERIMENT_GRID)}/checkpoint-15000"
)
PILOT_STATS = f"{V.VIZDOOM_DATA}/physical_state_stats_vizdoom_v1pilot_s1.safetensors"
PILOT_STATS_10FPS = f"{V.VIZDOOM_DATA}/physical_state_stats_vizdoom_v1pilot_s2.safetensors"
PILOT_INDEX = {
    f"dataset.{k}_webdataset_index": f"{V.VIZDOOM_DATA}/vizdoom_v1pilot_{split}/index.json"
    for k, split in (("train", "train"), ("val", "val"), ("test", "test"))
}


def _pilot_paths(s: dict, stats: str) -> dict:
    s.update(PILOT_INDEX)
    for k in list(s):
        if k.endswith(".codec_checkpoint"):
            s[k] = PILOT_CODEC
        if k.endswith(".stats_path"):
            s[k] = stats
    return s


def _common(s: dict) -> dict:
    s.update(PILOT_INDEX)
    s["run.steps"] = STEPS + 1
    s["metrics.metrics_first"] = False
    s["run.output_dir"] = "{{launcheon.exp.log_dir}}"
    if LATENTS:
        s["dataset.train_latents_dir"] = LATENTS
    else:
        s.pop("dataset.train_latents_dir", None)
    return s


def vwm():
    s = _common(_paper_sweep("t1_vwm"))
    s.pop(f"{CFG}.hidden_dim", None)
    s.update(V.VWM)
    s.update(SMALL)
    s["arm"] = {"vwm": {"wandb.name": "vizdoom-p1-vwm"}}
    s["wandb.group"] = "vizdoom_p1"
    _pilot_paths(s, PILOT_STATS)
    return grid(__file__, V.torchrun("scripts/train_world_model.py"), s, log_dir=f"{LOG}/vwm")


def transition():
    s = _paper_sweep("t2_transition")
    s.update(V.TRANSITION)
    # Doom's state is ~31 entity tokens a frame (9 players, 12 projectiles, 8 items, ego, game) vs the
    # RL ~6 (4 cars, ball, game): the paper's batch 288 runs out of memory past ~120. Batch 96, the
    # lr scaled by the paper's sqrt rule (transition_schedule).
    s.update(transition_schedule(steps=20_000, batch=96))
    s.update(PILOT_INDEX)
    s["arm"] = {
        "tf_delta": {**s["arm"]["tf_delta"], "wandb.name": "vizdoom-p1-transition-tf_delta"}
    }
    s["run.output_dir"] = "{{launcheon.exp.log_dir}}"
    s["wandb.group"] = "vizdoom_p1"
    _pilot_paths(s, PILOT_STATS_10FPS)
    return grid(
        __file__,
        V.torchrun("scripts/train_physical_world_model.py"),
        s,
        log_dir=f"{LOG}/transition",
    )


def renderer():
    s = _common(_paper_sweep("t2_renderer"))
    s.update(V.RENDERER)
    s.update(SMALL)
    # the paper's renderer is ego_ball; Doom has no ball -> ego-only RoPE (+ the no-RoPE control)
    s["arm"] = {
        "ego_rope": {
            "wandb.name": "vizdoom-p1-renderer-ego_rope",
            f"{CFG}.state_position_rope_ego_only": True,
        },
    }
    s["wandb.group"] = "vizdoom_p1"
    _pilot_paths(s, PILOT_STATS)
    return grid(
        __file__, V.torchrun("scripts/train_video_neural_renderer.py"), s, log_dir=f"{LOG}/renderer"
    )


def dswm():
    s = _common(_paper_sweep("t3_dswm"))
    s.update(V.DSWM)
    s.update(SMALL)
    s[f"{CFG}.state_hidden_dim"] = 512
    s["arm"] = {"rel_rope": {**s["arm"]["rel_rope"], "wandb.name": "vizdoom-p1-dswm-rel_rope"}}
    s["run.batch_size"] = 3
    s["dataset.omit_replays"] = False  # no goal replays in Doom
    # in-training rollouts: 256 clips instead of 2048 (the formal numbers come from the eval sweep)
    s["metrics.n_frames"] = 256 * s["metrics.rollout_generate"]
    s["wandb.group"] = "vizdoom_p1"
    _pilot_paths(s, PILOT_STATS)
    return grid(__file__, V.torchrun("scripts/train_dual_stream.py"), s, log_dir=f"{LOG}/dswm")


EXPERIMENT_GRID = stage(
    "VIZDOOM_STAGE", {"vwm": vwm, "transition": transition, "renderer": renderer, "dswm": dswm}
)()

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
