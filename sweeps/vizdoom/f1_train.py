"""App. L.2, Table 19: trains the ViZDoom VWM, SCWM (transition + renderer) and DSWM at the paper's sizes.

Inputs:  vizdoom_v1, the Doom codec and its latents.
Outputs: <run>/checkpoint-<step>/ per model.
Compute: 1 node per model; 100k steps (video models), 50k (transition).

Paper recipes (t1_vwm, t2_transition, t2_renderer, t3_dswm) + _vizdoom.py overrides, at the paper's
model sizes (VWM 2048 x 16 ~1.2B; renderer 1536 x 16; DSWM 1600 x 16 + state 512 ~1.22B; transition
1024 x 10), with three deviations, all budget: one node (batch 3 x 8) instead of two (3 x 16) for the
video models, 100k steps instead of 250k, and the transition model at batch 96 (Doom's ~31 entity
tokens a frame do not fit 288) for 50k steps, the paper's count. Renderer: ego-only RoPE (no ball).

    VIZDOOM_STAGE=vwm|transition|renderer|dswm uv run python sweeps/vizdoom/f1_train.py cmd|submit
"""

import copy
import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
import _vizdoom as V
from _paper import CFG, grid, run_dir, stage, transition_schedule

CODEC = V.FULL_CODEC
# vizdoom_v1's latents under the final Doom codec: p0_latents.py's train run (VIZDOOM_FULL_LATENTS
# overrides it).
LATENTS = os.environ.get("VIZDOOM_FULL_LATENTS") or run_dir(
    importlib.import_module("p0_latents").EXPERIMENT_GRID, split="train"
)
STATS = f"{V.VIZDOOM_DATA}/physical_state_stats_vizdoom_v1_s1.safetensors"
STATS_10FPS = f"{V.VIZDOOM_DATA}/physical_state_stats_vizdoom_v1_s2.safetensors"
INDEX = {
    f"dataset.{s}_webdataset_index": f"{V.VIZDOOM_DATA}/vizdoom_v1_{s}/index.json"
    for s in ("train", "val", "test")
}
LOG = f"{V.LOG_ROOT}/f1_train"
STEPS = 100_000


def _paper_sweep(name: str) -> dict:
    return copy.deepcopy(importlib.import_module(name).sweep)


def _paths(s: dict, stats: str) -> dict:
    s.update(INDEX)
    for k in list(s):
        if k.endswith(".codec_checkpoint"):
            s[k] = CODEC
        if k.endswith(".stats_path"):
            s[k] = stats
    return s


def _video(s: dict) -> dict:
    s["run.steps"] = STEPS + 1
    s["metrics.metrics_first"] = False
    s["run.output_dir"] = "{{launcheon.exp.log_dir}}"
    s["dataset.train_latents_dir"] = LATENTS
    s["wandb.group"] = "vizdoom_f1"
    return s


def vwm():
    s = _video(_paper_sweep("t1_vwm"))
    s.update(V.VWM)
    s["arm"] = {"vwm_1b": {"wandb.name": "vizdoom-f1-vwm-1b", f"{CFG}.hidden_dim": 2048}}
    _paths(s, STATS)
    return grid(__file__, V.torchrun("scripts/train_world_model.py"), s, log_dir=f"{LOG}/vwm")


def transition():
    s = _paper_sweep("t2_transition")
    s.update(V.TRANSITION)
    s.update(transition_schedule(steps=50_000, batch=96))
    s["arm"] = {
        "tf_delta": {**s["arm"]["tf_delta"], "wandb.name": "vizdoom-f1-transition-tf_delta"}
    }
    s["run.output_dir"] = "{{launcheon.exp.log_dir}}"
    s["wandb.group"] = "vizdoom_f1"
    _paths(s, STATS_10FPS)
    return grid(
        __file__,
        V.torchrun("scripts/train_physical_world_model.py"),
        s,
        log_dir=f"{LOG}/transition",
    )


def renderer():
    s = _video(_paper_sweep("t2_renderer"))
    s.update(V.RENDERER)
    s["arm"] = {
        "ego_rope": {
            "wandb.name": "vizdoom-f1-renderer-ego_rope",
            f"{CFG}.state_position_rope_ego_only": True,
        }
    }
    _paths(s, STATS)
    return grid(
        __file__, V.torchrun("scripts/train_video_neural_renderer.py"), s, log_dir=f"{LOG}/renderer"
    )


def dswm_sweep() -> dict:
    """The full-size DSWM recipe (shared with the supervision sweep)."""
    s = _video(_paper_sweep("t3_dswm"))
    s.update(V.DSWM)
    s["arm"] = {"rel_rope": {**s["arm"]["rel_rope"], "wandb.name": "vizdoom-f1-dswm-rel_rope"}}
    s["dataset.omit_replays"] = False
    s["metrics.n_frames"] = 256 * s["metrics.rollout_generate"]
    return _paths(s, STATS)


def dswm():
    return grid(
        __file__, V.torchrun("scripts/train_dual_stream.py"), dswm_sweep(), log_dir=f"{LOG}/dswm"
    )


EXPERIMENT_GRID = stage(
    "VIZDOOM_STAGE", {"vwm": vwm, "transition": transition, "renderer": renderer, "dswm": dswm}
)()

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
