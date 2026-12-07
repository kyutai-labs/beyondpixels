"""The ViZDoom (second-domain) path through the paper's trainers and evals, as hydra overrides.

Every key here is what a paper recipe (sweeps/paper/*.py) needs on top of its own sweep dict to
read the ViZDoom data instead of Rocket Science. Nothing else changes in the trainers: the state
schema, the native frame clock and the codec frame size come from these keys.

    dataset:  vizdoom_v1 (packages/training/config/dataset/vizdoom_v1.yaml): state_schema
              vizdoom_v1, nominal_fps 20 (17.5 fps read as 20), 1 perspective,
              the 14 curated maps, render 288 x 384 (4:3, a 9 x 12 latent grid)
    models:   state_schema vizdoom_v1, n_players 9 (player SLOTS; the ego is slot 0), no excluded
              fields, the codec run at 288 x 384, Doom state statistics, 11 action buttons

Paths come from the environment (defaults under _paper's DATA_ROOT / CKPT_ROOT / LOG_ROOT):

    VIZDOOM_DATA          the vizdoom_v1 dataset root (splits, state stats, eval clips)
    VIZDOOM_CODEC         the codec the Doom codec is fine-tuned from (default: the paper codec)
    VIZDOOM_FULL_CODEC    the final Doom codec (s0_codec_ft.py, 30k steps)
    VIZDOOM_FULL_LATENTS  its latents of vizdoom_v1 (default: p0_latents.py's train run)

Released models: CHECKPOINTS (the release keys vizdoom/{vwm,transition,renderer,dswm}: downloaded
from huggingface.co/kyutai/{SCWM,DSWM,VWM} on first use, or read from $CKPT_ROOT/vizdoom/).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
import _paper  # noqa: E402
from _paper import python, torchrun  # noqa: E402, F401

CFG = "model.architecture.config"
VIZDOOM_DATA = os.environ.get("VIZDOOM_DATA", f"{_paper.DATA_ROOT}/vizdoom_v1")
# Like the paper: stride-1 deltas (v7) for the renderer and the DSWM, stride-2 (v8_10fps) for the
# transition model, which runs at every other frame (sweeps/vizdoom/stats.sh writes both).
STATS = os.environ.get(
    "VIZDOOM_STATS", f"{VIZDOOM_DATA}/physical_state_stats_vizdoom_v1_s1.safetensors"
)
STATS_10FPS = os.environ.get(
    "VIZDOOM_STATS_10FPS", f"{VIZDOOM_DATA}/physical_state_stats_vizdoom_v1_s2.safetensors"
)
#: Default: the paper's Rocket League codec run at 288 x 384; a Doom fine-tune replaces it.
CODEC = os.environ.get("VIZDOOM_CODEC", _paper.CODEC)
FULL_CODEC = os.environ.get("VIZDOOM_FULL_CODEC", _paper.release("vizdoom/codec"))
LOG_ROOT = f"{_paper.LOG_ROOT}/vizdoom"
#: The released full-size models (f1_train.py), as release references (_paper.release).
#: p1_eval.py scores these by default; PAPER_CKPTS=retrained scores your f1_train.py runs.
CHECKPOINTS = {m: _paper.release(f"vizdoom/{m}") for m in ("vwm", "transition", "renderer", "dswm")}
#: The released transition-model width ladder of App. L.3 (rl_ladder.py; w1024 is f1_train's).
LADDER = {
    **{w: _paper.release(f"vizdoom/transition_ladder_w{w}") for w in (256, 512, 1472, 2048)},
    1024: CHECKPOINTS["transition"],
}
HEIGHT, WIDTH = 288, 384
N_SLOTS = 9
N_BUTTONS = 11

DATASET = {"dataset": "vizdoom_v1"}

_STATE = {
    f"{CFG}.state_schema": "vizdoom_v1",
    f"{CFG}.n_players": N_SLOTS,
    # game.time ticks by exactly 1/17.5 s a frame: a zero-variance step that would dominate the
    # relative (delta-whitened) state losses, and Doom's HUD shows no clock. Dropped everywhere.
    f"{CFG}.exclude_physical_states": "[game.time]",
    f"{CFG}.stats_path": STATS,
}

#: scripts/train_world_model.py (on top of t1_vwm's sweep)
VWM = {
    **DATASET,
    f"{CFG}.codec_checkpoint": CODEC,
    f"{CFG}.video.height": HEIGHT,
    f"{CFG}.video.width": WIDTH,
    # the in-training rollout metrics' state layout (radar panels only)
    "metrics.exclude_physical_states": "[game.time]",
}

#: scripts/train_physical_world_model.py (on top of t2_transition's sweep)
TRANSITION = {
    **DATASET,
    **_STATE,
    f"{CFG}.action_dim": N_BUTTONS,
    f"{CFG}.stats_path": STATS_10FPS,
    # its in-training eval jobs score through the RL renderer; Doom's are run with t1-style evals
    "metrics.downstream_eval": False,
}

#: scripts/train_video_neural_renderer.py (on top of t2_renderer's sweep). Doom has no ball: the
#: paper's ego_ball arm becomes ego-only RoPE (state_position_rope_ball must stay off).
RENDERER = {
    **DATASET,
    **_STATE,
    f"{CFG}.codec_checkpoint": CODEC,
    f"{CFG}.video_size": f"[{HEIGHT},{WIDTH}]",
}

#: scripts/train_dual_stream.py (on top of t3_dswm's / supervision_sweep's sweep)
DSWM = {
    **DATASET,
    **_STATE,
    f"{CFG}.codec_checkpoint": CODEC,
    f"{CFG}.video_size": f"[{HEIGHT},{WIDTH}]",
}

#: --override arguments of the eval scripts (eval_physical_wm_renderer.py,
#: eval_dual_stream_noise_sweep.py, eval_codec_floor.py): the protocol they compose from the
#: renderer's training config, pointed at the Doom test split and layout.
PROTOCOL = [
    "dataset=vizdoom_v1",
    f"{CFG}.state_schema=vizdoom_v1",
    f"{CFG}.n_players={N_SLOTS}",
    f"{CFG}.exclude_physical_states=[game.time]",
    f"{CFG}.stats_path={STATS}",
    f"{CFG}.codec_checkpoint={CODEC}",
    f"{CFG}.video_size=[{HEIGHT},{WIDTH}]",
]
