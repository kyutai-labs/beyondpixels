"""App. F, Table 10: self-forcing compared across the three model types (context and DMD).

Inputs:  the Table 1 transition model, dswm_size_matched.py, vwm_seeds.py.
Outputs: <run>/checkpoint-<final>/ per arm.
Compute: 1-2 nodes per arm; context 10k steps, DMD 6k iterations.

Self-forcing, compared fairly across the three model types: does a world model that drifts
in pixels suffer more from its own drift than one that drifts in states?

Two methods (training.self_forcing), each run identically on the SCWM's transition model, the
size-matched DSWM and the VWM (training seed A), each fine-tuned from its Table 1 parent:

    ctx   recorded frames as targets after 8 frames (0.8 s at 10 Hz) of self-generated history,
          on half of each batch, the model's own flow-matching loss. 10k steps, lr 0.3x the
          parent's peak, constant after a 200-step warmup.
    dmd   Self Forcing with distribution matching: 8 frames rolled out after a real prompt,
          gradient through each frame's last sampler step, DMD against the frozen parent and a
          trainable fake score (5 fake updates per generator update, lr 2e-6 / 4e-7, generator
          EMA 0.99). 6k iterations. Shared loop: scripts/_dmd.py.

The paper's own transition-model self-forcing (trained through the rollout, state regression,
t5_self_forcing.py k=8 / k=20) is the third reference row for the SCWM. All arms are scored with
the Table 1 protocol, 3 seeds (sf_compare_eval.py).

    python sweeps/paper/sf_compare.py {ctx_scwm,ctx_dswm,ctx_vwm,dmd_scwm,dmd_dswm} {cmd,submit}

(dmd_vwm is sf_dmd_vwm.py, already run at these settings.)
"""

import sys

import sf_dmd_vwm
import sf_dswm_vwm
import t5_self_forcing
from _paper import checkpoint, grid, recipe, torchrun

K = 8
CTX_STEPS = 10_000
DMD = {k: v for k, v in sf_dmd_vwm.sweep.items() if k.startswith("+dmd.") and k != "+dmd.parent"}
DMD_RUN = {
    "run.steps": sf_dmd_vwm.sweep["run.steps"],
    "optim.model_ema_decay": 0.99,
    "run.checkpoint_keep_permanent_every": "50%",
}


def _ctx_video(base: dict, name: str) -> dict:
    arm = {k: v for k, v in base.items()}
    arm |= {
        "run.self_forcing.steps": K,
        "run.self_forcing.min_prompt": 8,
        "run.steps": CTX_STEPS + 1,
        "optim.scheduler.constant_steps": CTX_STEPS,
        "wandb.name": name,
    }
    return arm


ctx_dswm = _ctx_video(sf_dswm_vwm.dswm, "sfc-ctx-dswm")
ctx_vwm = _ctx_video(sf_dswm_vwm.vwm, "sfc-ctx-vwm")

# The transition model: t5_self_forcing.py's recipe (the tf_delta parent, 32 matches per GPU,
# its fine-tune schedule), the trained-through unroll swapped for the context mode.
_t5 = {
    k: v
    for k, v in t5_self_forcing.sweep.items()
    if k not in ("arm", "run.unroll_weight", "run.unroll_grad")
}
ctx_scwm = _t5 | {
    "self_forcing@run.self_forcing": "context",
    "run.self_forcing.steps": K,
    "run.self_forcing.prob": 0.5,
    "run.self_forcing.min_prompt": 8,
    "run.steps": CTX_STEPS + 1,
    "optim.scheduler.constant_steps": CTX_STEPS,
    "wandb.name": "sfc-ctx-scwm",
    "wandb.group": "paper_self_forcing",
}

dmd_dswm = {
    k: v
    for k, v in sf_dswm_vwm.DSWM.items()
    if k not in ("run.steps", "run.checkpoint_keep_permanent_every", "wandb.group")
}
dmd_dswm |= (
    recipe(sf_dswm_vwm.DSWM)
    | DMD
    | DMD_RUN
    | {
        "run.batch_size": 1,
        "+dmd.parent": sf_dswm_vwm.DSWM_PARENT,
        "+dmd.state_noise_level": 0.3,
        # No in-training rollout metrics: a DSWM metrics pass costs hours; the 3-seed Table 1 eval
        # at the end (sf_compare_eval.py) is the result.
        "+dmd.metrics_every": 10**9,
        "wandb.name": "sfc-dmd-dswm",
        "wandb.group": "paper_self_forcing",
    }
)
dmd_scwm = (
    {k: v for k, v in _t5.items() if k not in ("run.finetune_from",)}
    | DMD
    | DMD_RUN
    | {
        "+dmd.parent": checkpoint("transition_tf_delta"),
        "wandb.name": "sfc-dmd-scwm",
        "wandb.group": "paper_self_forcing",
    }
)
for d in (ctx_scwm, dmd_scwm):
    d.pop("run.self_forcing.mode", None)

TRAINERS = {
    "ctx_scwm": ("scripts/train_physical_world_model.py", ctx_scwm, 1),
    "ctx_dswm": ("scripts/train_dual_stream.py", ctx_dswm, 2),
    "ctx_vwm": ("scripts/train_world_model.py", ctx_vwm, 2),
    "dmd_scwm": ("scripts/train_physical_world_model_dmd.py", dmd_scwm, 1),
    "dmd_dswm": ("scripts/train_dual_stream_dmd.py", dmd_dswm, 2),
}


def make(which: str):
    script, flags, nodes = TRAINERS[which]
    name = flags["wandb.name"]
    sweep = {k: v for k, v in flags.items() if k != "wandb.name"} | {
        "arm": {which: {"wandb.name": name}}
    }
    return grid(__file__, torchrun(script), sweep, num_nodes=nodes)


EXPERIMENT_GRIDS = {which: (lambda which=which: make(which)) for which in TRAINERS}

if __name__ == "__main__":
    which = sys.argv.pop(1) if len(sys.argv) > 1 and sys.argv[1] in TRAINERS else None
    assert which, f"usage: sf_compare.py {{{','.join(TRAINERS)}}} {{cmd,submit}}"
    make(which).fire()
