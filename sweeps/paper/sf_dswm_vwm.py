"""App. F, Table 10: context-mode self-forcing of the DSWM and the VWM.

Inputs:  dswm_size_matched.py's and vwm_seeds.py's (seed 1234) 250k checkpoints.
Outputs: <run>/checkpoint-10000/ per arm.
Compute: 2 nodes per arm, 10k steps.

Self-forcing for the DSWM and the VWM (training.self_forcing, mode `context`): 10k-step
fine-tunes in which, on half of each batch, 10 latent frames (1 s) of the 40-frame window's
history are the model's own rollout (the serving sampler, Table 1's cache re-noise levels) and
the flow-matching loss is applied to the real frames after it. The SCWM's transition model has
the trained-through counterpart (t5_self_forcing.py, Table 7).

    arm     parent                                                 warm start
    dswm    the size-matched DSWM (dswm_size_matched.py)           its 250k checkpoint
    vwm     the VWM retrained at seed 1234 (vwm_seeds.py)          its 250k checkpoint

Each keeps its parent's recipe (architecture, data, batch 3 x 16 GPUs). Scored with the Table 1
protocol (sf_eval.py)."""

import dswm_size_matched
import vwm_seeds
from _paper import context_self_forcing, grid, parent, recipe, torchrun, trained

DSWM_ARM = dswm_size_matched.ARM
DSWM_PARENT = f"{trained('dswm_size_matched', 250_000, arm=DSWM_ARM)}/checkpoint.pth"
VWM_PARENT = f"{parent('vwm_seed1234')}/checkpoint.pth"


def _parent(sweep: dict, arm: str) -> dict:
    """A parent sweep's flags for one of its arms, the arm's own entries on top."""
    flags = {k: v for k, v in sweep.items() if k != "arm"}
    return flags | {k: v for k, v in sweep["arm"][arm].items() if k != "wandb.name"}


DSWM = _parent(dswm_size_matched.sweep, DSWM_ARM)
VWM = _parent(vwm_seeds.sweep, "seed1234")

dswm = {
    **{
        k: v
        for k, v in DSWM.items()
        if k not in ("run.steps", "run.checkpoint_keep_permanent_every", "wandb.group")
    },
    **recipe(DSWM),
    **context_self_forcing(DSWM, parent_lr=1e-4, steps=10, state_noise_level=0.3, noise_level=0.0),
    "run.finetune_from": DSWM_PARENT,
    "wandb.name": "sf-dswm-size-matched-k10",
    "wandb.group": "paper_self_forcing",
}
vwm = {
    **{
        k: v
        for k, v in VWM.items()
        if k not in ("run.steps", "run.checkpoint_keep_permanent_every", "wandb.group")
    },
    **recipe(VWM),
    **context_self_forcing(VWM, parent_lr=1e-4, steps=10),
    "run.finetune_from": VWM_PARENT,
    "wandb.name": "sf-vwm-seed1234-k10",
    "wandb.group": "paper_self_forcing",
}

GRID_DSWM = grid(
    __file__, torchrun("scripts/train_dual_stream.py"), {"arm": {"dswm": dswm}}, num_nodes=2
)
GRID_VWM = grid(
    __file__, torchrun("scripts/train_world_model.py"), {"arm": {"vwm": vwm}}, num_nodes=2
)
EXPERIMENT_GRIDS = {"dswm": lambda: GRID_DSWM, "vwm": lambda: GRID_VWM}

if __name__ == "__main__":
    import sys

    which = sys.argv.pop(1) if len(sys.argv) > 1 and sys.argv[1] in ("dswm", "vwm") else None
    assert which, "usage: sf_dswm_vwm.py {dswm,vwm} {cmd,submit}"
    (GRID_DSWM if which == "dswm" else GRID_VWM).fire()
