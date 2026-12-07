"""App. F, Table 10: self-forcing with distribution matching (DMD) for the VWM.

Inputs:  vwm_seeds.py's seed-1234 250k checkpoint.
Outputs: <run>/checkpoint-6000/.
Compute: 2 nodes, 6k iterations.

Self Forcing with distribution matching for the VWM (scripts/train_world_model_dmd.py,
world_model.self_forcing_dmd), after the cheaper context-mode fine-tune (sf_dswm_vwm.py arm vwm)
collapsed the VWM (in-training gFVD 96 -> 510: real frames as targets after a self-generated
history teach a video-only model to jump back to the recording).

Parent: the VWM retrained at seed 1234 (training seed A), 250k. Generator, teacher and fake
score all start from it. 8 latent frames (0.8 s) rolled out after a real prompt of >= 8 frames;
5 fake-score updates per generator update; lr 2e-6 (generator) / 4e-7 (fake), Self Forcing's.
6k iterations (1.2k generator updates), batch 1 x 16 GPUs; generator EMA 0.99. The serving
sampler is unchanged (10 Euler steps, cache re-noise 0), so the Table 1 eval applies as is.
"""

import vwm_seeds
from _paper import grid, parent, torchrun

PARENT = f"{parent('vwm_seed1234')}/checkpoint.pth"

flags = {k: v for k, v in vwm_seeds.sweep.items() if k != "arm"}
flags |= {k: v for k, v in vwm_seeds.sweep["arm"]["seed1234"].items() if k != "wandb.name"}
for drop in (
    "run.steps",
    "run.checkpoint_keep_permanent_every",
    "wandb.group",
    "optim.optimizer.lr",
):
    flags.pop(drop, None)

sweep = {
    **flags,
    "run.batch_size": 1,
    "run.steps": 6001,
    "run.checkpoint_keep_permanent_every": "50%",
    "optim.model_ema_decay": 0.99,
    # Generator + fake score with AdamW states and a bf16 teacher fill an 80 GB GPU; the fake
    # score's training forward (train mode, no kv cache) is checkpointed.
    "model.architecture.config.activation_checkpointing": True,
    "+dmd.parent": PARENT,
    "+dmd.steps": 8,
    "+dmd.min_prompt": 8,
    "+dmd.lr_gen": 2e-6,
    "+dmd.lr_fake": 4e-7,
    "+dmd.fake_per_gen": 5,
    "+dmd.clip": 10.0,
    "arm": {"vwm_dmd": {"wandb.name": "sf-dmd-vwm-seed1234-k8"}},
    "wandb.group": "paper_self_forcing",
}

EXPERIMENT_GRID = grid(__file__, torchrun("scripts/train_world_model_dmd.py"), sweep, num_nodes=2)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
