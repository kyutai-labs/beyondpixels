"""Step 0 (every video model): trains the frozen-DINOv3 codec.

Inputs:  the corpus video (DATA_ROOT).
Outputs: <run>/checkpoint-250000/ (released as `codec`).
Compute: 1 node (8 GPUs), 250k steps.

A frozen DINOv3-L/16 encoder with a light projector, and a decoder trained from scratch
(`raev2_codec_tdown`): 32x spatial and 2x temporal compression, so a 512x288 clip at 20 fps
becomes 16x9 latents at 10 fps. 250k steps on one 8-GPU node.

The paper's models were trained against the original checkpoint (_paper.CODEC). Only rerun
this to rebuild everything from scratch; then encode the corpus with s0_latents.py.
"""

from _paper import DATASET, grid, torchrun

sweep = {
    "run.output_dir": "{{launcheon.exp.log_dir}}",
    "run.seed": 30,
    "run.steps": 250_001,
    "run.compile": True,
    "run.checkpoint_keep_permanent_every": "50%",
    "run.checkpoint_every": "5%",
    "validation.downstream_val_every": "5%",
    "validation.val_every": "2%",
    "run.log_every": "1%",
    "dataset": DATASET,
    "arm": {"rae_tdown": {"wandb.name": "paper-codec-rae-tdown", "model": "raev2_codec_tdown"}},
    "optim.optimizer.lr": 2e-4,
    "optim.optimizer.weight_decay": 0.0,
    "optim.scheduler.warmup_steps": 1000,
    "optim.scheduler.decay_steps": 249_000,
    "optim.model_ema_decay": 0.0,
    "wandb.group": "paper_s0_codec",
}

EXPERIMENT_GRID = grid(__file__, torchrun("scripts/train_codec.py"), sweep, num_cpus_per_gpu=16)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
