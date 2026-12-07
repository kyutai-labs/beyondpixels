"""App. L.1: fine-tunes the paper codec on Doom frames.

Inputs:  the vizdoom_codec episodes, the paper codec.
Outputs: <run>/checkpoint-30000/ (released as the Doom codec; 15k is the pilot's).
Compute: 1 node, 30k steps.

The RL codec (frozen DINOv3-L/16 + strided-conv projector + ViT-XL decoder) reconstructs Doom
poorly at 288x384: PSNR 16.7, LPIPS 0.60, a hue shift towards the RL palette and illegible HUD
digits. The DINOv3 backbone stays frozen as in the paper; the projector and the
decoder are fine-tuned from the RL checkpoint at Doom's 4:3 frame (288x384, 9x12 latents) on the
codec-only episodes (vizdoom_codec, disjoint from the world-model data). Same losses as the paper
recipe (s0_codec.py); 30k steps instead of 250k from scratch, one node.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
from _paper import grid
from _vizdoom import CODEC as RL_CODEC
from _vizdoom import HEIGHT, LOG_ROOT, WIDTH, torchrun

ENC = "model.architecture.config.encoder"
STEPS = 30_000
sweep = {
    "run.output_dir": "{{launcheon.exp.log_dir}}",
    "run.seed": 30,
    "run.steps": STEPS + 1,
    "run.compile": True,
    "run.finetune_from": RL_CODEC,
    "run.checkpoint_every": "10%",
    "run.checkpoint_keep_permanent_every": "50%",
    # the downstream eval jobs score on the RL corpus: never (an int interval past the last step)
    "validation.downstream_val_every": 10**9,
    # the DINOv3 backbone comes with the fine-tuned checkpoint, not from the pretrained file
    "+model.architecture.require_dino_weights": False,
    "validation.val_every": "5%",
    "run.log_every": "1%",
    "dataset": "vizdoom_codec",
    "model": "raev2_codec_tdown",
    f"{ENC}.video.height": HEIGHT,
    f"{ENC}.video.width": WIDTH,
    "arm": {"ft": {"wandb.name": "vizdoom-codec-ft"}},
    "optim.optimizer.lr": 1e-4,
    "optim.optimizer.weight_decay": 0.0,
    "optim.scheduler.warmup_steps": 500,
    "optim.scheduler.decay_steps": STEPS - 500,
    "optim.model_ema_decay": 0.0,
    "wandb.group": "vizdoom_s0_codec",
}

EXPERIMENT_GRID = grid(
    __file__,
    torchrun("scripts/train_codec.py"),
    sweep,
    num_cpus_per_gpu=16,
    log_dir=f"{LOG_ROOT}/s0_codec_ft",
)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
