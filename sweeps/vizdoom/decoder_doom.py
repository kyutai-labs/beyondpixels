"""Table 8 (decoder, ViZDoom rows): the models and the codec floor through the Doom GAN decoder.

Inputs:  f1_train.py's models, the Doom GAN decoder (scripts/finetune_decoder_gan.py).
Outputs: <run>/results.json(l).
Compute: 1 node per job, ~1 h.

The decoder study on ViZDoom: the full-size Doom models (f1_train) and the final Doom codec's floor,
decoded through the GAN-fine-tuned decoder (scripts/finetune_decoder_gan.py, FID_DOOM_DECODER) and,
for the floor, through the original one. Same protocol and clips as f1_eval (p1_eval.py with
VIZDOOM_SCALE=full).

    FID_DOOM_STAGE=floor|models|dswm FID_DOOM_DECODER=<ckpt> \
        uv run python sweeps/vizdoom/decoder_doom.py cmd|submit
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("VIZDOOM_SCALE", "full")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
import _vizdoom as V  # noqa: E402
import p1_eval as P  # noqa: E402
from _paper import EVAL_SEEDS, grid  # noqa: E402

LOG = f"{V.LOG_ROOT}/decoder_doom/" + os.environ.get("FID_DOOM_TAG", "dec")
DEC = os.environ.get("FID_DOOM_DECODER", f"{V.FULL_CODEC}_gan_decoder")
if not DEC:
    # An empty decoder would silently score the original decoder under the "gan" arm names.
    raise SystemExit("FID_DOOM_DECODER is empty: set it to the GAN decoder checkpoint")
SEEDS = [int(s) for s in os.environ.get("FID_SEEDS", ",".join(map(str, EVAL_SEEDS))).split(",")]


def floor():
    sweep = {
        "output": "{{launcheon.exp.log_dir}}/results.jsonl",
        "checkpoint": P._run("dswm", 100_000),  # only provides the (final) codec
        "clips": P.CLIPS,
        "arm": {
            "orig_whole": {"decode": "whole"},
            "orig_window": {"decode": "window"},
            "gan_whole": {"decode": "whole", "decoder-checkpoint": DEC},
            "gan_window": {"decode": "window", "decoder-checkpoint": DEC},
        },
    }
    cmd = V.torchrun("scripts/eval_codec_floor.py") + " " + P._protocol()
    return grid("floor", cmd, sweep, argparse=True, log_dir=f"{LOG}/floor")


def models():
    renderer = P._run("renderer", P.STEP)
    arms = {
        "gt_renderer": {"checkpoint": renderer},
        "scwm": {
            "checkpoint": renderer,
            "wm-checkpoint": P._run("transition", P.TSTEP),
            "actions": "ego",
        },
        "vwm": {"checkpoint": P._run("vwm", P.STEP), "video-wm": True},
    }
    keep = os.environ.get("FID_DOOM_ARMS")
    arms = {
        k: v | {"decoder-checkpoint": DEC, "wandb-mode": "offline"}
        for k, v in arms.items()
        if not keep or k in keep.split(",")
    }
    sweep = {
        "output-dir": "{{launcheon.exp.log_dir}}",
        "clips": P.CLIPS,
        "arm": arms,
        "seed": SEEDS,
    }
    cmd = V.torchrun("scripts/eval_physical_wm_renderer.py") + " " + P._protocol()
    return grid("models", cmd, sweep, argparse=True, log_dir=f"{LOG}/models")


def dswm():
    step = int(os.environ.get("FID_DOOM_DSWM_STEP", P.STEP))
    sweep = {
        "output": "{{launcheon.exp.log_dir}}/results.jsonl",
        "clips": P.CLIPS,
        "noise-levels": 0.0,
        "state-noise-levels": "0 0.3",
        "arm": {
            "dswm_gan": {"checkpoint": P._run("dswm", step), "decoder-checkpoint": DEC},
            "dswm_orig": {"checkpoint": P._run("dswm", step)},
        },
        "seed": SEEDS,
    }
    cmd = V.torchrun("scripts/eval_dual_stream_noise_sweep.py") + " " + P._protocol()
    return grid("dswm", cmd, sweep, argparse=True, log_dir=f"{LOG}/dswm")


EXPERIMENT_GRID = {"floor": floor, "models": models, "dswm": dswm}[
    os.environ.get("FID_DOOM_STAGE", "floor")
]()

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
