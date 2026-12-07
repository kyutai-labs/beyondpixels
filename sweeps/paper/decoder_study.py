"""Table 8 (decoder, Rocket League rows): the GAN fine-tune of the codec decoder.

Reproduces the Rocket League rows of the decoder table: the codec floor, the renderer on
ground-truth states, the SCWM and the VWM, each through the original decoder, the GAN decoder and
the no-GAN control. (The DSWM rows: t1_dswm_eval.py with --decoder-checkpoint; ViZDoom:
sweeps/vizdoom/decoder_doom.py.) Run the stages in order (FID_STAGE):

    decoder       train the GAN decoders (scripts/finetune_decoder_gan.py): `gan` (L1 + LPIPS +
                  hinge GAN) and `gan_noise` (+ latent-noise augmentation, the paper's), 1 node each
    decoder_ctrl  the no-GAN control at the same schedule
    sampler       real renderer guidance (`--cfg-scale` 1.5 / 2 / 3; see sampler_sweep_scwm_vwm.py)
                  and VWM sampler knobs (temperature, schedule shift, raw weights), seeds 0, 1
    codec         the codec floor through the original decoder (eval_codec_floor.py)
    dec_floor     the codec floor through every decoder checkpoint on disk
    fixes         the models through the decoders named in FID_DECODERS (name=checkpoint, comma
                  separated; default: the released one, gan_noise=hf:codec_gan_decoder);
                  FID_MODELS (default vwm,scwm,gt) and FID_SEEDS (default 0)

Inputs: the Table 1 checkpoints (PAPER_CHECKPOINTS) and the corpus latents. Outputs: results.json
/ results.jsonl per run under LOG_ROOT/decoder_study/<stage>/. Compute: a decoder fine-tune is
~2 h for 6k steps on one 8-GPU node; each eval run ~1 GPU-node-hour.
"""

import os

from _paper import _HEADER, LOG_ROOT, checkpoint, grid, stage, torchrun

OUT = f"{LOG_ROOT}/decoder_study"
RENDERER = checkpoint("renderer_ego_ball_rope")
TRANSITION = checkpoint("transition_tf_delta")
VWM = checkpoint("vwm")
DSWM = checkpoint("dswm_rel_rope")  # only provides the codec to eval_codec_floor.py

EVAL = torchrun("scripts/eval_physical_wm_renderer.py")
CODEC = torchrun("scripts/eval_codec_floor.py")
COMMON = {"output-dir": "{{launcheon.exp.log_dir}}", "wandb-mode": "offline"}
CODEC_COMMON = {"output": "{{launcheon.exp.log_dir}}/results.jsonl", "checkpoint": DSWM}


def _grid(name, cmd, sweep):
    return grid(name, cmd, sweep, num_nodes=1, argparse=True, log_dir=f"{OUT}/{name}")


def _decoder_grid(arms: dict):
    """The decoder fine-tunes (scripts/finetune_decoder_gan.py), resumable."""
    return grid(
        "decoder",
        torchrun("scripts/finetune_decoder_gan.py"),
        {"out": "{{launcheon.exp.log_dir}}", "steps": 6000, "arm": arms},
        num_nodes=1,
        argparse=True,
        log_dir=f"{OUT}/decoder",
        slurm_header=_HEADER + "\n#SBATCH --requeue\n#SBATCH --time=24:00:00",
    )


def _decoder_checkpoints() -> dict[str, str]:
    """name -> checkpoint dir of every decoder fine-tune checkpoint on disk (arm_step)."""
    import json
    from pathlib import Path

    out = {}
    for meta in sorted(Path(f"{OUT}/decoder").glob("*/.launcheon.json")):
        kw = json.loads(meta.read_text())["cli_flags"]["kwargs"]
        arm = (
            "gan_noise"
            if kw.get("latent-noise")
            else ("gan" if float(kw.get("w-gan", 0)) > 0 else "nogan")
        )
        for ck in sorted(meta.parent.glob("checkpoint-*/checkpoint.pth")):
            out[f"{arm}_{ck.parent.name.split('-')[1]}"] = str(ck.parent)
    return out


GRIDS = {
    "decoder": _decoder_grid(
        {"gan": {"w-gan": 0.1}, "gan_noise": {"w-gan": 0.1, "latent-noise": 0.5}}
    ),
    "decoder_ctrl": _decoder_grid({"nogan": {"w-gan": 0.0}}),
    "sampler": _grid(
        "sampler",
        EVAL,
        {
            **COMMON,
            "clips": "test",
            "arm": {
                **{
                    f"vwm_{k}": {"checkpoint": VWM, "video-wm": True, **v}
                    for k, v in {
                        "temp0.9": {"temperature": 0.9},
                        "temp0.8": {"temperature": 0.8},
                        "shift3": {"schedule": "shift3"},
                        "shift0.5": {"schedule": "shift0.5"},
                        "noema2": {"no-ema": True},
                    }.items()
                },
                **{
                    f"scwm_{k}": {
                        "checkpoint": RENDERER,
                        "wm-checkpoint": TRANSITION,
                        "actions": "ego",
                        **v,
                    }
                    for k, v in {
                        "cfg1.5": {"cfg-scale": 1.5},
                        "cfg2": {"cfg-scale": 2.0},
                        "cfg3": {"cfg-scale": 3.0},
                        "temp0.9": {"temperature": 0.9},
                        "shift3": {"schedule": "shift3"},
                    }.items()
                },
            },
            "seed": [0, 1],
        },
    ),
    "codec": _grid(
        "codec",
        CODEC,
        {
            **CODEC_COMMON,
            "arm": {
                "test_whole": {"clips": "test", "decode": "whole"},
                "test_win16": {"clips": "test", "decode": "window", "decoder-context": 16},
            },
        },
    ),
    "dec_floor": _grid(
        "dec_floor",
        CODEC,
        {
            **CODEC_COMMON,
            "clips": "test",
            "decode": "window",
            "decoder-context": 16,
            "arm": {k: {"decoder-checkpoint": v} for k, v in _decoder_checkpoints().items()}
            or {"none": {}},
        },
    ),
    "fixes": _grid(
        "fixes",
        EVAL,
        {
            **COMMON,
            "clips": "test",
            "arm": {
                f"{m}_{name}": {**margs, "decoder-checkpoint": ck}
                for name, ck in (
                    x.split("=", 1)
                    for x in os.environ.get("FID_DECODERS", "gan_noise=hf:codec_gan_decoder").split(
                        ","
                    )
                    if x
                )
                for m, margs in {
                    "vwm": {"checkpoint": VWM, "video-wm": True},
                    "scwm": {"checkpoint": RENDERER, "wm-checkpoint": TRANSITION, "actions": "ego"},
                    "gt": {"checkpoint": RENDERER},
                }.items()
                if m in os.environ.get("FID_MODELS", "vwm,scwm,gt").split(",")
            }
            or {"none": {}},
            "seed": [int(x) for x in os.environ.get("FID_SEEDS", "0").split(",")],
        },
    ),
}

EXPERIMENT_GRID = stage("FID_STAGE", GRIDS)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
