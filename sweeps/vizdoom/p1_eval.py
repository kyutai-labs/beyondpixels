"""App. L.2, Table 19: the Table 1 protocol on ViZDoom (VIZDOOM_SCALE=pilot for the pilot).

Inputs:  the released ViZDoom models (_vizdoom.CHECKPOINTS), or f1_train.py's / p1_train.py's runs.
Outputs: <run>/results.json(l).
Compute: 1 node per job, ~1 h.

240 fixed windows (60 test episodes x 4, scripts/build_vizdoom_eval_clips.py), 80 frames of context,
240 frames unrolled, gFID / gFVD / gFDD / DINO drift / gPSNR, state errors for the SCWM and DSWM;
seeds 0-2. The VWM and the SCWM (tf_delta transition + ego-RoPE renderer) run
eval_physical_wm_renderer.py like t1_eval.py; the renderer on ground-truth states (Table 2 left's
protocol) is the SCWM's ceiling; the DSWM runs eval_dual_stream_noise_sweep.py like t1_dswm_eval.py
(frame re-noise 0, state re-noise 0 and the paper's 0.3).

    VIZDOOM_EVAL_STAGE=scwm|dswm uv run python sweeps/vizdoom/p1_eval.py cmd|submit
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
import _vizdoom as V
from _paper import CKPT_SOURCE, EVAL_SEEDS, grid, stage

# VIZDOOM_SCALE=full (default) scores the full-size models (final codec, full-set stats and test
# index): the released ones (V.CHECKPOINTS), or f1_train.py's runs under PAPER_CKPTS=retrained.
# VIZDOOM_SCALE=pilot scores p1_train.py's runs.
FULL = os.environ.get("VIZDOOM_SCALE", "full") == "full"
if FULL:
    from f1_train import CODEC as PILOT_CODEC
    from f1_train import INDEX as PILOT_INDEX
    from f1_train import STATS as PILOT_STATS

    _DEF = dict(
        clips=f"{V.VIZDOOM_DATA}/eval_clips_test_320.json",
        train=f"{V.LOG_ROOT}/f1_train",
        step=100_000,
        tstep=50_000,
        log=f"{V.LOG_ROOT}/f1_eval",
        per_map=f"{V.VIZDOOM_DATA}/eval_clips_per_map/vizdoom_v1_test_{{m}}.json",
    )
else:
    from p1_train import PILOT_CODEC, PILOT_INDEX, PILOT_STATS

    _DEF = dict(
        clips=f"{V.VIZDOOM_DATA}/eval_clips_pilot_test_320.json",
        train=f"{V.LOG_ROOT}/p1_train",
        step=40_000,
        tstep=20_000,
        log=f"{V.LOG_ROOT}/p1_eval",
        per_map=f"{V.VIZDOOM_DATA}/eval_clips_per_map/vizdoom_v1pilot_test_{{m}}.json",
    )
CLIPS = os.environ.get("VIZDOOM_CLIPS", _DEF["clips"])


def _protocol() -> str:
    """The Doom protocol, pointed at the pilot's test split, codec and stats."""
    out = []
    for o in V.PROTOCOL:
        k, _, v = o.partition("=")
        if k.endswith(".codec_checkpoint"):
            v = PILOT_CODEC
        elif k.endswith(".stats_path"):
            v = PILOT_STATS
        out.append(f"{k}={v}")
    out.append(f"dataset.test_webdataset_index={PILOT_INDEX['dataset.test_webdataset_index']}")
    return " ".join(f"--override {o}" for o in out)


TRAIN = os.environ.get("VIZDOOM_P1_DIR", _DEF["train"])
STEP = int(os.environ.get("VIZDOOM_EVAL_STEP", _DEF["step"]))
TSTEP = int(os.environ.get("VIZDOOM_EVAL_TSTEP", _DEF["tstep"]))
LOG = os.environ.get("VIZDOOM_EVAL_LOG", _DEF["log"])


def _run(model: str, step: int) -> str:
    if FULL and CKPT_SOURCE == "paper":
        return V.CHECKPOINTS[model]
    runs = sorted(Path(f"{TRAIN}/{model}").glob("*/.launcheon.json"))
    assert len(runs) == 1, f"{len(runs)} runs under {TRAIN}/{model}"
    return f"{runs[0].parent}/checkpoint-{step}"


def scwm():
    renderer = _run("renderer", STEP)
    sweep = {
        "output-dir": "{{launcheon.exp.log_dir}}",
        "clips": CLIPS,
        "arm": {
            "vwm": {
                "checkpoint": _run("vwm", STEP),
                "video-wm": True,
                "wandb-name": f"vizdoom-{'f1' if FULL else 'p1'}-eval-vwm",
            },
            "scwm": {
                "checkpoint": renderer,
                "wm-checkpoint": _run("transition", TSTEP),
                "actions": "ego",
                "wandb-name": f"vizdoom-{'f1' if FULL else 'p1'}-eval-scwm",
            },
            "gt_renderer": {
                "checkpoint": renderer,
                "wandb-name": f"vizdoom-{'f1' if FULL else 'p1'}-eval-gt_renderer",
            },
        },
        "seed": EVAL_SEEDS,
        "wandb-group": "vizdoom_p1_eval",
    }
    # VIZDOOM_EVAL_ARMS=a,b scores only those arms (e.g. the renderer before the VWM has finished);
    # each arm is its own experiment, so later arms add to the same log dir.
    if os.environ.get("VIZDOOM_EVAL_ARMS"):
        sweep["arm"] = {
            k: v for k, v in sweep["arm"].items() if k in os.environ["VIZDOOM_EVAL_ARMS"].split(",")
        }
    cmd = V.torchrun("scripts/eval_physical_wm_renderer.py") + " " + _protocol()
    return grid(
        __file__,
        cmd,
        sweep,
        argparse=True,
        log_dir=f"{LOG}/scwm"
        + (
            f"_{os.environ['VIZDOOM_EVAL_ARMS'].replace(',', '_')}"
            if os.environ.get("VIZDOOM_EVAL_ARMS")
            else ""
        ),
    )


def dswm():
    sweep = {
        "output": "{{launcheon.exp.log_dir}}/results.jsonl",
        "clips": CLIPS,
        "noise-levels": 0.0,
        "state-noise-levels": "0 0.3",
        "arm": {"dswm": {"checkpoint": _run("dswm", STEP)}},
        "seed": EVAL_SEEDS,
    }
    cmd = V.torchrun("scripts/eval_dual_stream_noise_sweep.py") + " " + _protocol()
    return grid(__file__, cmd, sweep, argparse=True, log_dir=f"{LOG}/dswm")


def floor():
    """The pilot codec's reconstruction floor on the same 240 windows (eval_codec_floor.py; the
    pilot DSWM checkpoint only provides its codec): whole-clip and streamed-window decode."""
    sweep = {
        "output": "{{launcheon.exp.log_dir}}/results.jsonl",
        "checkpoint": _run("dswm", STEP),
        "decode": ["whole", "window"],
        "clips": CLIPS,
    }
    cmd = V.torchrun("scripts/eval_codec_floor.py") + " " + _protocol()
    return grid(__file__, cmd, sweep, argparse=True, log_dir=f"{LOG}/floor")


MAPS = [
    "map01",
    "map02",
    "map04",
    "map05",
    "map06",
    "map07",
    "map08",
    "map09",
    "map10",
    "map13",
    "map14",
    "map15",
    "map17",
    "map25",
]
PER_MAP = os.environ.get("VIZDOOM_PER_MAP_CLIPS", _DEF["per_map"])


def permap_renderer():
    """Where does the renderer lose to the codec? The renderer on ground-truth states, per map
    (24 windows each, seed 0; compare with permap_floor on the same windows - small-sample FIDs are
    biased up, so only the per-map gap renderer - floor is read)."""
    sweep = {
        "output-dir": "{{launcheon.exp.log_dir}}",
        "checkpoint": _run("renderer", STEP),
        "arm": {
            m: {"clips": PER_MAP.format(m=m), "wandb-name": f"vizdoom-permap-renderer-{m}"}
            for m in MAPS
        },
        "seed": 0,
        "wandb-group": "vizdoom_p1_eval",
    }
    cmd = V.torchrun("scripts/eval_physical_wm_renderer.py") + " " + _protocol()
    return grid(
        __file__,
        cmd,
        sweep,
        argparse=True,
        log_dir=f"{LOG}/permap_renderer",
    )


def permap_floor():
    sweep = {
        "output": "{{launcheon.exp.log_dir}}/results.jsonl",
        "checkpoint": _run("dswm", STEP),
        "decode": "whole",
        "arm": {m: {"clips": PER_MAP.format(m=m)} for m in MAPS},
    }
    cmd = V.torchrun("scripts/eval_codec_floor.py") + " " + _protocol()
    return grid(__file__, cmd, sweep, argparse=True, log_dir=f"{LOG}/permap_floor")


def slices():
    """Renderer on ground-truth states and the codec floor, gFID per 60-frame slice of the 240
    generated frames (3.4 s each): does the renderer's gap to the codec grow with distance from the
    real-video context (geometry it has to remember) or is it there from the first frames?"""
    renderer = _run("renderer", STEP)
    sweep = {
        "output-dir": "{{launcheon.exp.log_dir}}",
        "clips": CLIPS,
        "arm": {
            "gt_renderer": {"checkpoint": renderer, "wandb-name": "vizdoom-slices-gt_renderer"}
        },
        "seed": 0,
        "wandb-group": "vizdoom_p1_eval",
    }
    cmd = (
        V.torchrun("scripts/eval_physical_wm_renderer.py")
        + " "
        + _protocol()
        + " --override +metrics.gfid_slice_frames=60"
    )
    return grid(__file__, cmd, sweep, argparse=True, log_dir=f"{LOG}/slices")


EXPERIMENT_GRID = stage(
    "VIZDOOM_EVAL_STAGE",
    {
        "slices": slices,
        "scwm": scwm,
        "dswm": dswm,
        "floor": floor,
        "permap_renderer": permap_renderer,
        "permap_floor": permap_floor,
    },
)()

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
