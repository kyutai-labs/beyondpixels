"""App. F, Table 10: Table 1 protocol on every self-forcing arm at its final step.

Inputs:  sf_compare.py's and sf_dmd_vwm.py's runs.
Outputs: <run>/results.jsonl (DSWM) or <run>/results.json.
Compute: ~16 GPU-h per arm and seed (1 node).

Table 1 protocol, 3 seeds, on every arm of the self-forcing comparison (sf_compare.py and
sf_dmd_vwm.py) at its final step. Arms are found by W&B name; those without a final checkpoint
yet are left out (re-run `submit`; launcheon skips what is done).

    scwm   eval_physical_wm_renderer.py: the paper renderer driven by the fine-tuned transition model
    dswm   eval_dual_stream_noise_sweep.py at frame re-noise 0 / state re-noise 0.3
    vwm    eval_physical_wm_renderer.py --video-wm

    python sweeps/paper/sf_compare_eval.py {scwm,dswm,vwm} {cmd,submit}
"""

import json
import sys
from pathlib import Path

from _paper import EVAL_SEEDS, LOG_ROOT, checkpoint, grid, torchrun

P = Path(LOG_ROOT)
FINAL = {"sfc-ctx": 10_000, "sfc-dmd": 6_000, "sf-dmd-vwm": 6_000}


def arms(kind: str) -> dict:
    found = {}
    for meta in sorted(
        [*P.glob("sf_compare/*/.launcheon.json"), *P.glob("sf_dmd_vwm/*/.launcheon.json")]
    ):
        name = json.loads(meta.read_text())["cli_flags"]["kwargs"]["wandb.name"]
        if not name.endswith(kind) and not (kind == "vwm" and "vwm" in name):
            continue
        step = next(v for k, v in FINAL.items() if name.startswith(k))
        ckpt = meta.parent / f"checkpoint-{step}"
        if ckpt.exists():
            found[name] = str(ckpt)
    return found


def make(kind: str):
    found = arms(kind)
    if not found:
        raise LookupError(f"no {kind} arm has reached its final step yet")
    if kind == "dswm":
        sweep = {
            "output": "{{launcheon.exp.log_dir}}/results.jsonl",
            "clips": "test",
            "noise-levels": 0.0,
            "state-noise-levels": 0.3,
            "arm": {k: {"checkpoint": v} for k, v in found.items()},
            "seed": EVAL_SEEDS,
        }
        return grid(
            __file__,
            torchrun("scripts/eval_dual_stream_noise_sweep.py"),
            sweep,
            num_nodes=1,
            argparse=True,
        )
    if kind == "scwm":
        arm = {
            k: {
                "checkpoint": checkpoint("renderer_ego_ball_rope"),
                "wm-checkpoint": v,
                "actions": "ego",
                "wandb-name": f"eval-{k}",
            }
            for k, v in found.items()
        }
    else:
        arm = {
            k: {"checkpoint": v, "video-wm": True, "wandb-name": f"eval-{k}"}
            for k, v in found.items()
        }
    sweep = {
        "output-dir": "{{launcheon.exp.log_dir}}",
        "clips": "test",
        "arm": arm,
        "seed": EVAL_SEEDS,
        "wandb-group": "paper_self_forcing_eval",
    }
    return grid(
        __file__,
        torchrun("scripts/eval_physical_wm_renderer.py"),
        sweep,
        num_nodes=1,
        argparse=True,
    )


EXPERIMENT_GRIDS = {kind: (lambda kind=kind: make(kind)) for kind in ("scwm", "dswm", "vwm")}

if __name__ == "__main__":
    kind = sys.argv.pop(1) if len(sys.argv) > 1 and sys.argv[1] in ("scwm", "dswm", "vwm") else None
    assert kind, "usage: sf_compare_eval.py {scwm,dswm,vwm} {cmd,submit}"
    make(kind).fire()
