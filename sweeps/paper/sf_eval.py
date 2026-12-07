"""App. F, Table 10: Table 1 protocol on sf_dswm_vwm.py's fine-tunes.

Inputs:  sf_dswm_vwm.py's and sf_dmd_vwm.py's runs.
Outputs: <run>/results.jsonl or results.json.
Compute: ~16 GPU-h per arm and seed (1 node).

Table 1 protocol on the self-forcing fine-tunes (sf_dswm_vwm.py) at their final step, seeds
0-2, beside their parents (App. F numbers). The DSWM at frame re-noise 0 / state re-noise 0.3
(eval_dual_stream_noise_sweep.py), the VWM through eval_physical_wm_renderer.py. Runs without a
final checkpoint are left out; re-run `submit` (launcheon skips arms already done)."""

import json
import sys
from pathlib import Path

from _paper import EVAL_SEEDS, LOG_ROOT, grid, torchrun

ROOT = Path(f"{LOG_ROOT}/sf_dswm_vwm")
STEP = 10_000

# The context-mode fine-tunes end at 10k; the distribution-matching VWM (sf_dmd_vwm.py) at 6k.
SOURCES = [(ROOT, STEP), (ROOT.parent / "sf_dmd_vwm", 6_000)]
found = {}
for root, step in SOURCES:
    for meta in sorted(root.glob("*/.launcheon.json")):
        name = json.loads(meta.read_text())["cli_flags"]["kwargs"]["wandb.name"]
        ckpt = meta.parent / f"checkpoint-{step}"
        if ckpt.exists():
            found[name] = str(ckpt)

dswm = {k: v for k, v in found.items() if k.startswith("sf-dswm")}
vwm = {k: v for k, v in found.items() if k.startswith(("sf-vwm", "sf-dmd-vwm"))}

DSWM = grid(
    __file__,
    torchrun("scripts/eval_dual_stream_noise_sweep.py"),
    {
        "output": "{{launcheon.exp.log_dir}}/results.jsonl",
        "clips": "test",
        "noise-levels": 0.0,
        "state-noise-levels": 0.3,
        "arm": {k: {"checkpoint": v} for k, v in dswm.items()}
        or {"none": {"checkpoint": "missing"}},
        "seed": EVAL_SEEDS,
    },
    num_nodes=1,
    argparse=True,
)
VWM = grid(
    __file__,
    torchrun("scripts/eval_physical_wm_renderer.py"),
    {
        "output-dir": "{{launcheon.exp.log_dir}}",
        "clips": "test",
        "arm": {
            k: {"checkpoint": v, "video-wm": True, "wandb-name": f"eval-{k}"}
            for k, v in vwm.items()
        }
        or {"none": {"checkpoint": "missing"}},
        "seed": EVAL_SEEDS,
        "wandb-group": "paper_self_forcing_eval",
    },
    num_nodes=1,
    argparse=True,
)

EXPERIMENT_GRIDS = {"dswm": lambda: DSWM, "vwm": lambda: VWM}

if __name__ == "__main__":
    which = sys.argv.pop(1) if len(sys.argv) > 1 and sys.argv[1] in ("dswm", "vwm") else None
    assert which, "usage: sf_eval.py {dswm,vwm} {cmd,submit}"
    assert dswm if which == "dswm" else vwm, f"no {which} fine-tune has reached step {STEP} yet"
    (DSWM if which == "dswm" else VWM).fire()
