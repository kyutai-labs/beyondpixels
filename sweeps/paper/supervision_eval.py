"""App. H.4, Table 15 (supervision study): scores supervision_sweep.py's runs at 100k.

Inputs:  supervision_sweep.py's runs.
Outputs: <run>/results.jsonl.
Compute: ~8 GPU-h per run and seed (1 node).

Score supervision_sweep.py's runs at step 100k under t1_dswm_eval.py's protocol (paired test
clips, joint mode, frame re-noise 0, state re-noise 0 and 0.3, seeds 0-2). Only runs whose
checkpoint exists are included; re-run `submit` as more finish (launcheon skips arms already done).
A1 never saw video and A0 never saw states: read only the stream each was trained on."""

import json
from pathlib import Path

from _paper import EVAL_SEEDS, LOG_ROOT, grid, torchrun

ROOT = Path(f"{LOG_ROOT}/supervision_sweep")
STEP = 100_000

arms = {}
for run in sorted(ROOT.glob("*/.launcheon.json")):
    name = json.loads(run.read_text())["cli_flags"]["kwargs"]["wandb.name"].removeprefix(
        "paper-supervision-"
    )
    ckpt = run.parent / f"checkpoint-{STEP}"
    if ckpt.exists():
        arms[name] = {"checkpoint": str(ckpt)}

sweep = {
    "output": "{{launcheon.exp.log_dir}}/results.jsonl",
    "clips": "test",
    "noise-levels": 0.0,
    "state-noise-levels": "0 0.3",
    "arm": arms,
    "seed": EVAL_SEEDS,
}

EXPERIMENT_GRID = grid(
    __file__,
    torchrun("scripts/eval_dual_stream_noise_sweep.py"),
    sweep,
    num_nodes=1,
    argparse=True,
)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
