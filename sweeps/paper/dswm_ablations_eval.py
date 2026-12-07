"""App. F, Table 9 (DSWM rows): t1_dswm_eval.py's protocol on dswm_ablations.py's five
arms and the size-matched DSWM (dswm_size_matched.py), at 250k.

Inputs:  dswm_ablations.py's and dswm_size_matched.py's runs.
Outputs: <run>/results.jsonl per arm and seed (the table reads state re-noise 0.3).
Compute: ~8 GPU-h per arm and seed (1 node), 18 jobs.

Joint mode, 240 `test` clips, sampling seeds 0-2, frame re-noise 0, state re-noise 0 and 0.3.
"""

import dswm_ablations
from _paper import EVAL_SEEDS, grid, torchrun, trained
from dswm_size_matched import ARM as DSWM_ARM

STEP = 250_000

sweep = {
    "output": "{{launcheon.exp.log_dir}}/results.jsonl",
    "clips": "test",
    "noise-levels": 0.0,
    "state-noise-levels": "0 0.3",
    "arm": {
        **{
            arm.removeprefix("rel_rope_"): {"checkpoint": trained("dswm_ablations", STEP, arm=arm)}
            for arm in dswm_ablations.sweep["arm"]
        },
        "size_matched": {"checkpoint": trained("dswm_size_matched", STEP, arm=DSWM_ARM)},
    },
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
