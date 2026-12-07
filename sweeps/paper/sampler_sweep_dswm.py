"""App. F, sampler settings (DSWM rows): the size-matched DSWM at 10 (its default), 20 and 40
denoising steps per frame, under the Table 1 protocol at sampling seeds 0-2.

Inputs:  dswm_size_matched.py's run at 250k.
Outputs: <run>/results.jsonl per setting and seed.
Compute: ~8 GPU-h per job (1 node), 9 jobs.

Joint mode, frame re-noise 0, state re-noise 0.3. Guidance is not swept: it only acts when the
states are given, not in the joint mode.
"""

from _paper import EVAL_SEEDS, grid, torchrun, trained
from dswm_size_matched import ARM as DSWM_ARM

sweep = {
    "output": "{{launcheon.exp.log_dir}}/results.jsonl",
    "checkpoint": trained("dswm_size_matched", 250_000, arm=DSWM_ARM),
    "clips": "test",
    "noise-levels": 0.0,
    "state-noise-levels": 0.3,
    "n-steps": [10, 20, 40],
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
