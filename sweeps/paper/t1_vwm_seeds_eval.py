"""Table 1 (VWM row) and App. F Table 9 (VWM training seeds A-C).

Inputs:  the released vwm_seed91011 (run C); under PAPER_CKPTS=retrained, vwm_seeds.py's three
         runs at 250k (seeds 1234 = A, 5678 = B, 91011 = C).
Outputs: <run>/results.json per run and sampling seed.
Compute: ~16 GPU-h per run and seed (1 node): 3 jobs for run C, 9 for all three.

scripts/eval_physical_wm_renderer.py --video-wm under the Table 1 protocol (240 `test` clips,
sampling seeds 0-2). Table 1 pools the three training runs: 10.35 +- 0.25 gFID / 102.7 +- 5.8 gFVD
(the mean of the run means, +- their std). Only run C, the one with the lowest gFID
(10.20 +- 0.30 / 100.5 +- 3.4), is released; A and B need PAPER_CKPTS=retrained.
"""

from _paper import EVAL_SEEDS, checkpoint, grid, released, torchrun

STEP = 250_000

sweep = {
    "output-dir": "{{launcheon.exp.log_dir}}",
    "clips": "test",
    "arm": {
        f"vwm_seed{s}": {
            "checkpoint": checkpoint(f"vwm_seed{s}"),
            "video-wm": True,
            "wandb-name": f"t1-vwm-seed{s}",
        }
        for s in (1234, 5678, 91011)
        if released(f"vwm_seed{s}")
    },
    "seed": EVAL_SEEDS,
    "wandb-group": "paper_t1_vwm_seeds_eval",
}

EXPERIMENT_GRID = grid(
    __file__,
    torchrun("scripts/eval_physical_wm_renderer.py"),
    sweep,
    num_nodes=1,
    argparse=True,
)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
