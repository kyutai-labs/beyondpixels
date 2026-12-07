"""App. H.4 (supervision study): the VWM baseline at the same 100k steps.

Inputs:  vwm_seeds.py's three runs at 100k.
Outputs: <run>/results.json.
Compute: ~16 GPU-h per run and seed (1 node).

The VWM at 100k steps under Table 1's protocol (t1_eval.py: 240 test clips, seeds 0-2, 8 GPUs),
for the supervision study: its runs train 100k steps, so the video-only DSWM (X = 0) is compared
with a VWM at the same step count, not the 250k Table 1 one. Three VWM training runs (the seed
retrains, every 10 % checkpoint kept) x 3 sampling seeds, so the spread covers both."""

from _paper import EVAL_SEEDS, grid, torchrun, trained

STEP = 100_000
RUNS = {f"seed{s}": trained("vwm_seeds", STEP, arm=f"seed{s}") for s in (1234, 5678, 91011)}

sweep = {
    "output-dir": "{{launcheon.exp.log_dir}}",
    "clips": "test",
    "arm": {
        f"vwm_{name}_100k": {
            "checkpoint": run,
            "video-wm": True,
            "wandb-name": f"eval-vwm-{name}-100k",
        }
        for name, run in RUNS.items()
    },
    "seed": EVAL_SEEDS,
    "wandb-group": "paper_vwm_100k_eval",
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
