"""App. F, Table 9 (SCWM + trained-through self-forcing, k = 8 and k = 20 rows).

Inputs:  t5_self_forcing.py's k8 and k20 runs at 20k steps, the Table 1 renderer.
Outputs: <run>/results.json per arm and seed (gFID / gFVD, position RMSE, ball error).
Compute: ~16 GPU-h per arm and seed (1 node), 6 jobs.

The training runs are t5_self_forcing.py's (the same arms, recipe and steps). t5_eval.py scores
them for Table 7 at one sampling seed; this sweep scores them under the Table 1 protocol at
sampling seeds 0-2 (240 `test` clips), which is what App. F reports.
"""

import t5_self_forcing
from _paper import EVAL_SEEDS, SELF_FORCING_STEPS, checkpoint, grid, run_dir, torchrun

sweep = {
    "output-dir": "{{launcheon.exp.log_dir}}",
    "clips": "test",
    "checkpoint": checkpoint("renderer_ego_ball_rope"),
    "actions": "ego",
    "arm": {
        f"scwm_sf_{arm}": {
            "wm-checkpoint": f"{run_dir(t5_self_forcing.EXPERIMENT_GRID, arm=arm)}"
            f"/checkpoint-{SELF_FORCING_STEPS}",
            "wandb-name": f"sf-scwm-{arm}",
        }
        for arm in ("k8", "k20")
    },
    "seed": EVAL_SEEDS,
    "wandb-group": "paper_sf_scwm_eval",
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
