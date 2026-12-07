"""App. D, Table 7: scores the self-forcing fine-tunes against their parent.

Inputs:  t5_self_forcing.py's runs, the Table 1 renderer.
Outputs: <run>/results.json.
Compute: 1 node per job, ~1-2 h.

Two scripts score each checkpoint; SCORE=video (default) or SCORE=states picks the grid:

- `video` (default): scripts/eval_physical_wm_renderer.py, Table 1's protocol - the
  transition model rolled out from 4 s of ground-truth context with the ego car's keys, the
  ego_ball renderer drawing it, 12 s scored (gFID / gFVD / gFDD / DINO drift / gPSNR) plus
  the state errors (metrics_wm/: position RMSE, ball error in uu). 1 node x 8 GPUs (the same
  clips, batches and noise as 16), on the fixed `test` clips (eval_physical_wm_renderer.py's
  default).
- `states`: scripts/eval_physical_wm_metrics.py, one ordered pass over the whole test split
  with no pixels - drift (metrics_wm/), per-frame motion (delta/), the Frechet distance of the
  state clouds and, with every car's keys, the per-action response (actions/
  frechet_distance_<key>: does the car answer each key the way the game does) - the new
  stack's action-following metric. 1 node, well under 1 h.

    arm     checkpoint
    base    Table 1's tf_delta transition model (k=0, the fine-tunes' parent)
    k8      t5_self_forcing.py arm k8, step 20k
    k20     t5_self_forcing.py arm k20, step 20k

Results: <run dir>/results.json. The fine-tunes are always the runs t5_self_forcing.py makes;
the parent follows PAPER_CKPTS like every other eval.
"""

import os

import t5_self_forcing
from _paper import SELF_FORCING_STEPS, checkpoint, grid, run_dir, torchrun

SCORE = os.environ.get("SCORE", "video")
assert SCORE in ("video", "states"), SCORE

CHECKPOINTS = {
    "base": checkpoint("transition_tf_delta"),
    **{
        arm: f"{run_dir(t5_self_forcing.EXPERIMENT_GRID, arm=arm)}/checkpoint-{SELF_FORCING_STEPS}"
        for arm in ("k8", "k20")
    },
}

if SCORE == "video":
    sweep = {
        "output-dir": "{{launcheon.exp.log_dir}}",
        "checkpoint": checkpoint("renderer_ego_ball_rope"),
        "actions": "ego",
        "rollout-generate": 240,
        "arm": {
            arm: {"wm-checkpoint": ckpt, "wandb-name": f"paper-t5-eval-{arm}"}
            for arm, ckpt in CHECKPOINTS.items()
        },
        "wandb-group": "paper_t5_eval",
    }
    EXPERIMENT_GRID = grid(
        __file__,
        torchrun("scripts/eval_physical_wm_renderer.py"),
        sweep,
        num_nodes=1,
        argparse=True,
    )
else:
    sweep = {
        "output_dir": "{{launcheon.exp.log_dir}}",
        "arm": {
            # The job reads the training config two levels above the .pth file.
            arm: {
                "checkpoint": f"{ckpt}/checkpoint.pth",
                "wandb_run_name": f"paper-t5-states-{arm}",
            }
            for arm, ckpt in CHECKPOINTS.items()
        },
        "wandb_train_project": "physical_world_model",
        "wandb_train_group": "paper_t5_eval_states",
    }
    if os.environ.get("WANDB_ENTITY"):
        sweep["wandb_train_entity"] = os.environ["WANDB_ENTITY"]
    EXPERIMENT_GRID = grid(
        __file__,
        torchrun("scripts/eval_physical_wm_metrics.py"),
        sweep,
    )

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
