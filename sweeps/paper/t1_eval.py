"""Tables 1-2: scores the SCWM (Table 1's row), the renderer arms and the single VWM checkpoint.

Inputs:  PAPER_CHECKPOINTS (or PAPER_CKPTS=retrained).
Outputs: <run>/results.json; table: scripts/figures/eval_table.py.
Compute: ~16 GPU-h per arm and seed (1 node).

Every arm runs `scripts/eval_physical_wm_renderer.py`, the renderer's generation metrics under
the protocol every video model's eval shares (`neural_renderer.metrics.eval_config`): the 240
windows of the fixed `test` clip list (the clips the paper's 16-GPU evals drew, now the same at
any world size), 4 s of context (80 frames at 20 fps), then 12 s (240 frames) unrolled, 57,600
generated frames, gFID / gFVD / gFDD / DINO drift / gPSNR on the pixels and, for the SCWM arms,
the transition model's own state errors (position RMSE over the ball's and the cars' axes, the
cars' alone, ball error in uu). The transition model is driven by the ego car's recorded keys
(`--actions ego`); the other cars' keys are zero. Every arm is scored at the 3 sampling seeds of
EVAL_SEEDS (each global batch of 3 clips samples under its own seed, the same at any world
size), so each number is a mean +- spread.

    arm            what                                       paper
    vwm            the single VWM checkpoint `vwm`            Table 8 (Table 1's VWM: t1_vwm_seeds_eval.py)
    scwm           tf_delta transition + ego_ball renderer    Table 1, SCWM = Table 2 TF delta
    scwm_tf_abs    tf_abs transition + same renderer          Table 2, right
    scwm_df_abs    df_abs transition + same renderer          Table 2, right
    gt_<renderer>  a renderer on ground-truth states          Table 2, left

Table 2 left comes from the `gt_*` arms, which also give its gFVD; the paper read it from each
training run's last in-training metrics pass, which is only a cross-check now (it drew its own
clips at the training run's geometry).

8 arms x 3 seeds = 24 jobs on 1 node (8 GPUs) each; 16 GPUs would score the same clips in the
same batches under the same noise. Results:
<run dir>/results.json, with the seed and the clips scored. Table:

    python scripts/figures/eval_table.py <log root>/t1_eval/*/results.json

Arms whose checkpoints are not released (Table 2's ablations) are left out unless
PAPER_CKPTS=retrained, which scores the runs of t1_vwm.py, t2_renderer.py and t2_transition.py.
"""

from _paper import EVAL_SEEDS, checkpoint, grid, released, torchrun


def _scwm(name: str, transition: str) -> dict:
    return {
        "checkpoint": checkpoint("renderer_ego_ball_rope"),
        "wm-checkpoint": checkpoint(transition),
        "actions": "ego",
        "wandb-name": f"paper-eval-{name}",
    }


#: arm -> its checkpoint keys; arms of unreleased checkpoints (the Table 2 ablations) are left out
#: unless PAPER_CKPTS=retrained.
ARMS = {
    "vwm": ("vwm",),
    "scwm": ("renderer_ego_ball_rope", "transition_tf_delta"),
    "scwm_tf_abs": ("renderer_ego_ball_rope", "transition_tf_abs"),
    "scwm_df_abs": ("renderer_ego_ball_rope", "transition_df_abs"),
    **{f"gt_{r}": (f"renderer_{r}",) for r in ("no_rope", "ego_rope", "ego_ball_rope", "all_rope")},
}


def _arm(name: str, keys: tuple) -> dict:
    if name == "vwm":
        return {"checkpoint": checkpoint("vwm"), "video-wm": True, "wandb-name": "paper-eval-vwm"}
    if name.startswith("scwm"):
        return _scwm(name, keys[1])
    return {"checkpoint": checkpoint(keys[0]), "wandb-name": f"paper-eval-{name}"}


sweep = {
    "output-dir": "{{launcheon.exp.log_dir}}",
    "clips": "test",
    "arm": {
        name: _arm(name, keys) for name, keys in ARMS.items() if all(released(k) for k in keys)
    },
    "seed": EVAL_SEEDS,
    "wandb-group": "paper_t1_eval",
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
