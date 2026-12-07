"""Figure 3 and Tables 5-6 (App. D): scores every ladder rung through pixels at 30 s and 12 s.

Inputs:  the two ladders, the Table 1 renderer.
Outputs: <run>/results.json; figure: scripts/figures/fig3.py.
Compute: 2 nodes per job, ~1 h each.

Each arm runs `scripts/eval_physical_wm_renderer.py` on the held-out split, Table 1's protocol
(4 s of ground-truth context, 2 nodes x 8 GPUs; at 12 s the fixed `test` clips, at 30 s ~50k
generated frames on clips drawn at that geometry):

    horizon  rollout                                    for
    30s      600 frames, gFID/gFDD also per 60-frame    Figure 3 left (gFID against horizon,
             (3 s) window: gfid_at_60 ... gfid_at_600   ~5.8k frames a window) and right (gFID
                                                        at 30 s)
    12s      240 frames                                 Table 6 (every metric at 12 s)

    arm             model
    scwm_w<W>       fig3_transition_ladder.py arm w<W> + Table 1's renderer, ego keys
    vwm_w<W>        fig3_vwm_ladder.py arm w<W>, the clip's actions
    gt_states       Table 1's renderer on the ground-truth states: the floor

The 1024-wide transition model and the 2048-wide VWM are Table 1's models, so under the default
PAPER_CKPTS=paper they score the paper's checkpoints (and t1_eval.py's numbers are their 12 s
rows); every other rung exists only once its ladder run has trained. 28 jobs, roughly 1 h
(12 s) and 2.5 h (30 s) each on 16 GPUs. Results: <run dir>/results.json (metrics_video holds
the per-window curve); plot with scripts/figures/fig3.py.
"""

import fig3_transition_ladder
import fig3_vwm_ladder
from _paper import checkpoint, grid, torchrun, trained

SLICE_FRAMES = 60
RENDERER = checkpoint("renderer_ego_ball_rope")


def transition(width: int) -> str:
    path = fig3_transition_ladder.checkpoint(width)
    return checkpoint("transition_tf_delta", retrained=path) if width == 1024 else path


def vwm(width: int) -> str:
    path = trained("fig3_vwm_ladder", 250_000, arm=f"w{width}")
    return checkpoint("vwm", retrained=path) if width == 2048 else path


arms = {
    f"scwm_w{w}": {
        "checkpoint": RENDERER,
        "wm-checkpoint": transition(w),
        "actions": "ego",
        "wandb-name": f"paper-fig3-eval-scwm-{w}w",
    }
    for w in fig3_transition_ladder.WIDTHS
} | {
    f"vwm_w{w}": {"checkpoint": vwm(w), "video-wm": True, "wandb-name": f"paper-fig3-eval-vwm-{w}w"}
    for w in fig3_vwm_ladder.WIDTHS
}
arms["gt_states"] = {"checkpoint": RENDERER, "wandb-name": "paper-fig3-eval-gt-states"}

sweep = {
    "output-dir": "{{launcheon.exp.log_dir}}",
    "arm": arms,
    "horizon": {
        # No clip list holds 680-frame windows: the 30 s horizon draws its clips, as the
        # paper's evals did, which ties them to the 16-GPU geometry (the script asserts it).
        "30s": {
            "clips": "none",
            "rollout-generate": 600,
            "gfid-slice-frames": SLICE_FRAMES,
            "wandb-group": "paper_fig3_eval_30s",
        },
        "12s": {"rollout-generate": 240, "wandb-group": "paper_table4_eval_12s"},
    },
}

EXPERIMENT_GRID = grid(
    __file__,
    torchrun("scripts/eval_physical_wm_renderer.py"),
    sweep,
    num_nodes=2,
    argparse=True,
)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
