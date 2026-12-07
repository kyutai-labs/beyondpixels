"""Figure 1: the SCWM renderer rollout figure.

Inputs:  the Table 1 renderer, one held-out clip.
Outputs: <run>/clip2/figure.tex.
Compute: ~1 GPU-h.

The renderer of Table 1 (ego_ball RoPE) is prompted with 4 s of a held-out clip of the
metrics loader and rolled out for 12 s on that clip's recorded states. The paper shows
clip 2, columns at the prompt's last frame then every 3 s (frames 79, 139, ..., 319: --step
60 at 20 fps). Eight clips, one per GPU; clip k is the k-th clip of the metrics loader
whatever the GPU count, so clip 2 is the paper's. Writes <run dir>/clip<k>/{frames/,
figure.tex, rollout.json}; re-pick the columns on CPU with
`python scripts/rollout_figure.py --layout-only --out <run dir>/clip2 --frames ...`.
A few minutes on one node.

PAPER_CKPTS=retrained draws t2_renderer.py's ego_ball run instead.
"""

from _paper import checkpoint, grid, torchrun

sweep = {
    "checkpoint": checkpoint("renderer_ego_ball_rope"),
    "out": "{{launcheon.exp.log_dir}}",
    "clips": "0,1,2,3,4,5,6,7",
    "step": 60,
}

EXPERIMENT_GRID = grid(
    __file__,
    torchrun("scripts/rollout_figure.py"),
    sweep,
    argparse=True,
)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
