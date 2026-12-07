"""Figure 6, Section 4.4, App. J and Table 16: the DSWM as a state estimator.

Inputs:  the Table 1 / Table 3 DSWMs, 8 held-out clips.
Outputs: <run>/dump/<read-out>/; figures: scripts/figures/fig5.py.
Compute: ~16 GPU-h.

The video is teacher-forced and the state stream is sampled 10 times per frame on 8 held-out
clips (4 s prompt, then 20 s read out), one clip per GPU: `scripts/eval_dual_stream_uncertainty.py`
dumps the samples, `scripts/figures/fig5.py` draws the figures and writes every number the paper
quotes (CPU, seconds). Two read-outs (see the dump script):

    blind     the state history held at pure noise, so each frame's state comes off the pixels
              alone: the probe behind the paper's numbers (there on the old mixed_repr model).
              Needs a model trained with zeroed anchors -- Table 3's `abs` (anchor dropout 0.5).
    sighted   the streaming inverse renderer as served, its own past states in the cache (state
              re-noise 0.3). The only read-out the relative-state paper DSWM supports.

    arm        checkpoint                          read-outs
    abs        Table 3 row 1 (not released)        blind, sighted
    rel_rope   Table 1's DSWM                      sighted

One 8-GPU node per arm, ~1 h. Then, per arm and read-out:

    python scripts/figures/fig5.py --dump-dir <run dir>/dump/<read-out> \\
        --out-dir <run dir>/figures/<read-out>

The `abs` arm runs only under PAPER_CKPTS=retrained, which reads the runs of t3_dswm.py.
"""

from _paper import checkpoint, grid, released, torchrun

sweep = {
    "out-dir": "{{launcheon.exp.log_dir}}/dump",
    "n-clips": 8,
    "n-seeds": 10,
    # 80 + 400 video frames: 4 s of prompt, then 20 s read out (40 + 200 states at 10 Hz).
    "n-context": 80,
    "n-generate": 400,
    "noise-level": 0.0,
    "state-noise-level": 0.3,
    "seed": 17,
    "arm": {
        arm: {"checkpoint": checkpoint(f"dswm_{arm}"), "conditions": conditions}
        for arm, conditions in (("abs", "blind sighted"), ("rel_rope", "sighted"))
        if released(f"dswm_{arm}")
    },
}

EXPERIMENT_GRID = grid(
    __file__,
    torchrun("scripts/eval_dual_stream_uncertainty.py"),
    sweep,
    argparse=True,
)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
