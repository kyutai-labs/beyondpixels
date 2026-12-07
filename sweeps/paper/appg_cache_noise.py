"""App. I, Figure 8: the DSWM's cache re-noise level; the val_* arms pick the level t1_dswm_eval.py reports.

Inputs:  the Table 3 DSWMs.
Outputs: <run>/noise_sweep.jsonl; plot: scripts/plot_dual_stream_noise_sweep.py.
Compute: ~9 GPU-h per val_* arm, ~36 per grid arm.

The paper chose 0.3 by sweeping {0, 0.3, 0.6, 0.9} on the TEST clips, the only hyperparameter
of any Table 1 model tuned there. The `val_*` arms redo that choice on held-out clips: the
state-noise strip at frame noise 0 on the `val` clip list (240 windows of the test recordings of
the 28 matches none of the 240 test windows comes from; neural_renderer/eval_clips/, written by
scripts/build_eval_clips.py), one arm per Table 3 state encoding. `selected_state_noise(arm)`
reads the level with the lowest gFID (predict_joint) off that arm's results, and
t1_dswm_eval.py reports every DSWM at it, at the paper's 0.3 and at 0. Run the `val_*` arms
first; until their results exist t1_dswm_eval.py scores 0 and 0.3 only.

The other arms score one checkpoint over the full grid noise_level x state_noise_level in
{0, 0.3, 0.6, 0.9}^2 (16 points, run in sequence, each on the same clips and the same sampling
noise) on the `test` clips under t1_dswm_eval.py's protocol (neural_renderer.metrics.eval_config),
so the (0, 0.3) point is the Table 1 / Table 3 number: the paper's heatmaps. The paper's grid
used 150k-step checkpoints (and a state-noise strip at 250k); this is all of it at 250k, on 16
GPUs like the Table 1 eval.

    arm            checkpoint                                        clips   points
    val_<enc>      each Table 3 encoding (abs, abs_rope, rel,        val     4 (state strip)
                   rel_rope)
    rel_rope       the paper's DSWM (Table 1, Table 3 row 4)         test    16
    abs            absolute state, anchor dropped half the time      test    16
                   (Table 3 row 1), the paper's other arm

1 node (8 GPUs) each (the clips, batches and noise are those of 16 GPUs), ~6 min
of start-up and compile, then ~16 min a point: a `val_*` arm ~70 min (~9 GPU-h), a grid arm
~4.5 h (~36 GPU-h).
Results: <run dir>/noise_sweep.jsonl, one line per point (the script skips points already
there, so a killed job resumes). Heatmaps:

    python scripts/plot_dual_stream_noise_sweep.py <rel_rope dir> <abs dir> \\
        --labels "Relative+RoPE" "Absolute" --output appg_cache_noise.png

Only `val_rel_rope` and `rel_rope` have released checkpoints; PAPER_CKPTS=retrained scores every
arm on the runs of t3_dswm.py.
"""

import json
from pathlib import Path

from _paper import checkpoint, grid, released, run_dir, torchrun

LEVELS = "0 0.3 0.6 0.9"
ENCODINGS = ("abs", "abs_rope", "rel", "rel_rope")

#: arm -> (checkpoint key, clips, frame noise levels); arms of unreleased checkpoints are left out
#: unless PAPER_CKPTS=retrained.
ARMS = {
    **{f"val_{enc}": (f"dswm_{enc}", "val", 0.0) for enc in ENCODINGS},
    "rel_rope": ("dswm_rel_rope", "test", LEVELS),
    "abs": ("dswm_abs", "test", LEVELS),
}

sweep = {
    "output": "{{launcheon.exp.log_dir}}/noise_sweep.jsonl",
    "arm": {
        arm: {
            "checkpoint": checkpoint(key),
            "clips": clips,
            "noise-levels": frame_levels,
            "state-noise-levels": LEVELS,
        }
        for arm, (key, clips, frame_levels) in ARMS.items()
        if released(key)
    },
}

EXPERIMENT_GRID = grid(
    __file__,
    torchrun("scripts/eval_dual_stream_noise_sweep.py"),
    sweep,
    num_nodes=1,
    argparse=True,
)


def selected_state_noise(encoding: str) -> float | None:
    """The state re-noise level with the lowest gFID on the validation clips (frame noise 0,
    predict_joint), or None until the arm `val_<encoding>` has scored all of LEVELS."""
    results = Path(run_dir(EXPERIMENT_GRID, arm=f"val_{encoding}")) / "noise_sweep.jsonl"
    if not results.exists():
        return None
    rows = [json.loads(line) for line in results.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r["mode"] == "predict_joint" and r["noise_level"] == 0.0]
    if len(rows) < len(LEVELS.split()):
        return None
    return min(rows, key=lambda r: r["gfid"])["state_noise_level"]


if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
