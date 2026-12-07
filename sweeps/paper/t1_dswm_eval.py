"""Table 1 (DSWM) and Table 3: scores the four DSWMs.

Inputs:  PAPER_CHECKPOINTS, appg_cache_noise.py's selected levels.
Outputs: <run>/results.jsonl; table: scripts/figures/eval_table.py.
Compute: ~8 GPU-h per arm and seed (1 node).

Every arm runs `scripts/eval_dual_stream_noise_sweep.py` on one checkpoint in the joint mode
the models were trained for, under the protocol every video model's eval shares
(`neural_renderer.metrics.eval_config`, the same one t1_eval.py's arms run under): the 240
windows of the fixed `test` clip list, 4 s of context (80 frames at 20 fps), 12 s (240 frames)
unrolled, 57,600 generated frames, the kv-cache streamed and decoded 16 latents at a time.
gFID / gFVD / gFDD / DINO drift / gPSNR on the pixels and the state errors of the state stream
(position RMSE over the ball's and the cars' axes, the cars' alone, ball error in uu), all by
the same code as t1_eval.py's (`neural_renderer.metrics.RolloutImageMetrics`,
`training.validation.state_metrics`).

The frame is cached at re-noise 0 and the state at three levels, each a point of the job: the
paper's 0.3 (so the numbers compare with the submitted ones), 0, and the level chosen on the
validation clips (appg_cache_noise.py's `val_*` arms, `selected_state_noise`), since the paper
chose 0.3 on the test clips. Until those arms have run the job scores 0 and 0.3 only, and adding
the selected level later is a new job (a new name). Every arm is scored at the 3 sampling seeds
of EVAL_SEEDS (each global batch of 3 clips samples under its own seed, the same at any world
size) for a mean +- spread.

    arm        state encoding                                  paper
    abs        absolute, anchor (dropped half the time)        Table 3 row 1
    abs_rope   ... + anchor positions as RoPE                  Table 3 row 2
    rel        relative (s_t - s_{t-1}), anchored              Table 3 row 3
    rel_rope   relative + RoPE                                 Table 3 row 4 = Table 1 DSWM

4 arms x 3 seeds = 12 jobs on 1 node (8 GPUs). On 16 GPUs a job was ~6 min of start-up then
~8 min a point; on 8, ~16 min a point: ~1 h (~8 GPU-h) a job at 3 levels.
Results: <run dir>/results.jsonl, one JSON line per level with the seed and the clips scored.
Table (with t1_eval.py's results, checking every file scored the same clips):

    python scripts/figures/eval_table.py <log root>/t1_eval/*/results.json \\
        <log root>/t1_dswm_eval/*/results.jsonl

PAPER_CKPTS=retrained scores the runs of t3_dswm.py. DECODER=<checkpoint> scores through another
decoder (the decoder table's DSWM GAN row: the GAN decoder of decoder_study.py).
"""

import os

from _paper import EVAL_SEEDS, checkpoint, grid, released, torchrun
from appg_cache_noise import ENCODINGS, selected_state_noise

PAPER_STATE_NOISE = 0.3


def state_noise_levels(encoding: str) -> str:
    """0, the paper's 0.3 and, once known, the level the validation clips select."""
    levels = {0.0, PAPER_STATE_NOISE, selected_state_noise(encoding)} - {None}
    return " ".join(f"{level:g}" for level in sorted(levels))


sweep = {
    "output": "{{launcheon.exp.log_dir}}/results.jsonl",
    "clips": "test",
    "noise-levels": 0.0,
    "arm": {
        enc: {
            "checkpoint": checkpoint(f"dswm_{enc}"),
            "state-noise-levels": state_noise_levels(enc),
        }
        for enc in ENCODINGS
        if released(f"dswm_{enc}")
    },
    "seed": EVAL_SEEDS,
}
if os.environ.get("DECODER"):
    sweep["decoder-checkpoint"] = os.environ["DECODER"]

EXPERIMENT_GRID = grid(
    __file__,
    torchrun("scripts/eval_dual_stream_noise_sweep.py"),
    sweep,
    num_nodes=1,
    argparse=True,
)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
