"""App. H.3, Table 14: Table 1 protocol on the F.3 DSWMs at 200k.

Inputs:  the released dswm_f3_paired_states (PAPER_CKPTS=retrained: appf3_mixed_v2*.py's runs).
Outputs: <run>/results.jsonl.
Compute: ~8 GPU-h per arm and seed (1 node).

Table 1 protocol (t1_dswm_eval.py's: paired test clips, joint mode, frame re-noise 0, state
re-noise 0 and 0.3, seeds 0-2) on the App F.3 v2 arms at 200k, so their corpus quality is
comparable with Table 1 and the supervision sweep. Arms without a 200k checkpoint are left out;
re-run `submit` as they finish (launcheon skips arms already done)."""

from _paper import EVAL_SEEDS, appf3_checkpoints, grid, torchrun

arms = {name: {"checkpoint": ckpt} for name, ckpt in appf3_checkpoints().items()}

sweep = {
    "output": "{{launcheon.exp.log_dir}}/results.jsonl",
    "clips": "test",
    "noise-levels": 0.0,
    "state-noise-levels": "0 0.3",
    "arm": arms,
    "seed": EVAL_SEEDS,
}

EXPERIMENT_GRID = grid(
    __file__,
    torchrun("scripts/eval_dual_stream_noise_sweep.py"),
    sweep,
    num_nodes=1,
    argparse=True,
)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
