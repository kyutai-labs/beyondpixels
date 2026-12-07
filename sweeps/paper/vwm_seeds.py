"""Table 1 (VWM row): the VWM of t1_vwm.py trained at three run seeds.

Used by: App. F self-forcing (seed 1234 is the parent of sf_dswm_vwm.py's and sf_dmd_vwm.py's VWM
fine-tunes) and the supervision study (vwm_100k_eval.py scores all three at 100k steps, the
video-only baseline at the supervision runs' step count). Every 10 % checkpoint is kept.

Inputs: the corpus latents (s0_latents.py) and the codec. Outputs: <run dir>/checkpoint-<step>/.
Compute: as Table 1's VWM, ~1150 GPU-h (2 nodes x ~3 days) per seed.
"""

from _paper import CFG, grid, torchrun
from t1_vwm import sweep as _base

sweep = {
    **_base,
    "arm": {
        f"seed{seed}": {
            "wandb.name": f"vwm-1b-seed{seed}",
            f"{CFG}.hidden_dim": 2048,
            "run.seed": seed,
        }
        for seed in (1234, 5678, 91011)
    },
    "run.checkpoint_keep_permanent_every": "10%",
    "metrics.clips": "test",
    "metrics.seed": 0,
    "wandb.group": "paper_vwm_seeds",
}

EXPERIMENT_GRID = grid(__file__, torchrun("scripts/train_world_model.py"), sweep, num_nodes=2)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
