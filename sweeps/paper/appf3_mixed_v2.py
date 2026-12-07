"""App. H.3 (Table 14; Table 12, DSWM side): trains the DSWM on paired + RoLeSynth state-only data, and the paired-only control.

Inputs:  the corpus, the RoLeSynth MAGNET / HOVER duels (rolesynth/ability_{magnet,hover}_duel).
Outputs: <run>/checkpoint-200000/ per arm (paired_states released as `dswm_f3_paired_states`).
Compute: 2 nodes x ~3 days per arm.

Appendix H.3: the DSWM trained on paired corpus clips beside RoLeSynth state-only clips (the
MAGNET and HOVER duels), against a paired-only control at the same budget. paired_states is the
DSWM that learns to play the two new actions (App. H.1, appf3v2_abilities.py). Every source reads
pixels (no latent store) and the codec encodes on the fly. 200k steps; 2 nodes each.
"""

import copy

from _paper import grid, torchrun
from t3_dswm import sweep as t3_sweep

STEPS = 200_000

sweep = copy.deepcopy(t3_sweep)
recipe = sweep.pop("arm")["rel_rope"]
recipe.pop("wandb.name")
sweep.update(
    {
        **recipe,
        "dataset": "role_multi_mixed_modality_v2",
        "dataset.train_latents_dir": None,
        "run.steps": STEPS + 1,
        "run.checkpoint_keep_permanent_every": "25%",
        "arm": {
            "paired_states": {
                "wandb.name": "paper-appf3v2-paired_states",
                "dataset.mix_weights": "[1,1,1]",
            },
            "paired_only": {
                "wandb.name": "paper-appf3v2-paired_only",
                "dataset.mix_weights": "[1,0,0]",
            },
        },
        "wandb.group": "paper_appf3_mixed_v2",
    }
)

EXPERIMENT_GRID = grid(__file__, torchrun("scripts/train_dual_stream.py"), sweep, num_nodes=2)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
