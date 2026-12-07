"""App. H.3, Table 14 control: paired data alone at paired_states' paired-clip count.

Inputs:  the corpus.
Outputs: <run>/checkpoint-200000/.
Compute: 2 nodes x ~3 days.

App F.3 control for the cost of state-only data on corpus quality. paired_states puts the
paired corpus in 1/3 of each 48-clip batch, so over 200k steps it sees a third of paired_only's
paired clips. This arm trains on paired data alone at 1 clip per GPU (16 per step, the paired
share of paired_states' batch) for the same 200k steps: the same paired clips and steps as
paired_states, nothing else. Its gap to paired_only is the cost of seeing fewer paired clips;
paired_states' gap to it is the cost of the state-only data itself."""

import copy

from _paper import grid, torchrun
from appf3_mixed_v2 import sweep as v2_sweep

sweep = copy.deepcopy(v2_sweep)
sweep.update(
    {
        "arm": {
            "paired_third": {
                "wandb.name": "paper-appf3v2-paired_third",
                "dataset.mix_weights": "[1,0,0]",
                "run.batch_size": 1,
            },
        },
    }
)

EXPERIMENT_GRID = grid(__file__, torchrun("scripts/train_dual_stream.py"), sweep, num_nodes=2)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
