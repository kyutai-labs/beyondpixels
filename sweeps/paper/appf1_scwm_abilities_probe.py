"""App. H.1, Table 12 (SCWM): are MagnetKey and HoverKey learned as causes?

Inputs:  appf1_scwm_abilities_train.py's models, held-out ability duels.
Outputs: <run>/probe.json; table: scripts/figures/appf1_scwm_table.py.
Compute: ~1 node-hour.

`scripts/probe_scwm_abilities.py` on held-out matches of each ability duel
(rolesynth_data.py's prompt_zoo2_{magnet,hover}_duel/test_index.json, disjoint from every arm's
training data): 2 s of context, 2 s rolled out (40 + 40 frames at 20 fps, the old protocol),
512 windows where a player presses the key in the generated span and 512 where no one ever does,
all four cars conditioned. The effect is the rollout's extra position error when the key is
deleted from the generated span only (ball for the magnet, mean car for the hover), with Cohen's
d and a clip bootstrap, beside the same deletion of Tab (never pressed), the brittleness control
of the DSWM probe (appf3v2_abilities.py). All four models are scored on the same windows in
one job.

    model           what it is                                  the paper's row (old 20 fps)
    abilities       ability arm, base (100k)                    zoo_abilities_704w  d .42 / .52
    abilities_k20   + the k=20 pass: THE HEADLINE               zoo_abilities_704w_k20
                                                                magnet +177.8 uu d .70,
                                                                hover +98.7 uu d .94
    control         Figure 5's synth_zoo (zoo2_only)            zoo_only_704w  |d| <= .08
    control_k20     + the k=20 pass                             (none: new, the fair control
                                                                for the k20 headline)

The paper's own F.1 SCWM checkpoints are the old
20 fps model, which the new PhysicalWorldModel cannot load. So every model here is a run of appf1_scwm_abilities_train.py except
the control, which is the paper's Figure 5 checkpoint unless PAPER_CKPTS=retrained.

One 8-GPU node per key, ~1 h (4 models x 4 conditions x 1024 windows of 40 sampled frames).
Results: <run dir>/probe.json; the table is scripts/figures/appf1_scwm_table.py.
"""

import appf1_scwm_abilities_train as train
from _paper import SELF_FORCING_STEPS, grid, run_dir, torchrun
from rolesynth_data import ability_mix_index

CHECKPOINTS = {
    "abilities": train.base_checkpoint("abilities"),
    "abilities_k20": f"{run_dir(train.K20, arm='abilities')}/checkpoint-{SELF_FORCING_STEPS}",
    "control": train.base_checkpoint("control"),
    "control_k20": f"{run_dir(train.K20, arm='control')}/checkpoint-{SELF_FORCING_STEPS}",
}

sweep = {
    "output-json": "{{launcheon.exp.log_dir}}/probe.json",
    "checkpoints": " ".join(f"{label}={path}" for label, path in CHECKPOINTS.items()),
    "control-key": "Tab",
    "classify-on": "any",
    "conditioned": "all",
    "n-per-class": 512,
    "arm": {
        "magnet": {
            "key": "MagnetKey",
            "index": ability_mix_index("prompt_zoo2_magnet_duel", "test_index.json"),
        },
        "hover": {
            "key": "HoverKey",
            "index": ability_mix_index("prompt_zoo2_hover_duel", "test_index.json"),
        },
    },
}

EXPERIMENT_GRID = grid(
    __file__,
    torchrun("scripts/probe_scwm_abilities.py"),
    sweep,
    argparse=True,
)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
