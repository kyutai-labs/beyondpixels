"""App. H.1 and H.3, Tables 12 and 14: ability probes on the F.3 DSWMs.

Inputs:  the released dswm_f3_paired_states (PAPER_CKPTS=retrained: appf3_mixed_v2*.py's runs), held-out RoLeSynth duel windows.
Outputs: <run>/abilities.json.
Compute: 1 node per key, ~1 h.

App. H.1 and H.3 ability probes on appf3_mixed_v2.py's DSWMs: does each read MagnetKey / HoverKey
as an action? paired_only never saw either key, so it is the null; paired_states trained on the
RoLeSynth state-only duels (1/3 of each batch per ability).

ITW_STEP picks the checkpoint (default the final 200k). Results: <run dir>/abilities.json."""

import os

from _paper import ROLESYNTH, appf3_checkpoints, grid, torchrun

MIXES = ROLESYNTH  # the released engine-v7 duels, rolesynth/ability_{magnet,hover}_duel
STEP = int(os.environ.get("ITW_STEP", 200_000))

arms = appf3_checkpoints(STEP)
order = [a for a in ("paired_only", "paired_third", "paired_states") if a in arms]
if not order:
    raise LookupError(f"none of paired_only, paired_third, paired_states among {list(arms)}")
CHECKPOINTS = " ".join(f"{a}={arms[a]}" for a in order)

sweep = {
    "output-json": "{{launcheon.exp.log_dir}}/abilities.json",
    "checkpoints": CHECKPOINTS,
    "control-key": "Tab",
    "n-per-class": 512,
    "cache-noise": "none",
    "arm": {
        "magnet": {"key": "MagnetKey", "index": f"{MIXES}/ability_magnet_duel/test.json"},
        "hover": {"key": "HoverKey", "index": f"{MIXES}/ability_hover_duel/test.json"},
    },
}

EXPERIMENT_GRID = grid(
    __file__,
    torchrun("scripts/probe_dual_stream_abilities.py"),
    sweep,
    argparse=True,
)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
