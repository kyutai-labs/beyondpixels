"""App. H.4, Table 15 (supervision study): how much state supervision the DSWM needs (21 runs).

Inputs:  the corpus split by match (scripts/split_index_by_match.py -> DATA_ROOT/rosc_supervision_splits).
Outputs: <run>/checkpoint-100000/ per arm.
Compute: 2 nodes per run, 100k steps (~540 GPU-h each).

How much state supervision does the DSWM need? The paired corpus (Rocket Science) is split by
match into a fraction X and 1 - X (scripts/split_index_by_match.py), and each part is given one
modality. Batches mix the two parts in proportion X : 1 - X with no paired floor.

    setup A  (do we need state data?)    X state-only   + (1 - X) video-only   -- never paired
    setup B  (how much paired data?)     X paired       + (1 - X) video-only

X in {0, 0.1, ..., 1}; X = 0 is video-only in both setups (one run, `A0`), X = 1 is state-only
in A and paired-only in B. At the endpoints the missing stream's source gets weight 1e-6: opened
for its placeholder shape, never scheduled. The paper DSWM recipe (t3_dswm.py `rel_rope`, 1.22B,
batch 3 x 16 GPUs, latents) for 100k steps, half of App. H.3's 200k, so the 21 runs fit in a
few waves. Score with t1_dswm_eval.py's protocol (paired test clips, joint mode).
"""

import copy

from _paper import CORPUS_TRAIN, DATA_ROOT, grid, torchrun
from t3_dswm import sweep as t3_sweep

STEPS = 100_000
SPLITS = f"{DATA_ROOT}/rosc_supervision_splits"
TINY = 1e-6
XS = [0.5, 0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6]  # interior points, informative first


def _arm(name: str, lo: str, hi: str, lo_mod: str, hi_mod: str, w_lo: float, w_hi: float) -> dict:
    return {
        "wandb.name": f"paper-supervision-{name}",
        "dataset.split_lo": lo,
        "dataset.split_hi": hi,
        "dataset.lo_modality": lo_mod,
        "dataset.hi_modality": hi_mod,
        "dataset.mix_weights": f"[{w_lo:g},{w_hi:g}]",
    }


def _split(x: float, side: str) -> str:
    return f"{SPLITS}/x{x:g}/{side}/index.json"


arms = {
    "A0": _arm("A0", CORPUS_TRAIN, CORPUS_TRAIN, "state_only", "video_only", TINY, 1),
    "A1": _arm("A1", CORPUS_TRAIN, CORPUS_TRAIN, "state_only", "video_only", 1, TINY),
    "B1": _arm("B1", CORPUS_TRAIN, CORPUS_TRAIN, "paired", "video_only", 1, TINY),
}
for x in XS:
    arms[f"A{x:g}"] = _arm(
        f"A{x:g}", _split(x, "lo"), _split(x, "hi"), "state_only", "video_only", x, 1 - x
    )
    arms[f"B{x:g}"] = _arm(
        f"B{x:g}", _split(x, "lo"), _split(x, "hi"), "paired", "video_only", x, 1 - x
    )

sweep = copy.deepcopy(t3_sweep)
recipe = sweep.pop("arm")["rel_rope"]
recipe.pop("wandb.name")
sweep.update(
    {
        **recipe,
        "dataset": "role_multi_supervision",
        "run.steps": STEPS + 1,
        "run.checkpoint_keep_permanent_every": "50%",
        "arm": arms,
        "wandb.group": "paper_supervision_sweep",
    }
)

EXPERIMENT_GRID = grid(__file__, torchrun("scripts/train_dual_stream.py"), sweep, num_nodes=2)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
