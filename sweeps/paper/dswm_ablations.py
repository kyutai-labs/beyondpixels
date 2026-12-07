"""App. F, Table 9: the Table 1 DSWM retrained with anchor noise, with all three modes,
and with both.

Inputs:  the corpus latents and states, the codec.
Outputs: <run>/checkpoint-250000/ per arm (scored by dswm_ablations_eval.py).
Compute: as Table 1's DSWM, ~1350 GPU-h per arm (2 nodes), 5 arms.

t3_dswm.py's rel_rope DSWM with one change per arm:

    arm                           anchor noise sigma   mode weights (render, read, joint)
    rel_rope_anchor_noise0.05     0.05                 0, 0, 1 (the paper's joint-only)
    rel_rope_anchor_noise0.2      0.2                  0, 0, 1
    rel_rope_modes                0                    0.4, 0.2, 0.4
    rel_rope_both0.05             0.05                 0.4, 0.2, 0.4
    rel_rope_both0.2              0.2                  0.4, 0.2, 0.4

Anchor noise: per-clip sigma ~ U(0, max), in whitened units, on the clean previous absolute state
every state token carries (flags clean), so the model learns to cope with its own states. The
size-matched row is dswm_size_matched.py (both fixes at 0.05, wider state stream).
"""

from _paper import CFG, grid, torchrun
from t3_dswm import _state
from t3_dswm import sweep as _base

JOINT, ALL_MODES = "[0.0,0.0,1.0]", "[0.4,0.2,0.4]"


def _arm(name: str, anchor_noise: float | None, modes: str) -> dict:
    arm = {**_state(name, "relative", 0.0, True), f"{CFG}.mode_weights": modes}
    if anchor_noise is not None:
        arm[f"{CFG}.state_anchor_noise"] = anchor_noise
    return arm


sweep = {
    **{k: v for k, v in _base.items() if k != f"{CFG}.mode_weights"},
    "arm": {
        "rel_rope_anchor_noise0.05": _arm("rel_rope_anchor_noise0.05", 0.05, JOINT),
        "rel_rope_anchor_noise0.2": _arm("rel_rope_anchor_noise0.2", 0.2, JOINT),
        "rel_rope_modes": _arm("rel_rope_modes", None, ALL_MODES),
        "rel_rope_both0.05": _arm("rel_rope_both0.05", 0.05, ALL_MODES),
        "rel_rope_both0.2": _arm("rel_rope_both0.2", 0.2, ALL_MODES),
    },
    "run.checkpoint_keep_permanent_every": "10%",
    "wandb.group": "paper_dswm_ablations",
}

EXPERIMENT_GRID = grid(__file__, torchrun("scripts/train_dual_stream.py"), sweep, num_nodes=2)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
