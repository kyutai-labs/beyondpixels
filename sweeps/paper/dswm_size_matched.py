"""The size-matched DSWM (App. F, Tables 9-10): the parent of App. F's DSWM self-forcing (sf_dswm_vwm.py, sf_compare.py)
and the DSWM environment of App. K (scripts/rl_imagination, --env dswm).

t3_dswm.py's rel_rope DSWM with the state stream widened to 1024 (as wide as the SCWM's transition
model), the video stream narrowed to 1280 (20 heads of 64, 4 kv heads), training noise 0.05 on the
state anchor and all three modes trained (render / read / joint at 0.4 / 0.2 / 0.4): 1,158M
parameters against the SCWM's 1,157M (transition 197M + renderer 960M).

Inputs: the corpus latents and the codec. Outputs: <run dir>/checkpoint-<step>/. Compute: as Table 1's DSWM, ~1350 GPU-h (2 nodes x ~3.5 days).
"""

from _paper import CFG, grid, torchrun
from t3_dswm import _state
from t3_dswm import sweep as _base

ARM = "rel_rope_both0.05_state1024_video1280"

sweep = {
    **_base,
    "arm": {
        ARM: {
            **_state(ARM, "relative", 0.0, True),
            f"{CFG}.state_anchor_noise": 0.05,
        },
    },
    f"{CFG}.state_hidden_dim": 1024,
    f"{CFG}.hidden_dim": 1280,
    f"{CFG}.n_head": 20,
    f"{CFG}.n_kv_head": 4,
    f"{CFG}.mode_weights": "[0.4,0.2,0.4]",
    "run.checkpoint_keep_permanent_every": "10%",
    "wandb.group": "paper_dswm_size_matched",
}

EXPERIMENT_GRID = grid(__file__, torchrun("scripts/train_dual_stream.py"), sweep, num_nodes=2)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
