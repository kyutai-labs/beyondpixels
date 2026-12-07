"""Figure 3 and Tables 5-6 (VWM side): trains the VWM size ladder.

Inputs:  the corpus latents and the codec.
Outputs: <run>/checkpoint-250000/ per width.
Compute: part of Figure 3's ~2400 GPU-h (2 nodes per width).

Table 1's VWM recipe (t1_vwm.py: diffusion forcing on the frozen DINOv3 codec's 10 fps
latents, 16 layers, 16 heads over 4 kv heads, temporal attention every 4th layer, batch 3 x 16
GPUs, 250k steps) at every width; only hidden_dim moves, as in the paper's ladder (16 layers,
GQA 16/4). Every width keeps
head_dim = width / 16 a multiple of 4, which the 2D spatial RoPE asserts.

    arm      width  head_dim  params (old ladder, same shape)
    w512       512        32     78M
    w704       704        44    145M
    w1024     1024        64    297M
    w1472     1472        92    618M
    w2048     2048       128   1189M   = Table 1's VWM (t1_vwm.py)

Two nodes x 8 GPUs per arm for ~3 days each (the 1.2B arm's budget; the small arms are
faster per step but run the same 250k steps). Score with fig3_eval_30s.py.
"""

import t1_vwm
from _paper import CFG, grid, torchrun

WIDTHS = (512, 704, 1024, 1472, 2048)

common = {k: v for k, v in t1_vwm.sweep.items() if k not in ("arm", "wandb.group")}

sweep = {
    **common,
    f"{CFG}.n_head": 16,
    f"{CFG}.n_kv_head": 4,
    f"{CFG}.n_layers": 16,
    f"{CFG}.time_attention_every": 4,
    "arm": {
        f"w{w}": {"wandb.name": f"paper-fig3-vwm-{w}w", f"{CFG}.hidden_dim": w} for w in WIDTHS
    },
    "wandb.group": "paper_fig3_vwm_ladder",
}

EXPERIMENT_GRID = grid(__file__, torchrun("scripts/train_world_model.py"), sweep, num_nodes=2)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
