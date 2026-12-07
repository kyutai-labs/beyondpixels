"""Section 4.1, Figure 3 right and Figure 4: step cost and weights against model size.

Inputs:  the ladder configs (random init) and Table 1's models.
Outputs: bench JSONs in <run>/; figure: scripts/figures/fig3.py.
Compute: ~16 GPU-h.

What it prices, per latent frame (0.1 s of play, two 20 fps video frames), eager and under
torch.compile, at batch 1 and then doubling to the memory wall on one H100 per item:

    pwm    the transition model's 10 fps step alone      "one step takes X ms with compile"
    scwm   transition step + renderer step + codec        SCWM ~4x faster than VWM at batch 1,
           decode, one row per player (a transition       6.6x / 9-10x cheaper per player at
           row carries a 4-player match)                  large batch
    vwm    VWM step + codec decode, one row per player

Arms (one 8-GPU node each; the items are sharded over the 8 ranks, no collectives):

    ladder        random-init transition models at every fig3_transition_ladder.py width, and
                  VWMs at every fig3_vwm_ladder.py width (Table 1's VWM config, hidden_dim
                  overridden), against Table 1's renderer: latency and weights against params
                  need no trained weights, which is what lets this run before the ladders train
    table1        Table 1's trained transition model, renderer and VWM (PAPER_CKPTS applies)
    speedups      not a paper number: prices the output-preserving rollout speedups on Table
                  1's transition model and renderer (pwm + scwm stacks). eager_legacy vs
                  eager is the FrozenContext change (bit-identical); graphs is the opt-in
                  CUDA-graphed denoise step (rollout_states(compile_mode="reduce-overhead"));
                  decode kv_cache is the renderer's decoder kv-cache (NOT output-identical,
                  priced only). scripts/figures/speedups.py tabulates the ratios. Its items
                  carry "mode"/"decode" keys, which fig3.py skips

The renderer and the VWM build their codec from their config's codec_checkpoint, which must
exist on disk. Each item writes <run dir>/bench_<item>.json; scripts/figures/fig3.py reads them and
writes the Sec 4.1 ratios. Roughly 1-2 h per arm, dominated by the VWM
batch sweeps.
"""

import fig3_transition_ladder
import fig3_vwm_ladder
from _paper import checkpoint, grid, torchrun


def csv(values) -> str:
    return ",".join(str(v) for v in values)


RENDERER = checkpoint("renderer_ego_ball_rope")
VWM = checkpoint("vwm")

sweep = {
    "output-dir": "{{launcheon.exp.log_dir}}",
    "renderer-checkpoint": RENDERER,
    "stacks": "pwm,scwm,vwm",
    "compile-modes": "eager,compile",
    "decoder-context": 16,
    "arm": {
        "ladder": {
            "pwm-widths": csv(fig3_transition_ladder.WIDTHS),
            "vwm-checkpoint": VWM,
            "vwm-widths": csv(fig3_vwm_ladder.WIDTHS),
        },
        "table1": {
            "pwm-checkpoints": checkpoint("transition_tf_delta"),
            "vwm-checkpoints": VWM,
        },
        "speedups": {
            "pwm-checkpoints": checkpoint("transition_tf_delta"),
            "stacks": "pwm,scwm",
            "compile-modes": "eager_legacy,eager,compile,graphs",
            "decode-modes": "window,kv_cache",
        },
        # the transition-model half of `speedups`; needs no codec, so it runs while the
        # codec checkpoint is off disk
        "speedups_pwm": {
            "pwm-checkpoints": checkpoint("transition_tf_delta"),
            "stacks": "pwm",
            "compile-modes": "eager_legacy,eager,compile,graphs",
        },
    },
}

EXPERIMENT_GRID = grid(
    __file__,
    torchrun("scripts/bench/bench_efficiency.py"),
    sweep,
    argparse=True,
)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
