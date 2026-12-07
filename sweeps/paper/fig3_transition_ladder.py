"""Figure 3 and Tables 5-6 (SCWM side), and the App. K world models: trains the transition-model size ladder (13M-983M).

Inputs:  the corpus states.
Outputs: <run>/checkpoint-50000/ per width.
Compute: part of Figure 3's ~2400 GPU-h (1-2 nodes per width).

Table 1's transition recipe (t2_transition.py, arm tf_delta: teacher-forced rectified flow on
the state delta, ego actions, 10 fps, Muon, batch 288, 50k steps) at every width, depth 10
and 8 heads over 4 kv heads throughout (head_dim 32 at 256 wide, 288 at 2304): only the width
moves, as in the paper's ladder (8 heads, 10 layers). The renderer that draws them is fixed and not part of the ladder.

    arm     width  params       note
    w256      256   12.9M
    w384      384   27.4M       ~ the paper's smallest SCWM (31M on the old 20 fps stack)
    w512      512   51.4M
    w704      704   95.6M
    w1024    1024  197.1M       = Table 1's transition model (t2_transition.py tf_delta)
    w1472    1472  409.1M
    w2048    2048  787.3M
    w2304    2304  983.1M       ~ the paper's largest (993M on the old stack)

The new model is about 2.4x smaller than the old one at a given width (one token per car, no
separate game stream), so the old ladder's widths alone (256-1472) span 13M-409M here, not the
paper's 31M-1B. w2048 and w2304 extend it to the paper's top; w384 is the closest rung to its
bottom.

One 8-GPU node per arm up to 1024 wide (~6 h at 1024). run.batch_size counts matches per
GPU, and the three wide arms do not fit 288 of them on an 80 GB H100 (measured: 1472 OOMs at
288, 2048 and 2304 already at 144), so they are a second grid on 4 nodes at 72 per GPU: the
same global batch (2304 matches), the same lr and the same ramp-up (9 -> 72 per GPU). Each
grid is launched on its own:

    python sweeps/paper/fig3_transition_ladder.py cmd               # w256 ... w1024, 1 node
    LADDER=wide python sweeps/paper/fig3_transition_ladder.py cmd   # w1472 ... w2304, 4 nodes

Score with fig3_eval_30s.py, which finds each width's run through run_dir() below.
"""

import _paper
import t2_transition
from _paper import CFG, experiment, grid, stage, torchrun

NARROW = (256, 384, 512, 704, 1024)
WIDE = (1472, 2048, 2304)
WIDTHS = NARROW + WIDE

common = {k: v for k, v in t2_transition.sweep.items() if k not in ("arm", "wandb.group")}
tf_delta = {k: v for k, v in t2_transition.sweep["arm"]["tf_delta"].items() if k != "wandb.name"}

sweep = {
    **common,
    **tf_delta,
    f"{CFG}.n_head": 8,
    f"{CFG}.n_kv_heads": 4,
    f"{CFG}.n_layers": 10,
    "wandb.group": "paper_fig3_transition_ladder",
}


def arms(widths: tuple[int, ...]) -> dict:
    return {
        f"w{w}": {"wandb.name": f"paper-fig3-transition-{w}w", f"{CFG}.hidden_dim": w}
        for w in widths
    }


def ladder(widths: tuple[int, ...], **overrides):
    # "arm" before "wandb.group", as in the one-grid sweep, so the narrow runs keep their dirs
    group = sweep["wandb.group"]
    body = {k: v for k, v in sweep.items() if k != "wandb.group"}
    return {**body, **overrides, "arm": arms(widths), "wandb.group": group}


TORCHRUN = torchrun("scripts/train_physical_world_model.py")
GRIDS = {
    "narrow": grid(__file__, TORCHRUN, ladder(NARROW)),
    "wide": grid(__file__, TORCHRUN, ladder(WIDE, **{"run.batch_size": 72}), num_nodes=4),
}
EXPERIMENT_GRID = stage("LADDER", GRIDS)


def run_dir(width: int) -> str:
    """The run dir of the ladder arm `width`, whichever grid it is in."""
    return experiment(GRIDS["wide" if width in WIDE else "narrow"], arm=f"w{width}").log_dir


def checkpoint(width: int) -> str:
    """The width-`width` transition model (step 50k): the released one, or this sweep's run under
    PAPER_CKPTS=retrained. The RL-in-imagination scripts (App. K) load the ladder through it."""
    if _paper.CKPT_SOURCE == "paper":
        return _paper.checkpoint(f"transition_ladder_w{width}")
    return f"{run_dir(width)}/checkpoint-50000"


if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
