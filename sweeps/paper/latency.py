"""Latency and memory study (Figure 4): what one 0.1 s step costs for each model.

Inputs:  Table 1's models and the transition ladder widths (random init).
Outputs: bench JSONs in <run>/; summary: scripts/figures/latency.py.
Compute: 4 nodes x ~2 h (<= 64 GPU-h).

The latency and memory study: what one 0.1 s step costs on an H100, for the transition model
alone and for each whole world model with its rendering, scripts/bench/bench_efficiency.py.

    pwm    the transition model alone (Table 1's, and every fig3_transition_ladder.py width)
    scwm   transition model + Table 1's renderer + codec decode
    vwm    Table 1's VWM (1.2B) + codec decode
    dswm   Table 1's DSWM (dswm_rel_rope; joint denoise of state and video tokens, cache write
           at the eval's re-noise levels) + codec decode

Per (stack, model, mode, batch): steady-state latency with the cache full (per-step samples,
mean / std / p50 / p90 / p99 / min / max, host wall clock and GPU events), the per-component
split and the cache-append laps, prefill from a cold context and compile time, memory (weights,
kv cache, workspace, peak allocated and reserved), the batch doubled to the memory wall, and
the compiled-vs-eager max abs diff; each JSON records the GPU, driver, torch and CUDA.

Arms, one 8-GPU node each (4 nodes, 32 GPUs, at once):

    table1          Table 1's models, eager / compile / graphs (graphs: the transition
                    model's CUDA-graphed step, pwm and scwm only), and the transition model at
                    1, 2, 4 sampler steps (10, its own, is the plain item; App. H.2). 200 timed
                    steps up to batch 16, 50 past it, after 20 warm-up steps
    table1_repeat   the same items again (--repeat 1 only labels it, and names its run dir):
                    running at the same time as table1 it lands on another node, so the pair
                    gives the run-to-run spread across nodes
    ladder          every ladder width, random init (latency does not depend on the weights;
                    `weights_source` says so), alone (pwm) and inside scwm with Table 1's
                    renderer, eager and compile
    alone           the interference control: Table 1's pwm and scwm, eager and compile, run by
                    one rank of a whole node (--active-ranks 1) while table1 runs the same
                    items in the shared 8-rank layout

PAPER_CKPTS=retrained points table1, table1_repeat and alone at the retrained runs. About 2 h
of wall clock per node, 64 GPU-hours at most (the DSWM and VWM batch sweeps dominate).

    cd <repo> && uv run python sweeps/paper/latency.py cmd       # print the 4 jobs
    cd <repo> && uv run python sweeps/paper/latency.py submit
    cd <repo> && uv run python scripts/figures/latency.py \\
        --bench-dir $LOG_ROOT/latency --output-dir figures/latency
"""

import fig3_transition_ladder
from _paper import checkpoint, grid, torchrun


def csv(values) -> str:
    return ",".join(str(v) for v in values)


TRANSITION = checkpoint("transition_tf_delta")
TABLE1 = {
    "stacks": "pwm,scwm,vwm,dswm",
    "pwm-checkpoints": TRANSITION,
    "vwm-checkpoints": checkpoint("vwm"),
    "dswm-checkpoints": checkpoint("dswm_rel_rope"),
    "compile-modes": "eager,compile,graphs",
    "sampler-steps": "1,2,4",
}

sweep = {
    "output-dir": "{{launcheon.exp.log_dir}}",
    "renderer-checkpoint": checkpoint("renderer_ego_ball_rope"),
    "decoder-context": 16,
    "warmup": 20,
    "iters": 200,
    "arm": {
        "table1": TABLE1,
        "table1_repeat": TABLE1 | {"repeat": 1},
        "ladder": {
            "stacks": "pwm,scwm",
            "pwm-widths": csv(fig3_transition_ladder.WIDTHS),
            "compile-modes": "eager,compile",
        },
        "alone": {
            "stacks": "pwm,scwm",
            "pwm-checkpoints": TRANSITION,
            "compile-modes": "eager,compile",
            "active-ranks": 1,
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
