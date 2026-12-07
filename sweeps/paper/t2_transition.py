"""Table 1 (SCWM transition model) and Table 2 right: trains the transition model, 3 arms.

Inputs:  the corpus states (10 fps).
Outputs: <run>/checkpoint-50000/ per arm (tf_delta released as `transition_tf_delta`).
Compute: ~45 GPU-h per arm (1 node).

The paper's transition model is the `tf_delta` arm: teacher-forced rectified flow on the
normalised state difference, tau ~ U(0, 1), conditioned on the ego car's actions only, 1024
wide x 10 layers (~200M), Muon, batch 288, 50k steps, states at 10 fps over 4 s clips. The
two other arms move one lever each:

    tf_abs   teacher-forced, but the flow targets the next state instead of its difference
    df_abs   diffusion forcing: the past is noised too, so it has to target the absolute
             state (a delta needs the clean previous state; model.py asserts it). Read it
             against tf_abs.

Each arm is one 8-GPU node for ~10 h. Paper checkpoints: PAPER_CHECKPOINTS["transition_*"].
Score them through the renderer with t1_eval.py.
"""

from _paper import CFG, DATASET, STATS_10FPS, grid, torchrun, transition_schedule

sweep = {
    "run.output_dir": "{{launcheon.exp.log_dir}}",
    "dataset": DATASET,
    "optim.name": "muon",
    f"{CFG}.fps": 10,
    f"{CFG}.clip_length": 40,
    f"{CFG}.context_length": 39,
    f"{CFG}.stats_path": STATS_10FPS,
    f"{CFG}.ego_actions_only": True,
    f"{CFG}.tau_sampling": "uniform",
    "arm": {
        "tf_delta": {
            "wandb.name": "paper-transition-tf_delta",
            f"{CFG}.teacher_forced": True,
            f"{CFG}.flow_target": "delta",
        },
        "tf_abs": {
            "wandb.name": "paper-transition-tf_abs",
            f"{CFG}.teacher_forced": True,
            f"{CFG}.flow_target": "abs",
        },
        "df_abs": {
            "wandb.name": "paper-transition-df_abs",
            f"{CFG}.teacher_forced": False,
            f"{CFG}.flow_target": "abs",
        },
    },
    "metrics.rollout_context": 40,
    "metrics.rollout_generate": 120,
    **transition_schedule(steps=50_000, batch=288),
    "wandb.group": "paper_t2_transition",
}

EXPERIMENT_GRID = grid(__file__, torchrun("scripts/train_physical_world_model.py"), sweep)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
