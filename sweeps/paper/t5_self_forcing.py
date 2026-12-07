"""App. D, Table 7: self-forcing fine-tunes of the SCWM transition model (k = 8, 20).

Inputs:  the Table 1 transition model.
Outputs: <run>/checkpoint-20000/ per arm.
Compute: 1 node per arm, ~8-15 h.

`run.unroll_steps=k` makes the last k frames of every 40-frame training window a real
KV-cached rollout of the model's own frames - the full 10-step sampler and the finalization,
exactly the serving loop - trained through, with the loss on the decoded absolute state
(PhysicalWorldModel.forward_unrolled). The first 40-k frames keep the usual teacher-forced
loss. On the paper's earlier 20 fps model k=20 was 1 s of rollout; here it is 2 s at 10 fps.

    arm   unroll                                  parent
    k8    8 frames (0.8 s)                        Table 1's tf_delta transition model
    k20   20 frames (2 s), half the window        (the paper's, or t2_transition.py's run
                                                  under PAPER_CKPTS=retrained)

The recipe is the parent's (t2_transition.py, arm tf_delta: architecture, data, Muon) with
the old fine-tune's changes, carried over:
- a weights-only warm start (`run.finetune_from`; fresh optimizer, step counter, W&B run),
  from the parent's EMA weights, which is what its checkpoint holds;
- 20k steps, a 200-step warmup, then a constant lr at 0.3x the parent's peak (the old pass
  used 3e-5 against its parent's 1e-4: fine-tuning a converged model at the training lr
  mostly forgets), scaled by sqrt(batch / 288) for the smaller batch below;
- `run.compile=false`: the unroll is a loop of single-frame KV-cached calls that would
  recompile every step, and the compiled trunk is a small part of a step here.

The batch is 32 matches per GPU instead of the parent's 288: every unrolled frame keeps the
activations of its 10 sampler steps for the backward (k=20: ~220 single-frame trunk calls
held at once), which is not affordable at 288. NOT MEASURED on a GPU yet - k=20 is the arm to
watch for OOM; `run.unroll_grad=last_step` (autograd through each frame's last sampler step
only) is the fallback, ~10x less activation memory.

These runs are also App. F's self-forced SCWM rows (tab:dswm-retrains), scored there at three
sampling seeds by sf_scwm_eval.py. One 8-GPU node per arm, roughly 8-15 h each (the 20 fps k=20 pass took 10.5 h, k=8 ~2.2x
less). Checkpoints are scored by t5_eval.py (SCORE=video: renderer, gFID & state errors;
SCORE=states: state metrics incl. the per-action response).
"""

import t2_transition
from _paper import checkpoint, grid, recipe, self_forcing, torchrun

TF_DELTA = {k: v for k, v in t2_transition.sweep["arm"]["tf_delta"].items() if k != "wandb.name"}

sweep = {
    "run.output_dir": "{{launcheon.exp.log_dir}}",
    # The tf_delta arm's architecture and data, verbatim.
    **recipe(t2_transition.sweep),
    **TF_DELTA,
    "run.finetune_from": checkpoint("transition_tf_delta"),
    "arm": {
        "k8": {"wandb.name": "paper-t5-self-forcing-k8", "run.unroll_steps": 8},
        "k20": {"wandb.name": "paper-t5-self-forcing-k20", "run.unroll_steps": 20},
    },
    # 32 matches per GPU instead of the parent's 288 (see the docstring)
    **self_forcing(
        t2_transition.sweep, batch=32, parent_lr=t2_transition.sweep["optim.optimizer.lr"]
    ),
    "wandb.group": "paper_t5_self_forcing",
}

EXPERIMENT_GRID = grid(__file__, torchrun("scripts/train_physical_world_model.py"), sweep)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
