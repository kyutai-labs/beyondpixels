"""Figure 5 right and Section 4.3 (policy bias): trains five transition models that differ only in their data.

Inputs:  the corpus and the RoLeSynth mixes (rolesynth_data.py).
Outputs: <run>/checkpoint-100000/ per arm.
Compute: ~430 GPU-h (5 arms x 1 node x ~11 h).

    arm                    training data                                   paper label
    rosc                   recorded Rocket Science, physics train_label_v4  RoSc
    synth_rosc             RoLeSynth all_normal (normal_only)               SynthRoSc
    synth_zoo              RoLeSynth zoo2 (zoo2_only)                       SynthZoo
    rosc_synth_rosc        RoSc + SynthRoSc, 50/50 by frames                RoSc + SynthRoSc
    rosc_synth_zoo         RoSc + SynthZoo, 50/50 by frames                 RoSc + SynthZoo

The synthetic data comes from rolesynth_data.py (ROLESYNTH_DATA picks the paper's copy, the
default, or a regenerated one).

THE RECIPE is the 20 fps flow recipe, NOT the 10 fps Table 1 transition model:
teacher-forced rectified flow on the state delta, tau ~ logit-normal, a 4 s window (80 frames at
20 fps), 1024 x 10 (~197 M), Muon, batch 128 with a 10k-step ramp, 100k steps.

HELD FIXED ACROSS ARMS, in dataset/rosc_rolesynth.yaml: the 21-key action vocabulary (the
corpus never presses the two invented ability keys, so they are always zero there), the RoSc
stats file (v7, the model default) for every arm, the recorded validation split, and
`omit_replays` (a verified no-op on synthetic data). Because the replay cut removes ~17% of the
corpus half, the two mixes deliver 45/55 RoSc/synthetic to the model, not 50/50.

Ten durable checkpoints per arm (`checkpoint_keep_permanent_every: 10%`), the one deliberate
departure from the reference run.

Footprint: 5 arms x 1 node (8 GPUs) x ~10.7 h measured (2.60 steps/s) -> ~430 GPU-hours. The
cross-evaluation is fig4_cross_eval.py.
"""

from _paper import CFG, CORPUS_TRAIN, grid, torchrun
from rolesynth_data import mix_index

STEPS = 100_000

ARMS = {
    "rosc": CORPUS_TRAIN,
    "synth_rosc": mix_index("normal_only"),
    "synth_zoo": mix_index("zoo2_only"),
    "rosc_synth_rosc": mix_index("corpus_plus_normal"),
    "rosc_synth_zoo": mix_index("corpus_plus_zoo2"),
}

sweep = {
    "run.output_dir": "{{launcheon.exp.log_dir}}",
    "dataset": "rosc_rolesynth",
    "arm": {
        name: {
            "wandb.name": f"paper-fig4-policy-{name}",
            "dataset.train_webdataset_index": index,
        }
        for name, index in ARMS.items()
    },
    "optim.name": "muon",
    f"{CFG}.fps": 20,
    f"{CFG}.clip_length": 80,
    f"{CFG}.context_length": 79,
    f"{CFG}.flow_target": "delta",
    f"{CFG}.teacher_forced": True,
    f"{CFG}.tau_sampling": "logit_normal",
    f"{CFG}.action_dim": 21,
    # No auto-submitted in-training evals (they need a 20 fps renderer that is not released);
    # the Figure 5 numbers come from fig4_cross_eval.py.
    "metrics.downstream_eval": False,
    "run.steps": STEPS + 1,
    "run.batch_size": 128,
    "run.batch_rampup_steps": STEPS // 10,
    "run.checkpoint_keep_permanent_every": "10%",
    "optim.optimizer.betas": "[0.9,0.95]",
    "optim.scheduler.constant_steps": 79_000,
    "optim.scheduler.decay_steps": 20_001,
    "wandb.group": "paper_fig4_policy",
}

EXPERIMENT_GRID = grid(__file__, torchrun("scripts/train_physical_world_model.py"), sweep)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
