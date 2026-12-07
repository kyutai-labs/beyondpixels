"""App. H.1, Table 12 (SCWM): trains transition models on the MAGNET / HOVER worlds, and the control.

Inputs:  rolesynth_data.py's ability mixes.
Outputs: <run>/checkpoint-<step>/ per arm.
Compute: ~86 GPU-h (base) + ~160 GPU-h (k20).

Two stages, run in order (APPF1_STAGE):

    base   (default)  1 job: the ability arm, the Figure 5 recipe on `zoo2_abilities`
    k20               2 jobs: the k=20 self-forcing fine-tune of the ability arm and of the
                      control, each on its own data

    cd <repo> && uv run python sweeps/paper/appf1_scwm_abilities_train.py cmd
    cd <repo> && APPF1_STAGE=k20 uv run python sweeps/paper/appf1_scwm_abilities_train.py cmd

    arm         data (rolesynth_data.py)                               old counterpart (v3)
    abilities   zoo2_abilities: zoo2_lobby:10 zoo2_bedlam:2            zoo_abilities_704w
                zoo2_magnet_duel:12 zoo2_hover_duel:12                 (+ _k20, the headline)
    control     zoo2_only = SynthZoo: zoo2_lobby:30 zoo2_bedlam:6      zoo_only_704w
                the SAME base model as Figure 5's synth_zoo arm, which is why it is not
                retrained here (PAPER_CHECKPOINTS["policy_synth_zoo"], or fig4_policy_train's
                run under PAPER_CKPTS=retrained)

The two data mixes are volume-matched (36 seed-jobs each) and share the zoo2 opposition, so the
control differs from the ability arm by the ability clips alone - the old `zoo_only` design.

THE RECIPE IS FIGURE 4's (fig4_policy_train.py, copied arg for arg), not Table 1's 10 fps one:
- it is the recipe this repo trains on RoLeSynth data: the 21-key vocabulary
  (config/actions/rocket_league_v3_abilities.yaml, via dataset/rosc_rolesynth), action_dim 21;
- the control then IS a paper checkpoint, so only the ability arm costs a base run;
- it is 20 fps with an 80-frame window, the rate of the old probe (2 s + 2 s = 40 + 40 frames),
  and k=20 is then 1 s of unroll, exactly the old headline's pass.
- every car's actions are conditioned in training (ego_actions_only false, 10 % per-car dropout).
  That matters: in a zoo2_*_duel the two ability players are team 1 (player_id 1002/1003), never
  the lowest-player_id ego car the default inference conditions on. The probe therefore
  conditions all four cars (in distribution for this recipe); a Table 1-style ego-only model
  could never be shown the key at all.
Normalization is the corpus stats file (v7, the model default) for both arms, as in Figure 5,
so the control is unchanged. (The old v3 arms used stats over a union including the duels.)

The k20 stage is t5_self_forcing.py's fine-tune on this recipe: weights-only warm start from the
parent's checkpoint-100000, 20k steps, a 200-step warmup then constant lr at 0.3x the parent's
peak scaled by sqrt(batch / 128), `run.compile=false`. Batch 16 matches per GPU (the parent's is
128; the old pass ran 3): every unrolled frame keeps its 10 sampler steps' activations. NOT
MEASURED on a GPU; if it OOMs, `run.unroll_grad=last_step`.

Footprint: base 1 node x ~10.7 h (Figure 5's measured 2.60 steps/s) ~ 86 GPU-h; k20 2 nodes x
~10 h (the old 20 fps k=20 pass took 10.5 h) ~ 160 GPU-h. The probe is
appf1_scwm_abilities_probe.py.
"""

import fig4_policy_train
from _paper import checkpoint, grid, recipe, run_dir, self_forcing, stage, torchrun
from rolesynth_data import ability_mix_index, mix_index

DATA = {
    "abilities": ability_mix_index("zoo2_abilities"),
    "control": mix_index("zoo2_only"),
}

# --- base: the ability arm, Figure 5's recipe verbatim ---------------------------------------
base_sweep = {k: v for k, v in fig4_policy_train.sweep.items() if k not in ("arm", "wandb.group")}
base_sweep["arm"] = {
    "abilities": {
        "wandb.name": "paper-appf1-scwm-abilities",
        "dataset.train_webdataset_index": DATA["abilities"],
    }
}
base_sweep["wandb.group"] = "paper_appf1_scwm_abilities"

BASE = grid(__file__, torchrun("scripts/train_physical_world_model.py"), base_sweep)


def base_checkpoint(arm: str) -> str:
    """The k20 stage's parent: this sweep's ability run, or Figure 5's synth_zoo model."""
    if arm == "abilities":
        return f"{run_dir(BASE, arm='abilities')}/checkpoint-{fig4_policy_train.STEPS}"
    return checkpoint("policy_synth_zoo")


# --- k20: self-forcing on both ---------------------------------------------------------------
k20_sweep = {
    "run.output_dir": "{{launcheon.exp.log_dir}}",
    **recipe(fig4_policy_train.sweep),
    "arm": {
        arm: {
            "wandb.name": f"paper-appf1-scwm-{arm}-k20",
            "dataset.train_webdataset_index": index,
            "run.finetune_from": base_checkpoint(arm),
        }
        for arm, index in DATA.items()
    },
    "run.unroll_steps": 20,
    # 16 matches per GPU; the parent's lr is the train config's default, 1e-4
    **self_forcing(fig4_policy_train.sweep, batch=16, parent_lr=1e-4),
    "wandb.group": "paper_appf1_scwm_abilities",
}

K20 = grid(__file__, torchrun("scripts/train_physical_world_model.py"), k20_sweep)

EXPERIMENT_GRID = stage("APPF1_STAGE", {"base": BASE, "k20": K20})

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
