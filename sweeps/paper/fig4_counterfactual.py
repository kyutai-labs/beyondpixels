"""Figure 5 middle-bottom (policy bias): counterfactual inputs to the SynthZoo transition model.

Inputs:  fig4_policy_train.py's synth_zoo model, a kickoff clip bank.
Outputs: <run>/results.json.
Compute: ~64 GPU-h (stages bank, dump, score).

Car slot 0's keys are overridden for 3 s after the kickoff while the other three cars keep their
recorded keys, three ways, on the same frozen kickoff clips:

    recorded   its own recorded keys (the baseline)          paper: 43% rush the ball
    none       no key pressed (still conditioned)            paper: 25%
    reverse    the brake/reverse key (S) held                paper:  0%  (the instrument check)

"Rushes" = >= 400 uu toward the kickoff centre within 2 s (audit_profile_bias.COMMIT_UU/_F),
95% intervals from 200 bootstrap resamples over clips, paired across the three inputs.

Three stages, in order (FIG4_CF_STAGE):

    bank     (default) scripts/build_kickoff_clip_bank.py, once per prompt set: 384 kickoff clips
             (80-frame prompt, kickoff 8 frames before its end), frozen to <run dir>/clips_*.npz
    dump     scripts/dump_e1_rollouts.py, prompt set x input: 6 jobs, flow head, 2 samples per
             clip at a pinned seed (identical noise across the three inputs), 120 generated frames
    score    scripts/e1_input_matters.py -> <run dir>/results.json: per prompt set, the model's
             three inputs (`model`) and the recorded continuation of the same clips (`data`)

TWO PROMPT SETS. `synth_zoo`: simulated SynthZoo kickoffs (zoo2_only's test split), which is what
the paper's figure used. `rosc`: real RoSc kickoffs (the recorded test split), the control.
On the RoSc kickoffs an earlier rerun found every Figure 5 model at ~0-2% under `none`, so the
25% is a property of simulated kickoffs (or of the old model), not a habit that survives on real data.

THE MODEL. This scores the SynthZoo arm of fig4_policy_train.py (PAPER_CHECKPOINTS
["policy_synth_zoo"], or PAPER_CKPTS=retrained). The paper's 43/25/0 came from an earlier
SynthZoo model (a 704-wide deterministic head after a k=20 unroll fine-tune) that is not part
of this release, so
expect different numbers here; its banked rollouts re-score to the published table with
e1_input_matters.py.

Footprint: 2 bank jobs + 6 dump jobs, 8 GPUs each, ~1 h each -> ~64 GPU-hours; 4 CPU score jobs.
"""

from _paper import CORPUS_TEST, cpu, grid, python, run_dir, stage, torchrun
from fig4_cross_eval import model_checkpoint
from rolesynth_data import mix_index

MODEL = model_checkpoint("synth_zoo")
PROMPTS = {
    "synth_zoo": mix_index("zoo2_only", "test_index.json"),
    "rosc": CORPUS_TEST,
}
INPUTS = ("recorded", "none", "reverse")

bank_sweep = {
    "prompts": {name: {"test-webdataset-index": index} for name, index in PROMPTS.items()},
    "spec-checkpoint": MODEL,
    "clips": 384,
    "context": 80,
    "horizon": 600,
    "kickoff-prompt-frames": 8,
    "search-window": 2000,
    "seed": 2025,
    "max-scan": 20_000,
    "out": "{{launcheon.exp.log_dir}}",
}
BANK = grid(__file__, torchrun("scripts/build_kickoff_clip_bank.py"), bank_sweep, argparse=True)

dump_sweep = {
    "rollout": {
        f"{prompts}__{inp}": {"bank": run_dir(BANK, prompts=prompts), "arm": inp}
        for prompts in PROMPTS
        for inp in INPUTS
    },
    "checkpoint": MODEL,
    "horizon": 120,
    "conditioning": "all",
    "samples": 2,
    "sampler-seed": 1729,
    "out": "{{launcheon.exp.log_dir}}",
}
DUMP = grid(__file__, torchrun("scripts/dump_e1_rollouts.py"), dump_sweep, argparse=True)


def _variants(prompts: str) -> str:
    return " ".join(f"{inp}={run_dir(DUMP, rollout=f'{prompts}__{inp}')}" for inp in INPUTS)


score_sweep = {
    "score": {
        **{
            f"{prompts}__model": {
                "label": f"{prompts}__model",
                "variant": _variants(prompts),
                "source": "gen",
            }
            for prompts in PROMPTS
        },
        # The habit in the data: the same test on the recorded continuation of the same clips
        **{
            f"{prompts}__data": {
                "label": f"{prompts}__data",
                "variant": f"recorded={run_dir(DUMP, rollout=f'{prompts}__recorded')}",
                "source": "gt",
            }
            for prompts in PROMPTS
        },
    },
    "bootstrap": 200,
    "out-json": "{{launcheon.exp.log_dir}}/results.json",
}
SCORE = grid(
    __file__,
    python("scripts/e1_input_matters.py"),
    score_sweep,
    argparse=True,
    **cpu(4, hours=1, mem_gb=64),
)

EXPERIMENT_GRID = stage("FIG4_CF_STAGE", {"bank": BANK, "dump": DUMP, "score": SCORE})

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
