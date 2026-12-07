"""Figure 5 right (policy bias): scores the five fig4_policy_train.py models on the three data sources.

Inputs:  the five models, the three test splits.
Outputs: <cell>/results.json (15 cells); figure: scripts/figures/fig4.py.
Compute: ~60 GPU-h.

    model \\ test     RoSc (recorded)   SynthRoSc (normal_only)   SynthZoo (zoo2_only)
    rosc                    home              away                      away
    synth_rosc              away              home                      away
    synth_zoo               away              away                      home
    rosc_synth_rosc       partial            partial                    away
    rosc_synth_zoo        partial             away                     partial

15 cells, one 8-GPU job each: `scripts/eval_physical_wm_metrics.py` with `test_index` set to the
source and `output_json` writing `<cell dir>/results.json` (metrics_wm/*, delta/*, actions/*, and
the checkpoint and splits it was scored on). One free-running rollout per clip from an 80-frame
prompt; `delta/*` scores the per-frame change (drift-free), `metrics_wm/*` the accumulated state.

The figure (scripts/figures/fig4.py) normalises every cell by the cell of the model trained on
that source alone and plots each model's worst case over the three sources:

    physics    the ego car's next-frame position error, `delta/position_error_ego` (the caption's
               definition), or `--physics frechet` = the motion-cloud Frechet distance
               `delta/frechet_distance`, which is what the text's "1.6x" for RoSc + SynthZoo
               matches (1.58x; ego next-frame gives 1.10x)
    behaviour  the other three cars and the ball, `delta/position_error_{others,ball}`, worst of
               the two (5.8x = the RoSc model's ball error on SynthZoo)

The paper's cells were run serially in one job, which wrote one
`cross_<arm>__on__<split>.json` per cell into a single directory; fig4.py reads that layout too.

PAPER_CKPTS=retrained scores fig4_policy_train.py's runs instead of the paper's checkpoints;
ROLESYNTH_DATA=regenerated scores on rolesynth_data.py's synthetic test splits.

Footprint: 15 jobs x 8 GPUs x ~0.5 h (the synthetic splits are ~11x the recorded one in windows)
-> ~60 GPU-hours.
"""

from _paper import CORPUS_TEST, checkpoint, grid, torchrun
from fig4_policy_train import ARMS
from rolesynth_data import mix_index

SOURCES = {
    "rosc": CORPUS_TEST,
    "synth_rosc": mix_index("normal_only", "test_index.json"),
    "synth_zoo": mix_index("zoo2_only", "test_index.json"),
}


def model_checkpoint(model: str) -> str:
    # eval_jobs reads the run config two levels up from the checkpoint FILE
    return f"{checkpoint(f'policy_{model}')}/checkpoint.pth"


sweep = {
    "cell": {
        f"{model}__on__{source}": {
            "wandb_run_name": f"fig4_cross_{model}__on__{source}",
            "checkpoint": model_checkpoint(model),
            "test_index": index,
        }
        for model in ARMS
        for source, index in SOURCES.items()
    },
    "output_dir": "{{launcheon.exp.log_dir}}",
    "output_json": "{{launcheon.exp.log_dir}}/results.json",
    # Cross-evaluation cells, not training-run metrics: an away-split number logged into a
    # model's own training run would misrepresent it.
    "wandb_mode": "disabled",
}

EXPERIMENT_GRID = grid(__file__, torchrun("scripts/eval_physical_wm_metrics.py"), sweep)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
