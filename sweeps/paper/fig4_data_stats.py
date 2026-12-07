"""Figure 5 left and middle-top (policy bias; definitions in Table 17): behaviour statistics of the data (no model).

Inputs:  the corpus and the RoLeSynth mixes.
Outputs: <run>/results.json; figure: scripts/figures/fig4.py.
Compute: CPU only.

    FIG4_STATS_STAGE=collect  (default)  one CPU job per source: scripts/audit_profile_bias.py
                                         collect -> <run dir>/bank.npz (per-match summaries)
    FIG4_STATS_STAGE=report              once every collect job has finished: two reports, each
                                         <run dir>/results.json

    report      sources                                   what the paper reads off it
    datasize    RoSc train (1,000 whole matches)          Figure 5 left: `flatness`, the four
                                                          statistics on a random 25/50/100% of
                                                          the matches (--flat-seed 0)
    sources     RoSc train (reference) and test,          Figure 5 middle-top:
                SynthRoSc and SynthZoo of engines v7,     `metrics.<src>.kickoff_all4_frac_go`
                v6 (the Figure 5 right models' data)      with `ci95`; Table 17: `metrics`, and
                and pre-v6 (the submitted figure's)       `gap` (relative to RoSc train, 5%
                                                          verdicts), 1,000 match resamples

Every source is read the same way: whole matches by match id, out of an index of physics shards
(scripts/rolesynth_matches.py), at most 1,000 per source (a v6 test split holds ~900 matches, a released v7 test.json ~370).
The synthetic sources are the held-out test splits. The kickoff rush is measured from the
countdown RELEASE, because RoSc freezes the cars after the reset (v7 does too, v6 did not).

Footprint: 8 collect jobs + 2 report jobs, CPU only (32 cores, < 30 min each).
"""

from _paper import CORPUS_TEST, CORPUS_TRAIN, ROLESYNTH, cpu, grid, python, run_dir, stage

_SYN = ROLESYNTH
SPLIT = "test_index.json"
SOURCES = {
    "rosc_train": CORPUS_TRAIN,
    "rosc_test": CORPUS_TEST,
    "synth_rosc_v7": f"{_SYN}/synth_rosc/test.json",
    "synth_zoo_v7": f"{_SYN}/synth_zoo/test.json",
    "synth_rosc_v6": f"{_SYN}/pwm_mixes_v6/normal_only/{SPLIT}",
    "synth_zoo_v6": f"{_SYN}/pwm_mixes_v6/zoo2_only/{SPLIT}",
    "synth_rosc_prev6": f"{_SYN}/pwm_mixes_v2/normal_only/{SPLIT}",
    "synth_zoo_prev6": f"{_SYN}/pwm_mixes_v4/zoo2_only/{SPLIT}",
}

collect_sweep = {
    "source": {name: {"index": index} for name, index in SOURCES.items()},
    "matches": 1000,
    "workers": 30,
    "out": "{{launcheon.exp.log_dir}}/bank.npz",
}

COLLECT = grid(
    __file__,
    python("scripts/audit_profile_bias.py collect"),
    collect_sweep,
    argparse=True,
    **cpu(32, hours=2, mem_gb=240),
)


def bank(name: str) -> str:
    return f"{name}={run_dir(COLLECT, source=name)}/bank.npz"


report_sweep = {
    "report": {
        "datasize": {"source": bank("rosc_train"), "flat-seed": 0},
        "sources": {
            "source": " ".join(bank(n) for n in SOURCES),
            "reference": "rosc_train",
            "bootstrap": 1000,
            "bootstrap-jobs": 32,
        },
    },
    "out-json": "{{launcheon.exp.log_dir}}/results.json",
    "fig-dir": "{{launcheon.exp.log_dir}}/figures",
}

REPORT = grid(
    __file__,
    python("scripts/audit_profile_bias.py report"),
    report_sweep,
    argparse=True,
    **cpu(32, hours=2, mem_gb=240),
)

EXPERIMENT_GRID = stage("FIG4_STATS_STAGE", {"collect": COLLECT, "report": REPORT})

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
