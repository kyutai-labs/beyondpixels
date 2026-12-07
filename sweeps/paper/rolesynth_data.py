"""Section 3.3, Figure 5, App. H.1: generates the RoLeSynth data and the training mixes.

Inputs:  packages/rlsynth, the corpus train index (for the RoSc + synthetic mixes).
Outputs: trajectory shards and mix indexes under LOG_ROOT/rolesynth_data.
Compute: CPU only: 72 generate jobs x 32 cores x ~10 min, then minutes for the mixes.

Two CPU-only stages, run in order (nothing here touches a GPU):

    ROLESYNTH_STAGE=generate  (default)  72 jobs, one per (game profile, seed-job): generate
                                         500 matches of 300 s with packages/rlsynth and pack them
    ROLESYNTH_STAGE=mixes                1 job, once every generate job has finished: build
                                         normal_only, zoo2_only, stats_union (symlink mixes with a
                                         5% hashed test split) and corpus_plus_normal,
                                         corpus_plus_zoo2 (RoSc + synthetic, 50/50 by frames)

    cd <repo> && uv run python sweeps/paper/rolesynth_data.py cmd
    cd <repo> && ROLESYNTH_STAGE=mixes uv run python sweeps/paper/rolesynth_data.py cmd

Two more stages feed Appendix H.1 only (appf1_scwm_abilities_*.py), and leave every job above
untouched (same names, same run dirs):

    ROLESYNTH_STAGE=abilities       24 jobs: zoo2_magnet_duel and zoo2_hover_duel, 12 seed-jobs
                                    each, in the world each ability needs
    ROLESYNTH_STAGE=ability_mixes   1 job, after `abilities` (and with the zoo2 data of
                                    `generate` available): zoo2_abilities, the ability-arm
                                    training mix, and the probe's prompt_zoo2_{magnet,hover}_duel

    mix               profile seed-jobs                                          as in the old
    zoo2_abilities    zoo2_lobby:10 zoo2_bedlam:2 zoo2_magnet_duel:12             zoo_abilities
                      zoo2_hover_duel:12  (36, volume-matched to zoo2_only)        (pwm_mixes_v3)
    prompt_zoo2_*     the ability duel alone, :12; its test_index.json holds out exactly the
                      matches zoo2_abilities holds out (same tags, same hash salt)

The old (v3) mixes were the same recipe on the first policy zoo (`zoo_*`); v6 ships both, and
zoo2 is what SynthZoo, and so the control arm (zoo2_only), is made of.

    paper name   game profile(s)                     seed-jobs   matches   frames (as built)
    SynthRoSc    all_normal                              36       18,000   102.8 M
    SynthZoo     zoo2_lobby + zoo2_bedlam (5:1)        30 + 6     18,000    86.6 M

WHICH DATA (`ROLESYNTH_DATA`), read by every sweep that imports `mix_index` from here:

    paper        the v6 data the paper's models were trained on (PAPER_SYNTH / PAPER_MIXED below;
                 not released)
    regenerated  what the stages above write under LOG_ROOT/rolesynth_data with the checkout they
                 run from
    v7           (default) the released data: the calibrated engine v7 (see the RoLeSynth card): the stages write the
                 trajectories under V7_TRAJECTORIES and the five mixes under V7_MIXES. The Figure 5
                 sweeps read normal_only and zoo2_only from the released, flat folders
                 (kyutai/RoLeSynth: rolesynth/synth_rosc, rolesynth/synth_zoo, with train / val /
                 test.json split by whole shards), and the corpus_plus_* mixes from V7_MIXES.
                 Physics members are gzipped (.physics.gz), match ids carry the game profile, and
                 generation.json records "engine": "v7".

    cd <repo> && ROLESYNTH_DATA=v7 uv run python sweeps/paper/rolesynth_data.py submit
    cd <repo> && ROLESYNTH_DATA=v7 ROLESYNTH_STAGE=mixes uv run python sweeps/paper/rolesynth_data.py submit

Seeds are `1 + 1000 k` for seed-job k, as in the paper's generation. A v6 run (an engine checkout at
the paper's commit) is byte-identical to the paper's data; a v7 run is a pure function of its seed.

Footprint: each generate job is 32 cores, no GPU (v6: ~10 min and ~27 GB of shards, ~2.4 TB for
the stage; v7 gzips shards and states, ~7x less). The mixes job is minutes (symlinks and index
rewrites).
NORMALIZATION: all five Figure 5 models use the RoSc stats file (STATS_DSWM, v7), so no stats
are computed on the synthetic data.
"""

import os

from _paper import CORPUS_TRAIN, LOG_ROOT, ROLESYNTH, cpu, grid, run_dir, stage

DATA_SOURCE = os.environ.get("ROLESYNTH_DATA", "v7")
assert DATA_SOURCE in ("paper", "regenerated", "v7"), f"ROLESYNTH_DATA={DATA_SOURCE!r}"
#: Where a v7 generation writes (one run dir per seed-job) and where its mixes go.
V7_TRAJECTORIES = f"{ROLESYNTH}/trajectories_v7"
V7_MIXES = f"{ROLESYNTH}/pwm_mixes_v7"


def _cpu(cpus: int, hours: int, mem_gb: int | None = None) -> dict:
    """`_paper.cpu`, plus an explicit "no GPU" for the gres-scheduled 8xH100 partitions."""
    out = cpu(cpus, hours, mem_gb)
    out["slurm_header"] += "\n#SBATCH --gres=gpu:0"
    return out


#: The generation and mixes jobs' log dirs: v7 keeps its own, so nothing lands next to v6 runs.
GEN_LOG = V7_TRAJECTORIES if DATA_SOURCE == "v7" else None
MIXES_LOG = f"{V7_MIXES}/jobs" if DATA_SOURCE == "v7" else None

# --- generation --------------------------------------------------------------------------------
CPUS = 32
JOBS = CPUS - 2
SEED_JOBS = {"all_normal": 36, "zoo2_lobby": 30, "zoo2_bedlam": 6}
GENERATE_SCRIPT = "bash packages/rlsynth/scripts/build_synthetic_dataset.sh"

generate_sweep = {
    "out": "{{launcheon.exp.log_dir}}",
    "world_profile": "ground_truth",
    "games": 500,
    "duration": 300,
    "play_overtime": True,
    "jobs": JOBS,
    "max_shard_gb": 2,
    "arm": {
        f"{profile}_s{1 + 1000 * k}": {"game_profile": profile, "seed0": 1 + 1000 * k}
        for profile, n in SEED_JOBS.items()
        for k in range(n)
    },
}

GENERATE = grid(
    __file__, GENERATE_SCRIPT, generate_sweep, argparse=True, log_dir=GEN_LOG, **_cpu(CPUS, hours=2)
)

# --- mixes -------------------------------------------------------------------------------------
mixes_sweep = {
    "root": V7_TRAJECTORIES if DATA_SOURCE == "v7" else f"{LOG_ROOT}/rolesynth_data",
    "corpus": CORPUS_TRAIN,
    "out": V7_MIXES if DATA_SOURCE == "v7" else "{{launcheon.exp.log_dir}}",
}

MIXES = grid(
    __file__,
    "bash packages/rlsynth/scripts/build_paper_mixes.sh",
    mixes_sweep,
    argparse=True,
    log_dir=MIXES_LOG,
    **_cpu(4, hours=1, mem_gb=32),
)

# --- Appendix H.1: the ability worlds ---------------------------------------------------------
# A separate grid, not new arms of `generate`: an ability duel needs its own world (the common
# `world_profile=ground_truth` has no magnet or hover), and a common argument is part of every
# job's name. Same log dir, so `rlsynth.shards.mix` finds these runs next to the others.
ABILITY_SEED_JOBS = {"zoo2_magnet_duel": 12, "zoo2_hover_duel": 12}
ABILITY_WORLDS = {
    "zoo2_magnet_duel": "ground_truth_magnet",
    "zoo2_hover_duel": "ground_truth_hover",
}

abilities_sweep = {
    "out": "{{launcheon.exp.log_dir}}",
    "games": 500,
    "duration": 300,
    "play_overtime": True,
    "jobs": JOBS,
    "max_shard_gb": 2,
    "arm": {
        f"{profile}_s{1 + 1000 * k}": {
            "game_profile": profile,
            "world_profile": ABILITY_WORLDS[profile],
            "seed0": 1 + 1000 * k,
        }
        for profile, n in ABILITY_SEED_JOBS.items()
        for k in range(n)
    },
}

ABILITIES = grid(
    __file__,
    GENERATE_SCRIPT,
    abilities_sweep,
    argparse=True,
    log_dir=GEN_LOG,
    **_cpu(CPUS, hours=2),
)

# --- where the Figure 5 sweeps read the data from ----------------------------------------------
PAPER_SYNTH = f"{ROLESYNTH}/pwm_mixes_v6"  # normal_only/, zoo2_only/, stats_union/
PAPER_MIXED = f"{ROLESYNTH}/pwm_mixes_v6_mixed"  # corpus_plus_normal/, corpus_plus_zoo2/


#: The released v7 datasets (kyutai/RoLeSynth, downloaded to $DATA_ROOT/rolesynth): one flat
#: folder per mix, its split files renamed. `index.json` (the mixes' train side) reads `train.json`.
RELEASED = {
    "normal_only": "synth_rosc",
    "zoo2_only": "synth_zoo",
    "prompt_magnet_duel": "ability_magnet_duel",
    "prompt_hover_duel": "ability_hover_duel",
}
RELEASED_SPLITS = {"index.json": "train.json", "test_index.json": "test.json"}


def released_index(mix: str, split: str) -> str:
    return f"{ROLESYNTH}/{RELEASED[mix]}/{RELEASED_SPLITS.get(split, split)}"


def mix_index(mix: str, split: str = "index.json") -> str:
    """The index of one training mix (`split="test_index.json"` for a synthetic test split)."""
    if DATA_SOURCE == "v7":
        if mix in RELEASED:
            return released_index(mix, split)
        return f"{V7_MIXES}/{mix}/{split}"
    if DATA_SOURCE == "regenerated":
        return f"{run_dir(MIXES)}/{mix}/{split}"
    root = PAPER_MIXED if mix.startswith("corpus_plus_") else PAPER_SYNTH
    return f"{root}/{mix}/{split}"


#: The generated trajectories (the generation run dirs) behind them
ROOT = V7_TRAJECTORIES if DATA_SOURCE == "v7" else f"{LOG_ROOT}/rolesynth_data"
TRAJECTORIES = ROOT if DATA_SOURCE != "paper" else f"{ROLESYNTH}/trajectories_fidelity_v6"

# --- Appendix H.1: the ability mixes ----------------------------------------------------------
# The zoo2 seed-jobs come from wherever ROLESYNTH_DATA says the Figure 5 data lives, the ability
# seed-jobs from `abilities` above.
ability_mixes_sweep = {
    "zoo2_root": TRAJECTORIES,
    "ability_root": ROOT,
    "out": "{{launcheon.exp.log_dir}}",
}

ABILITY_MIXES = grid(
    __file__,
    "bash packages/rlsynth/scripts/build_ability_mixes.sh",
    ability_mixes_sweep,
    argparse=True,
    **cpu(4, hours=1, mem_gb=32),
)


def ability_mix_index(mix: str, split: str = "index.json") -> str:
    """An ability mix. The App. H.3 prompt duels (`prompt_magnet_duel`, `prompt_hover_duel`) are
    released (engine v7, the magnet_duel / hover_duel profiles) as rolesynth/ability_{magnet,hover}
    _duel; the App. H.1 SCWM mixes (zoo2_abilities, prompt_zoo2_*_duel) are not: they are what the
    `abilities` and `ability_mixes` stages write."""
    if DATA_SOURCE == "v7" and mix in RELEASED:
        return released_index(mix, split)
    return f"{run_dir(ABILITY_MIXES)}/{mix}/{split}"


EXPERIMENT_GRID = stage(
    "ROLESYNTH_STAGE",
    {"generate": GENERATE, "mixes": MIXES, "abilities": ABILITIES, "ability_mixes": ABILITY_MIXES},
)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
