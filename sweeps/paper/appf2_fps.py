"""App. H.2, Table 13: 60 fps data, training, quality and step-time benchmark.

Inputs:  packages/rlsynth (120 Hz simulation), the corpus.
Outputs: <run>/fps_quality.json; table: scripts/figures/appf2_fps.py.
Compute: train ~380 GPU-h; eval 6 x 8 GPUs x < 1 h; bench 3 x 8 GPUs x ~1 h; generation is CPU.

    generate (default)  40 CPU jobs: RoLeSynth all_normal, ONE 120 Hz simulation per seed recorded
                        at 10 / 20 / 40 / 60 fps (`--sim-fps 120`), 10 seed-jobs x 500 matches x
                        300 s per rate. Frame j at 10 fps IS frame s(j+1)-1 at 10s fps, so the four
                        datasets are the same play at four resolutions, volume-matched in SECONDS
                        (417 h each; 15 M frames at 10 fps, 90 M at 60)
    mixes               4 CPU jobs, after generate: per rate, the train/test mix (5% of matches
                        held out by a hash both rates share, so every rate tests the same matches)
                        and its own stats file (scripts/build_fps_mixes.py)
    train               6 x 8 GPUs: the transition model at each rate, context held at 4 s, plus
                        the two context controls of the old fps zoo
    eval                6 x 8 GPUs: every arm on ONE clip list anchored on the 10 fps grid, 64
                        clips x 30 s, decimated to 10 fps and scored at 1 / 5 / 10 / 30 s
                        (scripts/eval_fps_quality.py); scripts/figures/appf2_fps.py makes the
                        table and the paired contrasts against f10
    bench               3 x 8 GPUs: one transition step at 60 fps with and without torch.compile
                        (scripts/bench/bench_efficiency.py)

    cd <repo> && APPF2_STAGE=train uv run python sweeps/paper/appf2_fps.py cmd

    arm           rate   context            what it controls
    f10_ctx4s      10    40 f  = 4 s
    f20_ctx4s      20    80 f  = 4 s
    f40_ctx4s      40    160 f = 4 s
    f60_ctx4s      60    240 f = 4 s        the rate axis at fixed physical context
    f60_ctx80f     60    80 f  = 1.33 s     vs f60_ctx4s: the context at a fixed rate (equal to
                                            f20_ctx4s in tokens)
    f20_ctx240f    20    240 f = 12 s       vs f20_ctx4s: the context at a fixed rate (equal to
                                            f60_ctx4s in tokens)

THE PAPER'S RESULT (the earlier 20 fps pipeline: a 704-wide deterministic delta model, 200k steps
at 3 matches/GPU): l2_drift at
1 / 5 / 10 / 30 s was 0.0194 / 0.1419 / 0.1981 / 0.2362 for f10 and 0.0236 / 0.1483 / 0.1978 /
0.2496 for f60; only the 1 s contrast was significant (+0.0042). Those checkpoints cannot be loaded
by the new model, so F.2 has no paper checkpoints on this stack: the eval always scores the
retrains below.

THE RECIPE is Table 1's transition model (t2_transition.py tf_delta: teacher-forced rectified flow
on the state delta, uniform tau, ego actions only, 1024 x 10, Muon, 50k steps, the same lr rule
and schedule shape), on RoLeSynth data with the 21-key vocabulary (dataset rosc_rolesynth), with
three deliberate departures:

  * the WINDOW IS HELD IN SECONDS: clip_length = 4 s x fps, context_length = clip_length - 1, and
    the in-training rollout metrics in seconds too (4 s prompt, 12 s generated);
  * the BATCH IS HELD IN MATCHES: 48 per GPU at every rate, so every arm sees the same 4 s x 384
    windows of play per step and the same number of passes over its data; 48 x 240 frames at
    60 fps is Table 1's own token load (288 x 40), the one footprint known to fit. Table 1's
    288 matches/GPU at 60 fps would be 6x that. So f10 here sees 1/6 of Table 1's batch;
  * EACH RATE HAS ITS OWN STATS FILE (from the mixes stage): the flow target is the normalised
    delta and a 60 fps delta is a sixth of a 10 fps one. No loss is therefore comparable across
    arms; only the state-space eval is.

The trainer's downstream evals keep the state metrics (wm_metrics, on the arm's own test split)
and drop the renderer's (there are no pixels for synthetic play: eval_pipeline.wm_video_metrics
is null).

Footprint (estimates, not measured on this stack): generate 40 x 32 cores x <1 h, ~2.6 TB of
shards; mixes 4 x 32 cores, minutes; train (Table 1's tf_delta is ~10 h for 50k steps; the token
load here is 1/6, 1/3, 2/3, 1, 1/3, 1 of it, attention growing with the window) ~2 / 4 / 8 / 15 /
3 / 15 h, ~380 GPU-h in all; eval 6 x 8 GPUs x <1 h; bench 3 x 8 GPUs x ~1 h.
"""

from _paper import CFG, LOG_ROOT, cpu, grid, python, run_dir, stage, torchrun, transition_schedule

RATES = (10, 20, 40, 60)
SIM_FPS = 120
SEED_JOBS = 10
PROFILE = "all_normal"
CONTEXT_S = 4.0
ROLLOUT_GENERATE_S = 12.0

# --- generate ------------------------------------------------------------------------------
CPUS = 32

generate_sweep = {
    "out": "{{launcheon.exp.log_dir}}",
    "world_profile": "ground_truth",
    "game_profile": PROFILE,
    "games": 500,
    "duration": 300,
    "play_overtime": True,
    "sim_fps": SIM_FPS,
    "jobs": CPUS - 2,
    "max_shard_gb": 2,
    # The SAME seeds at every rate: f60's game_0001 of seed-job k is f10's at 6x the resolution.
    "arm": {
        f"f{fps}_s{1 + 1000 * k}": {"fps": fps, "seed0": 1 + 1000 * k}
        for fps in RATES
        for k in range(SEED_JOBS)
    },
}

GENERATE = grid(
    __file__,
    "bash packages/rlsynth/scripts/build_synthetic_dataset.sh",
    generate_sweep,
    argparse=True,
    # 4 h, not 2: a 120 Hz tick is six times a 20 Hz one's simulation, and the 60 fps arm packs
    # 3x zoo2's bytes per job.
    **cpu(CPUS, hours=4),
)

# --- mixes ---------------------------------------------------------------------------------
mixes_sweep = {
    # The generate stage's runs all land in this sweep's log dir; the script picks one rate's.
    "root": f"{LOG_ROOT}/appf2_fps",
    "profile": PROFILE,
    "sim-fps": SIM_FPS,
    "seed-jobs": SEED_JOBS,
    "workers": CPUS - 2,
    "out": "{{launcheon.exp.log_dir}}/mix",
    "arm": {f"mix_f{fps}": {"fps": fps} for fps in RATES},
}

MIXES = grid(
    __file__,
    python("scripts/build_fps_mixes.py"),
    mixes_sweep,
    argparse=True,
    **cpu(CPUS, hours=2),
)


def mix_dir(fps: int) -> str:
    return f"{run_dir(MIXES, arm=f'mix_f{fps}')}/mix"


def stats(fps: int) -> str:
    return f"{mix_dir(fps)}/physical_state_stats.safetensors"


# --- train ---------------------------------------------------------------------------------
STEPS = 50_000
#: arm -> (rate, context frames)
ARMS = {
    **{f"f{fps}_ctx4s": (fps, round(CONTEXT_S * fps)) for fps in RATES},
    "f60_ctx80f": (60, 80),
    "f20_ctx240f": (20, 240),
}


def train_arm(name: str, fps: int, clip: int) -> dict:
    return {
        "wandb.name": f"paper-appf2-{name}",
        "dataset.train_webdataset_index": f"{mix_dir(fps)}/index.json",
        "dataset.test_webdataset_index": f"{mix_dir(fps)}/test_index.json",
        "dataset.actions.target_fps": fps,
        f"{CFG}.fps": fps,
        f"{CFG}.clip_length": clip,
        f"{CFG}.context_length": clip - 1,
        f"{CFG}.stats_path": stats(fps),
        "metrics.rollout_context": clip,
        "metrics.rollout_generate": round(ROLLOUT_GENERATE_S * fps),
    }


train_sweep = {
    "run.output_dir": "{{launcheon.exp.log_dir}}",
    "dataset": "rosc_rolesynth",
    "optim.name": "muon",
    f"{CFG}.action_dim": 21,
    f"{CFG}.ego_actions_only": True,
    f"{CFG}.tau_sampling": "uniform",
    f"{CFG}.teacher_forced": True,
    f"{CFG}.flow_target": "delta",
    "arm": {name: train_arm(name, fps, clip) for name, (fps, clip) in ARMS.items()},
    # No pixels exist for synthetic play: keep the state metrics, drop the renderer eval.
    "eval.eval_pipeline.wm_video_metrics": None,
    # Table 1's schedule and lr rule, at 48 matches per GPU at every rate (see the docstring)
    **transition_schedule(STEPS, batch=48),
    "run.checkpoint_keep_permanent_every": "10%",
    "wandb.group": "paper_appf2_fps",
}

TRAIN = grid(__file__, torchrun("scripts/train_physical_world_model.py"), train_sweep)


def checkpoint(arm: str) -> str:
    """No new-stack paper checkpoint exists for F.2 (the old arms do not load): the retrain."""
    return f"{run_dir(TRAIN, arm=arm)}/checkpoint-{STEPS}"


# --- eval ----------------------------------------------------------------------------------
eval_sweep = {
    "output-json": "{{launcheon.exp.log_dir}}/fps_quality.json",
    "clip-index": f"{mix_dir(10)}/test_index.json",
    # ONE drift space for every arm: the 10 fps stats.
    "drift-stats": stats(10),
    "n-clips": 64,
    "horizon-seconds": 30,
    "max-context-seconds": max(clip / fps for fps, clip in ARMS.values()),
    "clip-seed": 20260926,
    "batch-clips": 4,
    # Not "arm": the script takes an --arm of its own.
    "fps_arm": {f"eval_{name}": {"arm": name, "checkpoint": checkpoint(name)} for name in ARMS},
}

EVAL = grid(
    __file__,
    torchrun("scripts/eval_fps_quality.py"),
    eval_sweep,
    argparse=True,
)

# --- bench ---------------------------------------------------------------------------------
bench_sweep = {
    "output-dir": "{{launcheon.exp.log_dir}}",
    "stacks": "pwm",
    "compile-modes": "eager,compile",
    "arm": {
        # Random weights: what a step costs does not depend on them, so this runs before any
        # training. Table 1's width; 4 s of context at each rate.
        "bench_random_f60": {"pwm-widths": 1024, "pwm-fps": 60},
        "bench_random_f10": {"pwm-widths": 1024, "pwm-fps": 10},
        "bench_trained": {"pwm-checkpoints": ",".join(checkpoint(a) for a in ARMS)},
    },
}

BENCH = grid(
    __file__,
    torchrun("scripts/bench/bench_efficiency.py"),
    bench_sweep,
    argparse=True,
)

EXPERIMENT_GRID = stage(
    "APPF2_STAGE",
    {"generate": GENERATE, "mixes": MIXES, "train": TRAIN, "eval": EVAL, "bench": BENCH},
)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
