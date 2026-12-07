"""App. G.4: RoLeSynth driven as a world model against the Table 1 transition model.

Inputs:  the corpus, the Table 1 transition model.
Outputs: <run>/{calibration,rolesynth_as_wm}.json; table: scripts/figures/appe4_table.py.
Compute: one 8-GPU node per job.

`scripts/eval_rlsynth_as_wm.py` puts the engine, driven by every car's recorded keys through
`rlsynth.sim.behaviors.replay_keys`, through the Table 1 transition model's own clips and state
metrics (`l2_drift`, position errors in uu, flag accuracy, the Table 1 state RMSEs): the recorded
test split, 4 s of context and 30 s generated at 10 fps (384 windows, the old protocol's count),
the engine stepping its native 20 Hz twice per model frame. Two CPU-heavy stages, run in order:

    APPE4_STAGE=calibrate (default)  1 job: grid-search the decoder's steer/throttle gains on the
                                     TRAIN split (2 s horizon, car position error) -> calibration.json
    APPE4_STAGE=eval                 2 jobs, once calibrate has finished: the test split, rows
                                     rlsynth (calibrated gains, read from calibration.json),
                                     rlsynth_gains_1, model_ego (Table 1: ego keys only, the
                                     model is trained ego_actions_only) and model_all (all four
                                     cars' keys, the old protocol); `pads_ready` seeds every boost
                                     pad collectable (the old harness), `pads_taken` respawning

    cd <repo> && uv run python sweeps/paper/appe4_rolesynth_as_wm.py cmd
    cd <repo> && APPE4_STAGE=eval uv run python sweeps/paper/appe4_rolesynth_as_wm.py cmd

The paper's result (an earlier 20 fps transition model, kickoff-anchored clips, all four seats): l2_drift 0.2277 (rlsynth, gains steer 0.7 / throttle 0.05 fit on the old
engine) against 0.1946 (PWM) -> the model's error is 14.5 % lower. The v6 engine drives cars
differently (key-held controls, rolling friction), so its gains are refit, not reused. The table is
`scripts/figures/appe4_table.py <run dir>/rolesynth_as_wm.json`.

Footprint: one 8-GPU node per job (the model rollouts are seconds; the engine runs in a 16-process
pool per rank). Calibrate ~0.5 h (112 grid cells x 512 two-second windows), each eval ~1 h.
PAPER_CKPTS=retrained scores t2_transition.py's tf_delta run instead.
"""

from _paper import CORPUS_TRAIN, checkpoint, grid, run_dir, stage, torchrun

common = {"checkpoint": checkpoint("transition_tf_delta"), "workers": 16, "batch-size": 16}

calibrate_sweep = {
    **common,
    "output-json": "{{launcheon.exp.log_dir}}/calibration.json",
    "arm": {"calibrate": {"calibrate": True, "index": CORPUS_TRAIN, "max-windows": 512}},
}

CALIBRATE = grid(
    __file__,
    torchrun("scripts/eval_rlsynth_as_wm.py"),
    calibrate_sweep,
    argparse=True,
)

eval_sweep = {
    **common,
    "output-json": "{{launcheon.exp.log_dir}}/rolesynth_as_wm.json",
    # The checkpoint's own test split (role_multi_260605 physics_test_label_v4), 4 s + 30 s.
    "context": 40,
    "generate": 300,
    "max-windows": 384,
    "gains-from": f"{run_dir(CALIBRATE)}/calibration.json",
    "arm": {"pads_ready": {"pads": "ready"}, "pads_taken": {"pads": "taken"}},
}

EVAL = grid(
    __file__,
    torchrun("scripts/eval_rlsynth_as_wm.py"),
    eval_sweep,
    argparse=True,
)

EXPERIMENT_GRID = stage("APPE4_STAGE", {"calibrate": CALIBRATE, "eval": EVAL})

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
