"""App. H.3, Table 14: are MAGNET / HOVER learned correctly, and do they reach the video?

Inputs:  the released dswm_f3_paired_states (PAPER_CKPTS=retrained: appf3_mixed_v2*.py's runs), ball_tracker.pt (CKPT_ROOT) for MODE=video.
Outputs: <run>/<arm>_{rolesynth,video_s<seed>}.json; table: scripts/summarize_ability_physics.py.
Compute: 1 node per job, < 1 h.

App. H.3: are MAGNET / HOVER learned *correctly*, and do they reach the video?
(scripts/probe_dual_stream_ability_physics.py; the engine's own readouts on the same windows come
from scripts/check_rolesynth_abilities.py, CPU.)

    MODE=rolesynth  held-out RoLeSynth duel windows, state-only rollout, readouts vs the engine's,
                    sampling seeds 0-2 in one job per arm
    MODE=absent     MODE=video's clips and keys rolled out state-only (the video stream absent):
                    the diagnostic between the two above, only the initial states differ from
                    rolesynth
    MODE=video      Table 1's 240 paired test clips in joint mode, 2 s generated with no key /
                    MAGNET for 1 s / HOVER for 2 s under the same noise; state readouts + the
                    pixel ball tracker; one job per arm x sampling seed (0-2)

    arm             what
    paired_only     never saw either key: the null
    paired_states   paired 1/3 + RoLeSynth state-only 2/3 (the paper's arm)
    paired_third    paired only at paired_states' paired clip count (appf3_mixed_v2_control.py)

Arms without a checkpoint at STEP are left out. Results: <run dir>/<arm>_rolesynth.json,
<arm>_video_s<seed>.json (+ .npz with every rollout's states and track)."""

import os

from _paper import EVAL_SEEDS, appf3_checkpoints, grid, torchrun

MODE = os.environ.get("MODE", "rolesynth")
assert MODE in ("rolesynth", "video", "absent"), MODE
STEP = 200_000
WANTED = ("paired_only", "paired_states", "paired_third")

arms = {
    name: {"checkpoint": ckpt, "label": name}
    for name, ckpt in appf3_checkpoints(STEP).items()
    if name in WANTED
}
if not arms:
    raise LookupError(f"none of {WANTED} has a checkpoint at step {STEP}")

sweep = {
    "mode": "rolesynth" if MODE == "rolesynth" else "video",
    "output-dir": "{{launcheon.exp.log_dir}}",
    "arm": arms,
}
if MODE != "rolesynth":
    sweep["seed"] = EVAL_SEEDS
if MODE == "absent":
    sweep["absent-video"] = True

EXPERIMENT_GRID = grid(
    __file__ if MODE == "rolesynth" else __file__.replace(".py", f"_{MODE}.py"),
    torchrun("scripts/probe_dual_stream_ability_physics.py"),
    sweep,
    num_nodes=1,
    argparse=True,
)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
