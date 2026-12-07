"""App. L.1: encodes a ViZDoom split with the Doom codec.

Inputs:  the Doom codec (VIZDOOM_FULL_CODEC; the pilot's for VIZDOOM_DATASET_NAME=vizdoom_v1pilot),
         the vizdoom_v1 splits.
Outputs: a latent store per split; f1_train.py finds the train one (VIZDOOM_FULL_LATENTS overrides).
Compute: 1 node, a few hours.

    VIZDOOM_LATENT_SPLITS=train,test uv run python sweeps/vizdoom/p0_latents.py cmd|submit
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
import _vizdoom as V
from _paper import grid

NAME = os.environ.get("VIZDOOM_DATASET_NAME", "vizdoom_v1")
# The codec the world models of this split train against: the final Doom codec for vizdoom_v1,
# the pilot's 15k checkpoint for vizdoom_v1pilot; VIZDOOM_CODEC overrides it.
if os.environ.get("VIZDOOM_CODEC"):
    CODEC = os.environ["VIZDOOM_CODEC"]
elif NAME.endswith("pilot"):
    from p1_train import PILOT_CODEC as CODEC
else:
    CODEC = V.FULL_CODEC
SPLITS = os.environ.get("VIZDOOM_LATENT_SPLITS", "train,test").split(",")
sweep = {
    "output-dir": "{{launcheon.exp.log_dir}}",
    "codec-checkpoint": CODEC,
    "split": {s: {"index": f"{V.VIZDOOM_DATA}/{NAME}_{s}/index.json"} for s in SPLITS},
    "decode-threads": 24,
    "batch-frames": 128,
    "height": V.HEIGHT,
    "width": V.WIDTH,
}

EXPERIMENT_GRID = grid(
    __file__,
    V.torchrun("scripts/precompute_renderer_latents.py"),
    sweep,
    argparse=True,
    num_nodes=int(os.environ.get("VIZDOOM_LATENT_NODES", "1")),
    log_dir=f"{V.LOG_ROOT}/p0_latents/{NAME}",
)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
