"""App. L.3, Table 20: the ViZDoom transition-model width ladder for RL in imagination.

Inputs:  vizdoom_v1 states.
Outputs: <run>/checkpoint-50000/ per width.
Compute: 1-2 nodes per width, 50k steps.

RL-in-imagination on ViZDoom, step 1: the transition model's width ladder.

fig3_transition_ladder.py adapted to Doom: f1_train.py's transition recipe (tf_delta, ego actions,
"10 fps" = every 2nd frame = 8.75 Hz real, Muon, 50k steps, global batch 96 x 8 = 768, lr by the
sqrt-batch rule 8.66e-5), depth 10 and 8 heads over 4 kv heads at every width; only the width moves.
w1024 is f1_train.py's transition model and is not retrained.

    arm     width  nodes  per-GPU batch
    w256      256    1        96
    w512      512    1        96
    w1472    1472    2        48     (1024 at 96 peaks at 66.6 GB; 1472 does not fit 96)
    w2048    2048    2        48

The wide arms (one grid each, own log dir) keep the global batch (2 nodes x 8 x 48 = 768), lr and
ramp-up length.

    VIZDOOM_LADDER=narrow|w1472|w2048 uv run python sweeps/vizdoom/rl_ladder.py cmd|submit
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
import _vizdoom as V
from _paper import CFG, grid, stage

LOG = f"{V.LOG_ROOT}/rl_imagination/ladder"


def _sweep(widths, **overrides) -> dict:
    import copy
    import importlib

    s = copy.deepcopy(importlib.import_module("t2_transition").sweep)
    from _paper import transition_schedule

    s.update(V.TRANSITION)
    s.update(transition_schedule(steps=50_000, batch=96))
    tf = {k: v for k, v in s.pop("arm")["tf_delta"].items() if k != "wandb.name"}
    s.update(tf)
    s.update(
        {
            f"{CFG}.n_head": 8,
            f"{CFG}.n_kv_heads": 4,
            f"{CFG}.n_layers": 10,
            "run.output_dir": "{{launcheon.exp.log_dir}}",
            "run.checkpoint_keep_recent": 1,
        }
    )
    s.update(overrides)
    s.pop("wandb.group", None)
    s.update(
        {
            f"dataset.{k}_webdataset_index": f"{V.VIZDOOM_DATA}/vizdoom_v1_{k}/index.json"
            for k in ("train", "val", "test")
        }
    )
    s[f"{CFG}.stats_path"] = V.STATS_10FPS
    s["arm"] = {
        f"w{w}": {"wandb.name": f"vizdoom-rl-transition-{w}w", f"{CFG}.hidden_dim": w}
        for w in widths
    }
    s["wandb.group"] = "vizdoom_rl_ladder"
    return s


TORCHRUN = V.torchrun("scripts/train_physical_world_model.py")


def _wide(width: int):
    # its own log dir: launcheon names array logs by grid, and the narrow grid's would collide
    return grid(
        __file__,
        TORCHRUN,
        _sweep((width,), **{"run.batch_size": 48}),
        log_dir=f"{LOG}_w{width}",
        num_nodes=2,
    )


GRIDS = {
    "narrow": grid(__file__, TORCHRUN, _sweep((256, 512)), log_dir=LOG),
    "w1472": _wide(1472),
    "w2048": _wide(2048),
}
EXPERIMENT_GRID = stage("VIZDOOM_LADDER", GRIDS)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
