"""Write ROOT/ladder.json: each ladder width's run dir, checkpoint, parameters and final val losses."""

import glob
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sweeps" / "vizdoom"))
import _vizdoom as V  # noqa: E402
from _paper import run_dir  # noqa: E402

ROOT = V.LOG_ROOT
# w1024 is f1_train.py's transition model, not retrained (VIZDOOM_W1024 overrides its run dir).
if os.environ.get("VIZDOOM_W1024"):
    W1024 = os.environ["VIZDOOM_W1024"]
else:
    import f1_train  # noqa: E402

    W1024 = run_dir(f1_train.transition())
RUNS = {1024: W1024}
for d in glob.glob(f"{ROOT}/rl_imagination/ladder*/*/physical_world_model_config.yaml"):
    w = int(re.search(r"hidden_dim: (\d+)", open(d).read()).group(1))
    RUNS[w] = d.rsplit("/", 1)[0]
out = {}
for w, d in sorted(RUNS.items()):
    log = open(f"{d}/slurm.out", errors="ignore").read()
    vals = re.findall(r"Validation results at step (\d+): (.*)", log)
    step, last = vals[-1] if vals else (None, "")
    losses = dict(re.findall(r"(loss_\w+)=([0-9.]+)", last))
    ck = sorted(glob.glob(f"{d}/checkpoint-*"), key=lambda p: int(p.rsplit("-", 1)[1]))
    params = None
    for p in glob.glob(f"{ROOT}/rl_imagination/runs/*/w{w}_s0/info.json"):
        params = json.load(open(p))["wm_params"]
    curve = [(int(s), float(re.search(r"loss_total=([0-9.]+)", l).group(1))) for s, l in vals]  # noqa: E741
    out[f"w{w}"] = {
        "width": w,
        "run": d,
        "checkpoint": ck[-1] if ck else None,
        "params": params,
        "val_step": int(step) if step else None,
        "val": {
            k: float(v)
            for k, v in losses.items()
            if k
            in (
                "loss_total",
                "loss_position",
                "loss_velocity",
                "loss_orientation",
                "loss_flags",
                "loss_continuous",
            )
        },
        "val_curve": curve,
    }
json.dump(out, open(f"{ROOT}/rl_imagination/ladder.json", "w"), indent=1)
for k, v in out.items():
    print(
        k,
        v["params"],
        v["val_step"],
        v["val"].get("loss_total"),
        [c for c in v["val_curve"] if c[0] in (30000, 40000, 45000)],
    )
