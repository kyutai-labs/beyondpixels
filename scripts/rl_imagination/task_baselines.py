"""Random and scripted (drive at the ball) policies on the harder tasks in RocketSim, on the 5-s
held-out starts: the reference rows of the task tables. -> <ROOT>/task_baselines.json

    python scripts/rl_imagination/task_baselines.py
"""

from __future__ import annotations

import json

import common as C
import torch

C.HORIZON = 50
import tasks as T  # noqa: E402
from train import Env  # noqa: E402
from train2 import rollout  # noqa: E402


class Fixed:
    """A 'policy' whose logits pick the random or the scripted action (train2.rollout's interface)."""

    def __init__(self, kind: str):
        self.kind = kind

    def pi(self, obs):
        if self.kind == "random":
            return torch.zeros(len(obs), C.N_ACTIONS)
        ang = torch.atan2(obs[:, 1], obs[:, 0])  # ball bearing in the car's frame
        steer = torch.where(ang > 0.1, 1, torch.where(ang < -0.1, -1, 0))
        boost = (ang.abs() < 0.5).long()
        ids = torch.tensor([C.ACTIONS.index({"throttle": 1, "steer": int(s), "boost": int(b), "jump": 0})
                            for s, b in zip(steer, boost)])  # fmt: skip
        logits = torch.full((len(obs), C.N_ACTIONS), -1e9)
        logits[torch.arange(len(obs)), ids] = 0.0
        return logits


def main():
    test = torch.load(C.ROOT / "starts_test_h50.pt")
    n = len(test["states"])
    rs = Env("rs", test, n, torch.device("cpu"))
    out = {"n": n}
    for task_name in ("direct", "power"):
        for pol in ("random", "scripted"):
            task = T.make(task_name)
            r = rollout(rs, torch.arange(n), Fixed(pol), task, torch.Generator().manual_seed(0))
            rc, rv = r["real_contact"], torch.nan_to_num(r["real_value"], -1e9)
            out[f"{task_name}/{pol}"] = {
                "real_contact": rc.float().mean().item(), "real_success": r["real_success"].float().mean().item(),
                "return": r["return"].mean().item(),
                **{f"real_success@{t:g}": (rc & (rv > t)).float().mean().item() for t in T.THRESHOLDS[task_name]},
            }  # fmt: skip
            print(task_name, pol, out[f"{task_name}/{pol}"], flush=True)
    (C.ROOT / "task_baselines.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
