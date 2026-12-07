"""Divergence between the two engines on identical ball-only rollouts.

Ball only, deliberately: the two engines' *car* control models are not
commensurable (RocketSim takes throttle/steer into a rigid body, rlsynth takes a
desired velocity into a kinematic point), so a shared "action sequence" for cars
does not exist and any divergence number for one would be measuring the
translation layer, not the physics.  The ball is fully comparable: same units,
same axes, same initial state, no inputs.

RocketSim is stepped at its native 120 Hz and sampled every 6 ticks, so both
series are at the corpus's 20 Hz.

Ported from the original validation code. Reads <out>/out_rocketsim.json and
<out>/out_rlsynth.json, writes <out>/out_divergence.json.
"""

import argparse
import json
import math
from pathlib import Path

from common import write_json


def run(out_dir: Path) -> dict:
    r = json.loads((Path(out_dir) / "out_rocketsim.json").read_text())["ballistic"]
    s = json.loads((Path(out_dir) / "out_rlsynth.json").read_text())["ballistic"]

    print(f"{'case':<13}{'t (s)':>7}{'|dp| uu':>10}{'|dv| uu/s':>11}{'RS |v|':>9}{'rl |v|':>9}")
    summary = {}
    for case in r:
        rows_r, rows_s = r[case]["rows"], s[case]["rows"]
        per_t = []
        for i, (a, b) in enumerate(zip(rows_r, rows_s)):
            t = (i + 1) * 0.05
            dp = math.dist(a["p"], b["p"])
            dv = math.dist(a["v"], b["v"])
            per_t.append((t, dp, dv, math.dist(a["v"], [0, 0, 0]), math.dist(b["v"], [0, 0, 0])))
        for t, dp, dv, va, vb in per_t:
            if abs(t - round(t, 1)) < 1e-9 and round(t, 1) in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0):
                print(f"{case:<13}{t:>7.1f}{dp:>10.1f}{dv:>11.1f}{va:>9.0f}{vb:>9.0f}")
        summary[case] = {
            "dp_at_1s": per_t[19][1],
            "dp_at_3s": per_t[59][1],
            "dp_at_6s": per_t[-1][1],
            "dv_at_1s": per_t[19][2],
            "dv_at_6s": per_t[-1][2],
            # time until the two balls are more than one ball-diameter (184 uu) apart
            "t_to_184uu": next((t for t, dp, *_ in per_t if dp > 184), None),
        }
        print()
    write_json(out_dir, "out_divergence.json", summary)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    print(json.dumps(run(ap.parse_args().out), indent=1))
