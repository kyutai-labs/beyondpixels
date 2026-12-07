"""Verify that the corpus, rlsynth and RocketSim share one rotation convention.

The test: for a car driving fast and straight on the ground, the yaw read off its
rotation quaternion must equal atan2(v_y, v_x).  If the corpus were in the other
handedness, or if (x,y,z,w) were really (w,x,y,z), this would come out mirrored
or scrambled, and every turn-direction and side-flip comparison in this study
would be silently wrong.

Also reports the corpus's resting ball height and car height, which discriminate
the two engines' ground contact.

Ported from the original validation code. which read the first
`/tmp/corpuspeek/*.physics.jsonl`; here the episode is an argument (the run_all driver passes
the first extracted episode). Writes <out>/out_convention.json.
"""

import argparse
import json
import math
from pathlib import Path

from common import write_json


def quat_yaw(q):
    x, y, z, w = q["x"], q["y"], q["z"], q["w"]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def run(out_dir: Path, physics_jsonl: Path) -> dict:
    errs, n = [], 0
    ball_rest_z, car_ground_z = [], []
    with open(physics_jsonl) as f:
        for line in f:
            fr = json.loads(line)
            b = fr["ball"]
            if math.dist([b["velocity"][k] for k in "xyz"], [0, 0, 0]) < 8:
                ball_rest_z.append(b["location"]["z"])
            for c in fr["cars"]:
                v = c["velocity"]
                sp = math.hypot(v["x"], v["y"])
                if c["is_on_ground"]:
                    car_ground_z.append(c["location"]["z"])
                # straight-line, grounded, fast, level: yaw and heading must agree
                if (
                    c["is_on_ground"]
                    and not c["is_dodging"]
                    and sp > 900
                    and abs(v["z"]) < 20
                    and not c["is_demolished"]
                ):
                    d = quat_yaw(c["rotation"]) - math.atan2(v["y"], v["x"])
                    errs.append(math.degrees((d + math.pi) % (2 * math.pi) - math.pi))
                    n += 1

    errs.sort()
    ball_rest_z.sort()
    car_ground_z.sort()
    out = {
        "episode": str(physics_jsonl),
        "n": n,
        "yaw_err_deg_median": errs[n // 2],
        "yaw_err_deg_p10": errs[n // 10],
        "yaw_err_deg_p90": errs[9 * n // 10],
        "frac_within_10deg": sum(1 for e in errs if abs(e) < 10) / n,
        "frac_mirrored_gt170deg": sum(1 for e in errs if abs(e) > 170) / n,
        "ball_rest_z_median": ball_rest_z[len(ball_rest_z) // 2] if ball_rest_z else None,
        "n_ball_rest": len(ball_rest_z),
        "car_ground_z_median": car_ground_z[len(car_ground_z) // 2],
        "n_car_ground": len(car_ground_z),
    }
    print(json.dumps(out, indent=1))
    write_json(out_dir, "out_convention.json", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--physics", type=Path, required=True, help="one *.physics.jsonl episode")
    a = ap.parse_args()
    run(a.out, a.physics)
