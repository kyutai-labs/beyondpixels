# ruff: noqa: C408 - the toy worlds read best as keyword dicts
"""Do the Table 11 estimators recover known constants? A toy world with chosen physics, through them.

`toy_match` simulates a ball and four cars at 120 Hz with constants we pick, samples the state at
20 fps and writes it in the corpus schema, so `physics_table.measure` reads it exactly as it reads
a recording. Nothing in the toy is fitted to the estimators: the ball is semi-implicit Euler
with drag, gravity and per-surface restitution; the cars drive on the floor with a throttle curve
that falls linearly to `top_speed`, a boost force on top, a constant drain, random pad pickups,
and jumps that set v_z = `jump_vz` at a random sub-frame instant. The ball is relaunched by
teleport (which the estimators' teleport test must reject) every few seconds.

`jump_vz` is an impulse; the estimator reads v_z on the first airborne 20 fps sample, so its
target is the impulse minus gravity over half a frame (`jump_target`), not the impulse.

    python validate_estimators.py --out <dir> [--matches 40]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import physics_table  # noqa: E402

R, FX, FY, FZ = 92.75, 4096.0, 5120.0, 2044.0
SUB, FPS = 6, 20
BALL_SUB = 10  # the ball steps at 1200 Hz: a bounce resolved to 1/120 s biases e by ~1%

# Two worlds: Rocket League's constants, and one whose every constant is moved away from them
# (the estimators' hard-coded corrections assume g=-649, drag -0.0305: the second world tests
# that they do not pull the answer toward those).
WORLDS = {
    "rl_like": dict(
        gravity=-650.0,
        drag=0.0305,
        floor=0.60,
        wall=0.60,
        boost_accel=991.67,
        top_speed=1410.0,
        jump_vz=300.0,
        drain=1 / 3,
    ),
    "shifted": dict(
        gravity=-600.0,
        drag=0.045,
        floor=0.52,
        wall=0.68,
        boost_accel=1200.0,
        top_speed=1250.0,
        jump_vz=420.0,
        drain=0.27,
    ),
}


def jump_target(c):
    return c["jump_vz"] + c["gravity"] * 0.5 / FPS


def _throttle(v, top):
    """1600 uu/s^2 at rest, 160 at top-10, 0 from top on (Rocket League's shape, moved)."""
    if v >= top:
        return 0.0
    if v >= top - 10:
        return 160.0 * (top - v) / 10
    return 1600.0 - (1600.0 - 160.0) * v / (top - 10)


def toy_match(c, seed, seconds=300.0):
    rng = random.Random(seed)
    dt = 1.0 / (FPS * SUB)
    db = dt / BALL_SUB
    ball = {"p": [0.0, 0.0, 600.0], "v": [0.0, 0.0, 0.0], "next": 0.0}
    cars = []
    for i in range(4):
        cars.append(
            dict(
                pid=i,
                team=i // 2,
                p=[rng.uniform(-3000, 3000), rng.uniform(-4000, 4000), 17.0],
                yaw=rng.uniform(-math.pi, math.pi),
                v=0.0,
                vz=0.0,
                air=False,
                jumped=False,
                boost=rng.random(),
                thr=1,
                bst=False,
                yawrate=0.0,
                until=0.0,
            )
        )
    frames, t = [], 0.0
    for _ in range(int(seconds * FPS)):
        for _ in range(SUB):
            t += dt
            # ---- ball: relaunch by teleport, else ballistic with drag and bounces
            if t >= ball["next"]:
                ball["p"] = [
                    rng.uniform(-3000, 3000),
                    rng.uniform(-3500, 3500),
                    rng.uniform(150, 1400),
                ]
                sp, th, el = (
                    rng.uniform(300, 2500),
                    rng.uniform(0, 2 * math.pi),
                    rng.uniform(-0.5, 1.2),
                )
                ball["v"] = [
                    sp * math.cos(el) * math.cos(th),
                    sp * math.cos(el) * math.sin(th),
                    sp * math.sin(el),
                ]
                ball["next"] = t + rng.uniform(3.0, 6.0)
            p, v = ball["p"], ball["v"]
            for _ in range(BALL_SUB):
                v[2] += c["gravity"] * db
                for k in range(3):
                    v[k] *= 1.0 - c["drag"] * db
                    p[k] += v[k] * db
                # a bounce inside the tick: the penetrated part of the step comes back out at e * v
                if p[2] < R and v[2] < 0:
                    p[2], v[2] = R + (R - p[2]) * c["floor"], -v[2] * c["floor"]
                if p[2] > FZ - R and v[2] > 0:
                    p[2], v[2] = FZ - R - (p[2] - FZ + R) * c["floor"], -v[2] * c["floor"]
                for k, lim in ((0, FX - R), (1, FY - R)):
                    if abs(p[k]) > lim and p[k] * v[k] > 0:
                        p[k] = math.copysign(lim - (abs(p[k]) - lim) * c["wall"], p[k])
                        v[k] = -v[k] * c["wall"]
            # ---- cars
            for car in cars:
                if t >= car["until"]:
                    car["thr"] = 1 if rng.random() < 0.8 else 0
                    car["bst"] = rng.random() < 0.35
                    car["yawrate"] = rng.choice((0.0, 0.0, rng.uniform(-2, 2)))
                    car["until"] = t + rng.uniform(0.3, 2.5)
                if rng.random() < 0.08 * dt:
                    car["boost"] = min(1.0, car["boost"] + rng.choice((0.12, 1.0)))  # pad pickup
                if car["air"]:
                    car["vz"] += c["gravity"] * dt
                    car["p"][2] += car["vz"] * dt
                    if car["p"][2] <= 17.0:
                        car.update(air=False, jumped=False, vz=0.0)
                        car["p"][2] = 17.0
                else:
                    a = car["thr"] * _throttle(car["v"], c["top_speed"])
                    if car["bst"] and car["boost"] > 0:
                        a += c["boost_accel"]
                        car["boost"] = max(0.0, car["boost"] - c["drain"] * dt)
                    car["v"] = min(2300.0, car["v"] + a * dt)
                    if not car["thr"] and not (car["bst"] and car["boost"] > 0):
                        car["v"] = max(0.0, car["v"] - 300.0 * dt)  # coast
                    car["yaw"] += car["yawrate"] * dt
                    if rng.random() < 0.25 * dt:
                        # take-off at a uniform instant inside this tick
                        u = rng.random() * dt
                        car.update(air=True, jumped=True, vz=c["jump_vz"] + c["gravity"] * u)
                        car["p"][2] += c["jump_vz"] * u + 0.5 * c["gravity"] * u * u
                x, y = car["p"][0], car["p"][1]
                if abs(x) > 3600 or abs(y) > 4600:  # turn back toward the middle, keep the speed
                    car["yaw"] = math.atan2(-y, -x) + rng.uniform(-0.5, 0.5)
                car["p"][0] += car["v"] * math.cos(car["yaw"]) * dt
                car["p"][1] += car["v"] * math.sin(car["yaw"]) * dt
        frames.append(_frame(ball, cars))
    return frames


def _frame(ball, cars):
    xyz = lambda a: {"x": a[0], "y": a[1], "z": a[2]}
    out = []
    for car in cars:
        h = car["yaw"] / 2
        vel = [car["v"] * math.cos(car["yaw"]), car["v"] * math.sin(car["yaw"]), car["vz"]]
        out.append(
            {
                "player_id": car["pid"],
                "team": car["team"],
                "location": xyz(car["p"]),
                "velocity": xyz(vel),
                "rotation": {"x": 0.0, "y": 0.0, "z": math.sin(h), "w": math.cos(h)},
                "angular_velocity": xyz([0.0, 0.0, 0.0]),
                "boost_amount": car["boost"],
                "is_on_ground": not car["air"],
                "is_supersonic": car["v"] >= 2200,
                "is_demolished": False,
                "has_jumped": car["jumped"],
                "is_dodging": False,
                "is_on_wall": False,
            }
        )
    b = {
        "location": xyz(ball["p"]),
        "velocity": xyz(ball["v"]),
        "angular_velocity": xyz([0.0, 0.0, 0.0]),
    }
    return {"game": {"score_blue": 0, "score_orange": 0}, "ball": b, "cars": out}


def truth(c):
    return {
        "gravity": c["gravity"],
        "gravity_dragcorr": c["gravity"],
        "air_drag": c["drag"],
        "floor_restitution": c["floor"],
        "wall_restitution": c["wall"],
        "boost_accel": c["boost_accel"],
        "throttle_top_speed": c["top_speed"],
        "jump_vz": jump_target(c),
        "boost_drain": c["drain"],
    }


def _one(args):
    name, seed = args
    rec = physics_table.measure([toy_match(WORLDS[name], seed)])
    rec["match_id"] = f"{name}:{seed}"
    return rec


def validate(n_matches=40, procs=28, B=200):
    out = {}
    with ProcessPoolExecutor(procs) as ex:
        for name, c in WORLDS.items():
            recs = list(ex.map(_one, [(name, s) for s in range(n_matches)]))
            est = physics_table.bootstrap(recs, B)
            rows = {}
            for k, tv in truth(c).items():
                e = est[k]
                rows[k] = {
                    "truth": tv,
                    "estimate": e["value"],
                    "ci95": e["ci95"],
                    "rel_err_pct": 100 * (e["value"] - tv) / abs(tv),
                    "truth_in_ci": e["ci95"][0] <= tv <= e["ci95"][1],
                    "n_events": e.get("n_events"),
                }
            rows["_impulse_jump_vz"] = c["jump_vz"]
            out[name] = rows
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--matches", type=int, default=40)
    ap.add_argument("--procs", type=int, default=28)
    a = ap.parse_args()
    res = validate(a.matches, a.procs)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "estimator_validation.json").write_text(json.dumps(res, indent=1))
    for name, rows in res.items():
        print(f"\n{name}")
        for k, r in rows.items():
            if k.startswith("_"):
                continue
            print(
                f"  {k:22s} truth {r['truth']:9.4g}  est {r['estimate']:9.4g} "
                f"[{r['ci95'][0]:.4g}, {r['ci95'][1]:.4g}]  {r['rel_err_pct']:+6.2f}%  n={r['n_events']}"
            )


if __name__ == "__main__":
    main()
