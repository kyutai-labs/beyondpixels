"""RocketSim driven by the recorded keys of a real match: a RocketSim trajectory source.

Every `SEG` frames the four cars and the ball are set to the recorded state; for the next frames
each car is driven by its player's recorded keys (`KEYMAP`), 6 RocketSim ticks per 20 fps frame.
The output is two things:

  * segments of frames in the corpus's `.physics.jsonl` schema, so the Table 11 estimators
    (`corpus/measure_physics.process_frames`) run on RocketSim exactly as on the recordings, with
    the recordings' own input distribution (and boost/jump/throttle use);
  * the replay error |p_sim - p_real| of every car and of the ball at fixed horizons.

A segment is cut where the recording leaves live play (replay, goal, demolition, kickoff
countdown) or where either the real or the simulated objects leave the box the flat arena models
(common.py: no back walls, corner ramps or goals): |y| > 4900 or |x| + |y| > 7700.

The key map is the corpus's (S0.1 in the paper's measurement notes): LShiftKey boosts, Space
jumps, LControlKey is powerslide, W/S throttle and pitch, A/D steer and yaw, Q/E roll. Its signs
and the key-to-physics lag are not assumed but chosen by replay error (`--calibrate`).
"""

from __future__ import annotations

import math

import numpy as np

SEG = 80  # frames between re-seeds (4 s at 20 fps)
TICKS = 6  # RocketSim ticks per 20 fps frame
HORIZONS = (10, 20, 30, 40)  # frames: 0.5, 1, 1.5, 2 s
# steer = STEER_SIGN * (D - A); pitch = PITCH_SIGN * (S - W); key at frame i + LAG drives i -> i+1
KEYMAP = {"steer_sign": 1, "pitch_sign": 1, "lag": 0}


def quat_to_mat(q):
    x, y, z, w = q["x"], q["y"], q["z"], q["w"]
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def mat_to_quat(m):
    """Columns forward, right, up (RocketSim's RotMat) -> {x, y, z, w}."""
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = (
            0.25 * s,
            (m[2, 1] - m[1, 2]) / s,
            (m[0, 2] - m[2, 0]) / s,
            (m[1, 0] - m[0, 1]) / s,
        )
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x, y, z = (
            (m[2, 1] - m[1, 2]) / s,
            0.25 * s,
            (m[0, 1] + m[1, 0]) / s,
            (m[0, 2] + m[2, 0]) / s,
        )
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x, y, z = (
            (m[0, 2] - m[2, 0]) / s,
            (m[0, 1] + m[1, 0]) / s,
            0.25 * s,
            (m[1, 2] + m[2, 1]) / s,
        )
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x, y, z = (
            (m[1, 0] - m[0, 1]) / s,
            (m[0, 2] + m[2, 0]) / s,
            (m[1, 2] + m[2, 1]) / s,
            0.25 * s,
        )
    return {"x": x, "y": y, "z": z, "w": w}


def _vec(d):
    return (d["x"], d["y"], d["z"])


def _xyz(v):
    return {"x": v.x, "y": v.y, "z": v.z}


def controls(rs, keys, km=KEYMAP):
    k = keys
    fwd = ("W" in k) - ("S" in k)
    steer = km["steer_sign"] * (("D" in k) - ("A" in k))
    return rs.CarControls(
        throttle=float(fwd),
        steer=float(steer),
        pitch=float(-km["pitch_sign"] * fwd),
        yaw=float(steer),
        roll=float(("E" in k) - ("Q" in k)),
        jump="Space" in k,
        boost="LShiftKey" in k,
        handbrake="LControlKey" in k,
    )


def _in_box(p):
    return abs(p[1]) < 4900.0 and abs(p[0]) + abs(p[1]) < 7700.0


def _live(fr, prev):
    """A recorded frame in live play, continuous with `prev` (None for the seed frame)."""
    if fr.get("is_replay") or len(fr["cars"]) != 4:
        return False
    if any(c["is_demolished"] for c in fr["cars"]):
        return False
    if all(math.hypot(*_vec(c["velocity"])) < 1.0 for c in fr["cars"]):
        return False  # kickoff countdown: the cars are frozen
    objs = [_vec(fr["ball"]["location"])] + [_vec(c["location"]) for c in fr["cars"]]
    if not all(_in_box(p) for p in objs):
        return False
    if prev is not None:
        g, h = fr["game"], prev["game"]
        if (g["score_blue"], g["score_orange"]) != (h["score_blue"], h["score_orange"]):
            return False
    return True


def _seed(rs, arena, cars, fr):
    b = arena.ball.get_state()
    b.pos, b.vel = rs.Vec(*_vec(fr["ball"]["location"])), rs.Vec(*_vec(fr["ball"]["velocity"]))
    b.ang_vel = rs.Vec(*_vec(fr["ball"].get("angular_velocity") or {"x": 0, "y": 0, "z": 0}))
    arena.ball.set_state(b)
    for c in fr["cars"]:
        car = cars[c["player_id"]]
        s = car.get_state()
        m = quat_to_mat(c["rotation"])
        s.pos, s.vel = rs.Vec(*_vec(c["location"])), rs.Vec(*_vec(c["velocity"]))
        s.ang_vel = rs.Vec(*_vec(c["angular_velocity"]))
        s.rot_mat = rs.RotMat(rs.Vec(*m[:, 0]), rs.Vec(*m[:, 1]), rs.Vec(*m[:, 2]))
        s.boost = 100.0 * c["boost_amount"]
        s.is_on_ground = bool(c["is_on_ground"])
        s.has_jumped = bool(c["has_jumped"])
        s.has_double_jumped = bool(c["has_double_jumped"])
        s.has_flipped = bool(c["has_jumped"]) and not c["has_flip"]
        s.is_flipping = bool(c["is_dodging"])
        s.flip_time = float(c["dodge_time"])
        s.jump_time = float(c["jump_time"])
        s.is_jumping = False
        car.set_state(s)


def _frame(arena, cars, real):
    """The simulated state in the corpus schema; game fields copied from the recorded frame."""
    b = arena.ball.get_state()
    out_cars = []
    for c in real["cars"]:
        s = cars[c["player_id"]].get_state()
        m = np.array(
            [s.rot_mat.forward.as_tuple(), s.rot_mat.right.as_tuple(), s.rot_mat.up.as_tuple()]
        ).T
        out_cars.append(
            {
                "player_id": c["player_id"],
                "team": c["team"],
                "location": _xyz(s.pos),
                "velocity": _xyz(s.vel),
                "rotation": mat_to_quat(m),
                "angular_velocity": _xyz(s.ang_vel),
                "boost_amount": s.boost / 100.0,
                "is_on_ground": s.is_on_ground,
                "is_supersonic": s.is_supersonic,
                "is_demolished": s.is_demoed,
                "has_jumped": s.has_jumped,
                "has_flip": not s.has_flipped,
                "is_dodging": s.is_flipping,
                "is_on_wall": s.is_on_ground and m[2, 2] < 0.7,
            }
        )
    ball = {
        "location": _xyz(b.pos),
        "velocity": _xyz(b.vel),
        "angular_velocity": _xyz(b.ang_vel),
    }
    return {"game": real["game"], "ball": ball, "cars": out_cars}


def replay_match(rs, frames, keys_by_pid, km=KEYMAP, seg=SEG):
    """-> (list of simulated segments (frame lists), errors {"car"|"ball": {h: [uu, ...]}})."""
    arena = rs.Arena(rs.GameMode.SOCCAR)
    pids = sorted(c["player_id"] for c in frames[0]["cars"])
    team = {c["player_id"]: c["team"] for c in frames[0]["cars"]}
    cars = {p: arena.add_car(rs.Team.BLUE if team[p] == 0 else rs.Team.ORANGE) for p in pids}
    n = min(len(frames), *(len(keys_by_pid[p]) for p in pids))
    errs = {"car": {h: [] for h in HORIZONS}, "ball": {h: [] for h in HORIZONS}}
    segments = []
    s = 0
    while s < n - seg:
        if not _live(frames[s], None) or sorted(c["player_id"] for c in frames[s]["cars"]) != pids:
            s += 1
            continue
        _seed(rs, arena, cars, frames[s])
        sim = [_frame(arena, cars, frames[s])]
        for i in range(s, s + seg):
            if not _live(frames[i + 1], frames[i]):
                break
            for p in pids:
                ki = min(max(i + km["lag"], 0), n - 1)
                cars[p].set_controls(controls(rs, keys_by_pid[p][ki], km))
            arena.step(TICKS)
            fr = _frame(arena, cars, frames[i + 1])
            objs = [_vec(fr["ball"]["location"])] + [_vec(c["location"]) for c in fr["cars"]]
            if not all(_in_box(p) for p in objs) or any(c["is_demolished"] for c in fr["cars"]):
                break
            sim.append(fr)
        for h in HORIZONS:
            if len(sim) > h:
                real, simf = frames[s + h], sim[h]
                errs["ball"][h].append(
                    math.dist(_vec(real["ball"]["location"]), _vec(simf["ball"]["location"]))
                )
                pos = {c["player_id"]: _vec(c["location"]) for c in real["cars"]}
                errs["car"][h] += [
                    math.dist(pos[c["player_id"]], _vec(c["location"])) for c in simf["cars"]
                ]
        if len(sim) >= 4:
            segments.append(sim)
        s += max(len(sim), 1)
    return segments, errs
