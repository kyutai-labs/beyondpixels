"""Guards on the properties a physical-world-model training set actually depends on.

Three of these pin fixes to bugs that silently corrupted the first generated datasets: constant
state dimensions (car angular_velocity hardcoded to zero, ball rotation never integrated, ball
z-spin identically zero), and -- the costly one -- action streams that did not explain the motion
(intent deadzones, and aerials that recorded no keys at all). A model trained on those streams
learned that keys barely matter, which surfaced as weak action following in the interactive demo.

Run:  python3 -m pytest packages/rlsynth/tests -q   (stdlib + pytest; no GPU, no torch)
"""

from __future__ import annotations

import json
import math

import pytest

from rlsynth.sim.actions import BOOST_KEY
from rlsynth.sim.run import generate_run
from rlsynth.world_profile import variants


def run(game_profile="all_normal", world="ground_truth", seed=3, duration=60.0, **kw):
    return generate_run(variants.load(world), game_profile, duration_s=duration, seed=seed, **kw)


def car_of(frame, pid):
    return next(c for c in frame["cars"] if c["player_id"] == pid)


def test_same_seed_is_byte_identical():
    a = run(seed=11, duration=30.0)
    b = run(seed=11, duration=30.0)
    assert json.dumps(a[1]) == json.dumps(b[1])
    assert a[2] == b[2]


def test_no_constant_state_dims():
    """The dims that were constant across ENTIRE v1 datasets (~18% of the state vector) must
    vary within a single minute of play: constant dims have zero range in the normalization
    stats, which made the drift metrics degenerate and gave the model nothing to learn."""
    _, frames, _ = run(seed=3)
    seen: dict[str, set] = {}
    for f in frames:
        for k in "xyzw":
            seen.setdefault(f"ball.rot.{k}", set()).add(round(f["ball"]["rotation"][k], 6))
        seen.setdefault("ball.ang.z", set()).add(round(f["ball"]["angular_velocity"]["z"], 6))
        for c in f["cars"]:
            for k in "xyz":
                seen.setdefault(f"car{c['player_id']}.ang.{k}", set()).add(
                    round(c["angular_velocity"][k], 6)
                )
    constant = sorted(k for k, v in seen.items() if len(v) <= 1)
    assert not constant, f"constant over a full run: {constant}"


def test_quaternions_stay_unit():
    _, frames, _ = run(seed=5)
    for f in frames:
        for q in [f["ball"]["rotation"]] + [c["rotation"] for c in f["cars"]]:
            assert 0.999 < math.sqrt(sum(q[k] ** 2 for k in "xyzw")) < 1.001


def test_angular_velocity_is_bounded():
    """Teleports (kickoff resets, respawns) must not serialise as physically impossible spins."""
    _, frames, _ = run(seed=5)
    for f in frames:
        for c in f["cars"]:
            for k in "xyz":
                assert abs(c["angular_velocity"][k]) <= 5.5 + 1e-9
        for k in "xyz":
            assert abs(f["ball"]["angular_velocity"][k]) <= 6.0 + 1e-9


def test_actions_explain_the_motion():
    """A tick that visibly turns records a steering key; one that visibly speeds up records a
    key that accelerates -- throttle OR boost.

    This is the property the world model trains on. The old intent-deadzone recording scored
    ~60% here; realized-motion recording scores >95%, and a regression below that threshold
    means someone reintroduced a path that moves a car without writing its keys down.

    Boost joined the accelerating set when it became an input a car can hold on its own, rather
    than a modifier of a drive it already wanted (`sim/controls.py`). With W alone the assertion
    scored 3210/3721: the 14% it called a failure were ticks accelerating on boost with no
    throttle, which is a real thing a car does and the whole point of the change.
    """
    meta, frames, actions = run(seed=3, duration=120.0)
    dt = meta["dt"]
    slot_of = {r["player_id"]: r["slot"] for r in meta["roster"]}
    turn_hit = turn_all = acc_hit = acc_all = 0
    for pid, slot in slot_of.items():
        for t in range(1, len(frames)):
            prev, cur = car_of(frames[t - 1], pid), car_of(frames[t], pid)
            if prev["is_demolished"] or cur["is_demolished"]:
                continue
            v0, v1 = prev["velocity"], cur["velocity"]
            s0, s1 = math.hypot(v0["x"], v0["y"]), math.hypot(v1["x"], v1["y"])
            keys = actions[slot][t]
            if s0 > 50 and s1 > 50:
                dpsi = abs(
                    (math.atan2(v1["y"], v1["x"]) - math.atan2(v0["y"], v0["x"]) + math.pi)
                    % (2 * math.pi)
                    - math.pi
                )
                if math.degrees(dpsi) / dt > 15:
                    # v7: the yaw rate decays over a few ticks after the key is let go, as it
                    # does in the recordings, so the key may have been held up to 3 ticks before.
                    recent = [k for f in actions[slot][max(0, t - 3) : t + 1] for k in f]
                    turn_all += 1
                    turn_hit += "A" in recent or "D" in recent
            if (s1 - s0) / dt > 60:
                acc_all += 1
                acc_hit += "W" in keys or BOOST_KEY in keys
    assert turn_all and acc_all, "run too quiet to measure"
    assert turn_hit / turn_all > 0.95, f"turning ticks keyed: {turn_hit}/{turn_all}"
    assert acc_hit / acc_all > 0.95, f"accelerating ticks keyed: {acc_hit}/{acc_all}"


def test_steering_keys_match_the_games_convention():
    """A must mean LEFT, and left is *decreasing* atan2(vy, vx) in this arena frame.

    The frame is left-handed (Unreal's, z up), so the naive right-handed reading of the
    formula is backwards. Ground truth is the recorded corpus: over 8.7k steering ticks of
    `role_multi_260605`, holding A turns the ego car -3.54 deg/frame on average (negative in
    94% of frames) and D gives +3.04. Synthetic streams had the two swapped, which taught the
    world model that A means right; nothing in training could catch it, because the
    action-following metric is contrastive and therefore sign-agnostic. Only a person driving
    the model noticed.
    """
    meta, frames, actions = run(seed=3, duration=120.0)
    slot_of = {r["player_id"]: r["slot"] for r in meta["roster"]}
    turns = {"A": [], "D": []}
    for pid, slot in slot_of.items():
        for t in range(1, len(frames)):
            prev, cur = car_of(frames[t - 1], pid), car_of(frames[t], pid)
            if prev["is_demolished"] or not prev["is_on_ground"] or not cur["is_on_ground"]:
                continue
            v0, v1 = prev["velocity"], cur["velocity"]
            if math.hypot(v0["x"], v0["y"]) < 500 or math.hypot(v1["x"], v1["y"]) < 500:
                continue
            keys = actions[slot][t]
            side = ("A" in keys) - ("D" in keys)
            if not side:
                continue
            dpsi = math.atan2(v1["y"], v1["x"]) - math.atan2(v0["y"], v0["x"]) + math.pi
            dpsi = dpsi % (2 * math.pi) - math.pi
            turns["A" if side > 0 else "D"].append(math.degrees(dpsi))

    assert len(turns["A"]) > 50 and len(turns["D"]) > 50, "run too quiet to measure"
    mean_a = sum(turns["A"]) / len(turns["A"])
    mean_d = sum(turns["D"]) / len(turns["D"])
    frac_a = sum(1 for x in turns["A"] if x < 0) / len(turns["A"])
    assert mean_a < 0, f"A must turn left (decreasing atan2), got {mean_a:+.2f} deg/frame"
    assert mean_d > 0, f"D must turn right (increasing atan2), got {mean_d:+.2f} deg/frame"
    assert frac_a > 0.75, f"only {frac_a:.0%} of A ticks turned left"


def test_ability_keys_join_the_stream():
    """A magnet pull must serialise as MagnetKey on exactly the frames whose state says so."""
    meta, frames, actions = run(
        game_profile="magnet_duel", world="ground_truth_magnet", seed=2, duration=120.0
    )
    slot_of = {r["player_id"]: r["slot"] for r in meta["roster"]}
    pulls = presses = 0
    for pid, slot in slot_of.items():
        for t, f in enumerate(frames):
            active = car_of(f, pid).get("is_using_magnet", False)
            pressed = "MagnetKey" in actions[slot][t]
            pulls += active
            presses += pressed
            assert active == pressed, f"frame {t}: is_using_magnet={active}, key={pressed}"
    assert pulls > 0, "no magnet episode in 120s -- pick another seed"


def test_overtime_is_reachable():
    """With end_on_overtime=False a tied match plays sudden death and is_overtime serialises
    True. Seed 10 ties at 300s regulation under noob_lobby; if generation churn ever moves that,
    scan a few seeds rather than deleting the test."""
    for seed in (10, 4, 17, 23):
        _, frames, _ = run(
            game_profile="noob_lobby", seed=seed, duration=340.0, end_on_overtime=False
        )
        if any(f["game"]["is_overtime"] for f in frames):
            return
    pytest.fail("no overtime in 4 candidate seeds of 340s noob_lobby")


def test_key_holds_are_not_one_tick():
    """Keys must LAST. This is the defect the held-control layer exists to fix.

    Measured on the recorded corpus (`role_multi_260605`, 36 streams, 352k frames at 20 fps) the
    throttle key's mean hold is 16.6 frames and its median 4, and 37% of one-second ground windows
    have it held for the whole second. Before `sim/controls.py` the generated streams gave a mean
    of 4.1 frames and 1.0% of windows, because the drive re-solved its intent every tick and the
    keys were read back out of one tick's motion.

    The thresholds here are deliberately loose -- this guards the mechanism, not the calibration.
    A mean throttle hold under 8 frames means someone has put the per-tick decision back.
    """
    _meta, frames, actions = run(game_profile="zoo2_lobby", seed=5, duration=240.0)
    del frames
    for key, min_mean, min_frac_1s in (("W", 8.0, 0.10), ("A", 2.5, 0.0), ("D", 2.5, 0.0)):
        runs, held_1s, windows = [], 0, 0
        for stream in actions.values():
            cur = 0
            for ks in stream:
                if key in ks:
                    cur += 1
                elif cur:
                    runs.append(cur)
                    cur = 0
            if cur:
                runs.append(cur)
            for t in range(0, len(stream) - 20, 5):
                windows += 1
                held_1s += all(key in stream[u] for u in range(t, t + 20))
        assert runs, f"{key} never pressed"
        mean = sum(runs) / len(runs)
        assert mean >= min_mean, f"{key} mean hold {mean:.1f} frames, under {min_mean}"
        assert held_1s / windows >= min_frac_1s, (
            f"{key} held a whole second in {100 * held_1s / windows:.2f}% of windows"
        )


def test_boost_alone_speeds_the_car_up():
    """Holding boost with no throttle must ACCELERATE the car.

    The action probe measured the opposite on the zoo2 dataset: -82 uu/s over a ground second
    against the recorded corpus's +319, because boost existed only as a modifier of a drive the
    car already wanted and every low-tank branch handed back want_boost=False. Boost is an input
    of its own now, with its own thrust term, so this is a property of the physics rather than of
    any profile -- which is why it is asserted on the generated stream and not on a knob.
    """
    meta, frames, actions = run(game_profile="zoo2_lobby", seed=7, duration=180.0)
    dt = meta["dt"]
    slot_of = {r["player_id"]: r["slot"] for r in meta["roster"]}
    gains, n = 0.0, 0
    for pid, slot in slot_of.items():
        for t in range(1, len(frames)):
            keys = actions[slot][t]
            if BOOST_KEY not in keys:
                continue
            if any(k in keys for k in ("W", "S", "A", "D")):
                continue  # boost ALONE: no throttle, no brake, no steering
            prev, cur = car_of(frames[t - 1], pid), car_of(frames[t], pid)
            if prev["is_demolished"] or not prev["is_on_ground"] or prev["boost_amount"] <= 0:
                continue  # v7 records boost pressed on an empty tank, which pushes nothing
            v0, v1 = prev["velocity"], cur["velocity"]
            s0 = math.hypot(v0["x"], v0["y"])
            if s0 > 2200:
                continue  # already at the cap: nothing left for boost to add
            gains += (math.hypot(v1["x"], v1["y"]) - s0) / dt
            n += 1
    assert n > 50, f"only {n} boost-alone ground ticks -- pick another seed"
    assert gains / n > 0, f"boost alone decelerates the car: {gains / n:+.1f} uu/s^2 over {n} ticks"


def test_sim_fps_decimates_one_simulation():
    """The property the fps zoo rests on: with `sim_fps` pinned, two rates are the SAME run.

    Without it, `fps` changes the tick length and the two runs are different simulations that
    merely share a profile -- which would confound "frame rate" with "a differently-behaved bot"
    in any dataset built by varying it.
    """
    frames, actions = {}, {}
    for fps in (10, 20, 60):
        meta, fr, ac = run(seed=5, duration=30.0, fps=fps, sim_fps=120)
        assert meta["fps"] == fps and meta["sim_fps"] == 120
        assert meta["sim_stride"] == 120 // fps
        assert len(fr) == int(30.0 * fps)
        frames[fps], actions[fps] = fr, ac

    # Every 6th frame of the 60 fps run IS the 10 fps run, and every 3rd IS the 20 fps run.
    assert json.dumps(frames[10]) == json.dumps(frames[60][5::6])
    assert json.dumps(frames[20]) == json.dumps(frames[60][2::3])
    assert json.dumps(frames[10]) == json.dumps(frames[20][1::2])

    # An action row is the union of the presses over the ticks its frame covers, so nothing a car
    # did between two 10 fps frames is lost -- it is merged into the frame that follows it.
    for slot, coarse in actions[10].items():
        fine = actions[60][slot]
        assert len(coarse) * 6 == len(fine)
        for i, keys in enumerate(coarse):
            assert set(keys) == set().union(*(set(k) for k in fine[i * 6 : (i + 1) * 6]))


def test_sim_fps_must_divide_the_recording_rate():
    with pytest.raises(ValueError, match="does not divide"):
        run(seed=1, duration=5.0, fps=45, sim_fps=120)


def test_fit_reproduces_the_shipped_profile(tmp_path):
    """The world profile's provenance: refitting the shipped corpus statistics gives it back."""
    from pathlib import Path

    from rlsynth.assets import CAR_FIT, PROFILE, STATS
    from rlsynth.world_profile.fit import fit

    fit(STATS, CAR_FIT).save(str(tmp_path / "profile.json"))
    assert (tmp_path / "profile.json").read_text() == Path(PROFILE).read_text()
