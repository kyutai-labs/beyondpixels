"""The fitted world profile: corpus statistics -> `Profile`.

`python -m rlsynth fit` turns `rlsynth.assets.STATS` (merged statistics of 2,535 Rocket Science
files, with 12 verbatim exemplar chunks: the ball, the field) and `rlsynth.assets.CAR_FIT` (the
car, measured on 300 whole recorded matches by `scripts/fit_rolesynth_car.py`; engine v7) into
`rlsynth.assets.PROFILE`, byte for byte.

Two kinds of quantity come out of here and they are kept apart on purpose:

* **Measured** -- histograms and the constants a joint fit can pin down: `Origin("fitted", ...)`.
* **Asserted** -- arena geometry, speed caps, the supersonic threshold. The data is *consistent*
  with these but does not determine them; they are Rocket League constants: `Origin("prior", ...)`.
"""

from __future__ import annotations

import json
import math

from .model import Hist, Origin, Profile

# The statistics file's frozen bin edges (it stores counts only). Do not adjust: the counts were
# accumulated against exactly these.
HIST_BINS: dict[str, list[float]] = {
    "gravity_est": [float(x) for x in range(-1200, 201, 40)],  # uu/s^2, ball airborne
    "bounce_restitution": [x / 20 for x in range(41)],  # |vz_out/vz_in|, 0..2.0
    "car_speed_nonSS": [float(x * 50) for x in range(47)],  # 0..2300 uu/s
    "car_speed_SS": [float(2150 + x * 5) for x in range(31)],  # 2150..2300
    "boost_drain_rate": [x / 40 for x in range(41)],  # fraction/s, 0..1
    "ball_speed": [float(x * 100) for x in range(41)],  # 0..4000
    "car_pos_x": [float(x * 200) for x in range(-21, 22)],  # -4200..4200
    "car_pos_y": [float(x * 200) for x in range(-31, 32)],  # -6200..6200
    "ball_z": [float(x * 40) for x in range(51)],  # 0..2000
}

# Distributions to publish: profile key -> stats histogram key. Names are case-sensitive and
# are consumed by the simulator and by profile overlays, so they must stay stable.
_DISTRIBUTIONS = {
    "ball_speed": "ball_speed",
    "ball_z": "ball_z",
    "car_speed_nonSS": "car_speed_nonSS",
    "car_speed_SS": "car_speed_SS",
    "boost_drain_rate_frac_per_s": "boost_drain_rate",
    "bounce_restitution": "bounce_restitution",
    "car_pos_x": "car_pos_x",
    "car_pos_y": "car_pos_y",
}

# Quantities the dataset cannot settle, asserted from the game itself. Each carries its reason.
_PRIORS = {
    "car_ground_z": (17.01, "car chassis resting height; a fixed property of the car model"),
    "ball_radius_uu": (92.75, "ball radius: the recorded ball rests at z = 92.75 (v6: 92.0)"),
    "ball_restitution": (
        0.600,
        (
            "floor and wall restitution measured on recorded bounces (0.600; RocketSim 0.600) "
            "by scripts/rocketsim_validation/physics_table.py, branch paper/measure; v7"
        ),
    ),
    "field_x_uu": (4096.0, "soccar half-width"),
    "field_y_uu": (5120.0, "soccar half-length, excluding goal depth"),
    "field_z_uu": (2044.0, "ceiling height"),
    "field_corner_sum_uu": (
        8064.0,
        (
            "the arena is an octagon: |x|+|y| <= 8064 chamfers the corners. "
            "Absent from the old profile entirely, which is why the simulator "
            "clamped to a rectangle -- OBSERVATIONS.md #13"
        ),
    ),
    "supersonic_threshold_uu_s": (2200.0, "speed at which is_supersonic latches on"),
    "max_speed_uu_s": (2300.0, "hard car speed cap"),
    "max_dodge_time_s": (1.25, "constant in every observed frame"),
    "ball_max_speed_uu_s": (6000.0, "ball speed ceiling"),
}


def _median_of_hist(edges: list[float], counts: list[int]) -> float:
    n = sum(counts)
    acc = 0
    for i, c in enumerate(counts):
        acc += c
        if acc >= 0.5 * n:
            return (edges[i] + edges[i + 1]) / 2
    return (edges[-2] + edges[-1]) / 2


def car_constants(car_fit: dict, gravity: float) -> dict[str, tuple[object, str]]:
    """The car's physics (engine v7) out of `scripts/fit_rolesynth_car.py`'s measurements.

    v6 drove the car with hand-set behaviour knobs (jump 1,000 uu/s against a measured 304, boost
    150 uu/s^2 against 973, a throttle that kept pushing to 2,199 uu/s against 1,410). These are now
    physics: one value per world, measured with the keys the recorded bots held.
    """
    n = car_fit["source"]["matches"]
    src = f"RoSc train, {n} matches, median"
    vz = car_fit["jump_vz_uu_s"]
    # The jump: the first airborne frame shows vz[0], then the held key adds lift while vz rises.
    # The held phase is the frames over which the median rises, its lift what makes it rise
    # against gravity.
    hold = next(i for i in range(1, len(vz)) if vz[i] < vz[i - 1]) - 1
    rise = (vz[hold] - vz[0]) / hold  # uu/s per frame, net of gravity
    dt = 0.05
    edges = car_fit["speed_bins_uu_s"]
    # Below the first bin the first bin's rate holds: this car cannot drive up a wall, so one
    # stopped against it has to be able to pivot away.
    turn = [[(lo + hi) / 2, round(r, 1)]
            for lo, hi, r in zip(edges[:-1], edges[1:], car_fit["turn_rate_deg_s"], strict=True)
            if math.isfinite(r)]  # fmt: skip
    return {
        "car_throttle_accel_uu_s2": (car_fit["throttle_accel0_uu_s2"], f"{src}: W alone, a = a0 (1 - v / fade) below the top speed"),
        "car_throttle_fade_uu_s": (car_fit["throttle_fade_uu_s"], f"{src}: the same least-squares line"),
        "car_throttle_top_speed_uu_s": (car_fit["throttle_top_speed_uu_s"], f"{src}: W alone, the speed cars cruise at"),
        "car_boost_accel_uu_s2": (car_fit["boost_accel_uu_s2"], f"{src}: W + boost above the throttle top speed"),
        "car_coast_decel_uu_s2": (car_fit["coast_decel_uu_s2"], f"{src}: no key held"),
        "car_brake_decel_uu_s2": (car_fit["brake_decel_uu_s2"], f"{src}: S alone, moving forward"),
        "car_boost_drain_per_s": (car_fit["boost_drain_per_s"], f"{src}: tank fraction per second of boost"),
        "car_jump_impulse_uu_s": (vz[0] - rise, f"{src}: so the first airborne frame shows {vz[0]:.0f} uu/s"),
        "car_jump_hold_accel_uu_s2": (rise / dt - gravity, f"{src}: lift while the jump is held"),
        "car_jump_hold_s": (hold * dt, f"{src}: the frames over which the jump's vz still rises"),
        "car_dodge_impulse_uu_s": (car_fit["dodge_dv_uu_s"], f"{src}: horizontal speed gained, dodges below 1,200 uu/s"),
        "car_turn_rate_curve": (turn, f"{src}: 95th-percentile yaw rate with a steering key held (the limit; a driver's lock sets how much of it), deg/s by speed"),
        "car_yaw_response": (car_fit["yaw_response"], f"{src}: share of the gap to full lock closed per frame"),
    }  # fmt: skip


def fit(stats_path: str, car_fit_path: str | None = None) -> Profile:
    """Build a Profile from a statistics file (`rlsynth.assets.STATS`) and the car measurements
    (`rlsynth.assets.CAR_FIT`)."""
    from .freeflight import fit_gravity_and_drag

    with open(stats_path) as f:
        raw = json.load(f)
    hists = {k: (HIST_BINS[k], counts) for k, counts in raw["hist"].items() if k in HIST_BINS}

    constants: dict[str, float] = {}
    origins: dict[str, Origin] = {}
    distributions: dict[str, Hist] = {}
    for pkey, skey in _DISTRIBUTIONS.items():
        edges, counts = hists[skey]
        n = sum(counts)
        distributions[pkey] = Hist(list(edges), [float(c) for c in counts], n=n)
        origins[pkey] = Origin("fitted", f"n={n}")

    # -- gravity and drag ----------------------------------------------------
    # Jointly fit from clean (bounce-free, wall-free, car-free) free-flight windows in the
    # exemplars. Forward-simulating with them roughly halves the 1 s-horizon position error
    # versus the histogram-median estimate, which ignores drag and is contaminated ~18% of the
    # time by mid-air collision frame pairs (OBSERVATIONS.md #3, #9).
    gravity, drag, diag = fit_gravity_and_drag(raw["exemplars"])
    fitted_by = f"joint free-flight fit, {diag['n_windows']} windows"
    constants["gravity_uu_s2"] = gravity
    origins["gravity_uu_s2"] = Origin("fitted", fitted_by)
    constants["ball_drag_per_s"] = drag
    origins["ball_drag_per_s"] = Origin("fitted", fitted_by)
    e, c = hists["gravity_est"]
    constants["gravity_uu_s2_coarse"] = _median_of_hist(e, c)
    origins["gravity_uu_s2_coarse"] = Origin("fitted", "histogram median, drag ignored")

    # Medians: the honest point estimates of the two remaining measured constants.
    for key, skey in (
        ("boost_drain_frac_per_s", "boost_drain_rate"),
        ("bounce_restitution_median", "bounce_restitution"),
    ):
        e, c = hists[skey]
        constants[key] = _median_of_hist(e, c)
        origins[key] = Origin("fitted", f"n={sum(c)}, median")

    # -- the car (v7) ---------------------------------------------------------
    if car_fit_path is not None:
        with open(car_fit_path) as f:
            car = json.load(f)
        for key, (value, why) in car_constants(car, gravity).items():
            constants[key] = value
            origins[key] = Origin("fitted", why)

    # -- asserted constants --------------------------------------------------
    for key, (value, why) in _PRIORS.items():
        constants[key] = value
        origins[key] = Origin("prior", why)

    meta = {
        "n_files_sampled": raw["n_files"],
        "n_frames_sampled": raw["n_frames"],
        "fps": 20,
        "dt": 0.05,
        "demolitions": "Random 4 s clips almost never contain one (0 in ~624k sampled car-frames, "
        "OBSERVATIONS.md #1), but whole recorded matches do: 0.5 per 5 min, in 44% of matches "
        "(the corpus event logs). Modelled from game mechanics (supersonic, front-on contact).",
        "attacker_player_id": "set far more often than is_demolished is true; treat as a sticky "
        "'last attacker', not a transient flag. See OBSERVATIONS.md #2.",
        "gravity_fit_diagnostics": diag,
    }
    return Profile(constants=constants, distributions=distributions, origins=origins, meta=meta)
