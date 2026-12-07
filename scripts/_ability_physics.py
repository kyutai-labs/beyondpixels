"""Physics readouts for the two invented RoLeSynth abilities, read off a state trajectory.

What the engine does (packages/rlsynth/src/rlsynth/sim/behaviors):

* MAGNET writes the ball's velocity each tick: an acceleration of `magnet_accel` (3500 uu/s^2,
  gravity is 650) toward a capture point just in front of the ego car's nose, with the sideways
  component damped. Readouts: the cosine between the ball's acceleration and the ball->ego-car
  direction (+1 = pulled straight at the car), and how fast the ball-car distance shrinks.
* HOVER sets the ego car's vertical speed to hold it at `hover_height_uu`. Readouts: the ego
  car's height and |vertical speed| on the held frames.

Every readout is computed the same way on a ground-truth window and on a model's rollout of it,
so "correct" means the model's readout matches the engine's, not just that it moves when the key
is deleted. All inputs are raw states (uu) at one rate `hz`; `held` marks the frames the ego holds
the key, `start` is the first generated frame. A readout over no frames is NaN.
"""

from __future__ import annotations

import numpy as np

#: |ball acceleration| below this (uu/s^2) carries no direction worth scoring: a ball rolling at
#: constant speed. Gravity alone is 650.
MIN_ACCEL = 300.0


def indices(field_names: list[str], n_cars: int) -> tuple[list[int], list[list[int]]]:
    ball = [field_names.index(f"ball.location.{c}") for c in "xyz"]
    cars = [[field_names.index(f"cars.{i}.location.{c}") for c in "xyz"] for i in range(n_cars)]
    return ball, cars


def _masked_mean(x: np.ndarray, mask: np.ndarray) -> float:
    x = x[mask & np.isfinite(x)]
    return float(x.mean()) if x.size else float("nan")


def readouts(
    states: np.ndarray,
    slot: np.ndarray,
    held: np.ndarray,
    start: int,
    hz: float,
    field_names: list[str],
    n_cars: int,
) -> dict[str, list[float]]:
    """states (B, T, D), slot (B,), held (B, T) bool -> per-window readouts over the generated
    frames t >= start (the held ones where the readout is about the key):

        magnet_cos        mean cos(ball accel, ball -> ego car) over held frames with |a| > MIN_ACCEL
        approach_speed    mean -d|ball - car|/dt over held frames (uu/s, + = closing)
        dist_change       |ball - car| at the last frame minus at the last context frame (uu)
        ego_z             mean ego car height over held frames (uu)
        ego_abs_vz        mean |d z/dt| of the ego car over held frames (uu/s)
        n_held            number of held generated frames
    """
    ball_i, car_i = indices(field_names, n_cars)
    s = np.nan_to_num(states.astype(np.float64))
    b, t, _ = s.shape
    ball = s[..., ball_i]
    car = np.stack([s[k][:, car_i[int(slot[k])]] for k in range(b)])
    gen = np.zeros(t, bool)
    gen[start:] = True
    mask = held.astype(bool) & gen[None]

    # Central second difference: acceleration at frames 1..T-2.
    acc = np.full_like(ball, np.nan)
    acc[:, 1:-1] = (ball[:, 2:] - 2 * ball[:, 1:-1] + ball[:, :-2]) * hz * hz
    to_car = car - ball
    unit = to_car / np.maximum(np.linalg.norm(to_car, axis=-1, keepdims=True), 1e-6)
    a_norm = np.linalg.norm(acc, axis=-1)
    cos = (acc * unit).sum(-1) / np.maximum(a_norm, 1e-6)
    cos = np.where(a_norm > MIN_ACCEL, cos, np.nan)

    dist = np.linalg.norm(to_car, axis=-1)
    approach = np.full_like(dist, np.nan)
    approach[:, 1:-1] = -(dist[:, 2:] - dist[:, :-2]) * hz / 2
    z = car[..., 2]
    vz = np.full_like(z, np.nan)
    vz[:, 1:-1] = np.abs(z[:, 2:] - z[:, :-2]) * hz / 2

    out: dict[str, list[float]] = {
        k: []
        for k in ("magnet_cos", "approach_speed", "dist_change", "ego_z", "ego_abs_vz", "n_held")
    }
    for k in range(b):
        m = mask[k]
        out["magnet_cos"].append(_masked_mean(cos[k], m))
        out["approach_speed"].append(_masked_mean(approach[k], m))
        out["dist_change"].append(float(dist[k, -1] - dist[k, start - 1]))
        out["ego_z"].append(_masked_mean(z[k], m))
        out["ego_abs_vz"].append(_masked_mean(vz[k], m))
        out["n_held"].append(float(m.sum()))
    return out


def held_at_rate(key_presses: np.ndarray, td: int) -> np.ndarray:
    """(B, T_video) key column -> (B, T_video // td): a latent frame is held if any of its
    video frames is."""
    b, t = key_presses.shape
    t = t // td * td
    return key_presses[:, :t].reshape(b, -1, td).max(-1) > 0


def stats(values) -> dict:
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=np.float64)
    if not v.size:
        return {"n": 0, "mean": float("nan"), "sem": float("nan"), "median": float("nan")}
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "sem": float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0,
        "median": float(np.median(v)),
    }


def paired(a, b, bootstrap: int = 1000, seed: int = 0) -> dict:
    """a - b paired per window (NaN pairs dropped): mean, Cohen's d and bootstrap 95 % CIs."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = (a - b)[np.isfinite(a) & np.isfinite(b)]
    if d.size < 2:
        return {"n": int(d.size), "mean_diff": float("nan"), "cohens_d": float("nan")}
    sd = d.std(ddof=1)
    out = {
        "n": int(d.size),
        "mean_diff": float(d.mean()),
        "cohens_d": float(d.mean() / sd) if sd else float("nan"),
    }
    rng = np.random.default_rng(seed)
    draws = d[rng.integers(0, d.size, (bootstrap, d.size))]
    out["mean_diff_ci"] = [float(x) for x in np.quantile(draws.mean(1), [0.025, 0.975])]
    return out


def unpaired_d(a, b) -> dict:
    """Cohen's d (pooled sd) of a vs b, NaNs dropped."""
    a = np.asarray([x for x in a if np.isfinite(x)], np.float64)
    b = np.asarray([x for x in b if np.isfinite(x)], np.float64)
    if a.size < 2 or b.size < 2:
        return {"mean_diff": float("nan"), "cohens_d": float("nan")}
    pooled = np.sqrt(
        ((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2)
    )
    return {
        "mean_diff": float(a.mean() - b.mean()),
        "cohens_d": float((a.mean() - b.mean()) / pooled) if pooled else float("nan"),
    }
