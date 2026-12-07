"""Turning an inverse-renderer posterior dump into the quantities Figure 6 / Appendix J are made of.

Pure numpy, no torch, so it runs on a login node. `scripts/eval_dual_stream_uncertainty.py`
writes the states at the model's latent rate (10 Hz for the paper's models), so every time
constant below is read from the clip's `fps`, not counted in frames.

Three things are worth stating before any number here is read.

**Visibility is reconstructed, not recorded.** The recordings carry no camera pose. The ball cam
is rebuilt from the physical state -- `CAM_DISTANCE` behind the car on the horizontal line through
the ball, `CAM_HEIGHT` up, pitched down a fitted `CAM_PITCH` -- ignoring occlusion, the camera's
spring and the player's own FOV slider. So `visibility` returns the answer at several frustum
widths and every figure that splits on it says which one it used.

**Same-team car slots are exchangeable.** Slots are ordered by `(team, player_id)` and pixels
cannot show a player id, so a sample that puts the right cars in the wrong slots is a labelling
difference. `matched_car_positions` resolves that against the truth, per frame and per seed,
before anything is scored. The ego slot is never permuted: the model is told which slot it is.

**The ground plane is the whole story.** Everything here is the (x, y) plane, in unreal units.
The arena is 8192 x 10240 uu and a car is about 120 uu long.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from pathlib import Path

import numpy as np

N_CARS = 4  # data.physical_states.N_CARS, restated so this module needs no torch


# --- reading positions out of raw state vectors, and resolving who is who -------------------


def car_positions(states: np.ndarray, names: list[str]) -> np.ndarray:
    """(..., D) raw states -> (..., N_CARS, 3) car locations."""
    columns = [[names.index(f"cars.{i}.location.{c}") for c in "xyz"] for i in range(N_CARS)]
    return np.stack([states[..., cols] for cols in columns], axis=-2)


def teams_of(state: np.ndarray, names: list[str]) -> np.ndarray:
    return np.round([state[names.index(f"cars.{i}.team")] for i in range(N_CARS)])


def match_identities(
    sampled: np.ndarray, truth: np.ndarray, teams: np.ndarray, ego: int
) -> np.ndarray:
    """Permute same-team car slots per seed onto the assignment closest to the truth.

    The ego slot is exempt: it is named to the model by the `slot` input.

    sampled: (n_seeds, N_CARS, 3); truth: (N_CARS, 3) -> sampled, reordered.
    """
    out = sampled.copy()
    for team in np.unique(teams):
        group = [i for i in range(N_CARS) if teams[i] == team and i != ego]
        if len(group) < 2:
            continue
        for seed in range(sampled.shape[0]):
            best = min(
                permutations(group),
                key=lambda order: sum(
                    np.linalg.norm(sampled[seed, taken, :2] - truth[slot, :2])
                    for slot, taken in zip(group, order)
                ),
            )
            out[seed, group] = sampled[seed, list(best)]
    return out


# --- the approximate ball-cam geometry, for deciding what the ego player can see ---------

CAM_DISTANCE = 270.0
CAM_HEIGHT = 110.0
# The real ball cam holds the ball above centre rather than dead centre, so the axis sits below
# the camera-to-ball line. Fitted by eye against the ball and the ego car on several frames, where
# the residual runs 4-12 degrees depending on how high the ball is.
CAM_PITCH = 8.0
ASPECT = 16 / 9
# The in-game FOV slider, horizontal degrees: 90 is the default, 110 the maximum.
FOV_DEFAULT = 90.0
FOV_MAX = 110.0
CAR_HEIGHT = 17.0  # roughly half a car's height, so the target point is its middle


def camera_pose(
    car: np.ndarray, ball: np.ndarray, pitch: float = CAM_PITCH
) -> tuple[np.ndarray, np.ndarray]:
    """(camera position, unit forward) for one or many frames of (..., 3) locations."""
    to_ball = ball - car
    horizontal = to_ball.copy()
    horizontal[..., 2] = 0.0
    norm = np.linalg.norm(horizontal, axis=-1, keepdims=True)
    horizontal = np.divide(horizontal, norm, out=np.zeros_like(horizontal), where=norm > 1e-6)

    position = car - CAM_DISTANCE * horizontal
    position[..., 2] += CAM_HEIGHT
    forward = ball - position
    forward /= np.linalg.norm(forward, axis=-1, keepdims=True)
    return position, pitch_down(forward, pitch)


def pitch_down(forward: np.ndarray, degrees: float) -> np.ndarray:
    """Tilt `forward` down by `degrees` around the camera's own horizontal axis."""
    if degrees == 0:
        return forward
    up_world = np.zeros_like(forward)
    up_world[..., 2] = 1.0
    right = np.cross(up_world, forward)
    right /= np.linalg.norm(right, axis=-1, keepdims=True)
    up = np.cross(forward, right)
    angle = np.radians(degrees)
    return forward * np.cos(angle) - up * np.sin(angle)


def screen_angles(
    position: np.ndarray, forward: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Horizontal and vertical angles of `target` off the camera axis, in degrees, plus depth.

    Depth is the along-axis distance: negative means the target is behind the camera.
    """
    up_world = np.zeros_like(forward)
    up_world[..., 2] = 1.0
    # up x forward, not forward x up: the arena's x axis points to the *left* of a camera
    # looking down +y, the same handedness the radar's `_world_to_img` draws.
    right = np.cross(up_world, forward)
    right /= np.linalg.norm(right, axis=-1, keepdims=True)
    up = np.cross(forward, right)

    v = target - position
    depth = np.sum(v * forward, axis=-1)
    safe = np.maximum(np.abs(depth), 1e-6) * np.sign(np.where(depth == 0, 1.0, depth))
    horizontal = np.degrees(np.arctan2(np.sum(v * right, axis=-1), safe))
    vertical = np.degrees(np.arctan2(np.sum(v * up, axis=-1), safe))
    return horizontal, vertical, depth


def visible(
    position: np.ndarray, forward: np.ndarray, target: np.ndarray, fov: float, margin: float = 1.0
) -> np.ndarray:
    """Is `target` inside a `fov`-wide (horizontal, 16:9) frustum, shrunk by `margin`?

    `margin` < 1 keeps a target away from the screen edge, where the camera lag this model
    ignores would decide the answer.
    """
    h_half = margin * fov / 2
    v_half = margin * np.degrees(np.arctan(np.tan(np.radians(fov / 2)) / ASPECT))
    horizontal, vertical, depth = screen_angles(position, forward, target)
    return (depth > 0) & (np.abs(horizontal) < h_half) & (np.abs(vertical) < v_half)


# --- the posterior dump, and the calibration quantities ---------------------------------

#: Frustum widths the visibility split is reported at. `nominal` is the in-game default FOV at face
#: value; `narrow` and `wide` are the two the clip scan used, and exist so a figure can show that
#: the ego/others contrast does not live on the boundary.
FRUSTUM_MARGINS = {"narrow": 0.7, "nominal": 1.0, "wide": 1.15}


@dataclass
class Clip:
    """One dump: the truth, the posterior samples, and everything needed to read them."""

    name: str
    truth: np.ndarray  #: (T, D) recorded state
    samples: np.ndarray  #: (S, T, D) posterior read-outs, one per seed
    reference: np.ndarray  #: (T, D) the single rollout whose video was decoded
    field_names: list[str]
    slot: int  #: the ego car's slot
    n_players: int
    n_context: int  #: frames of prompt before the read-out starts
    fps: int
    video_path: Path | None

    @property
    def n_seeds(self) -> int:
        return self.samples.shape[0]

    @property
    def n_frames(self) -> int:
        return self.truth.shape[0]

    @property
    def generated(self) -> slice:
        """The frames the read-out actually produced. Everything is scored on these."""
        return slice(self.n_context, None)


def load_clip(path: str | Path) -> Clip:
    """Read one `clip{seed}.npz`, and its video beside it if that was written too."""
    path = Path(path)
    d = np.load(path, allow_pickle=False)
    video = path.with_name(f"{path.stem}_video.mp4")
    return Clip(
        name=path.stem,
        truth=d["truth"].astype(np.float64),
        samples=d["samples"].astype(np.float64),
        reference=d["reference"].astype(np.float64),
        field_names=[str(n) for n in d["field_names"]],
        slot=int(d["slot"]),
        n_players=int(d["n_players"]),
        n_context=int(d["n_context"]),
        fps=int(d["fps"]),
        video_path=video if video.exists() else None,
    )


def load_clips(dump_dir: str | Path) -> list[Clip]:
    paths = sorted(Path(dump_dir).glob("clip*.npz"), key=lambda p: int(p.stem[len("clip") :]))
    if not paths:
        raise FileNotFoundError(f"no clip*.npz under {dump_dir}")
    return [load_clip(p) for p in paths]


def ball_xy(clip: Clip, states: np.ndarray) -> np.ndarray:
    """(..., D) states -> (..., 2) ball position in the ground plane."""
    columns = [clip.field_names.index(f"ball.location.{c}") for c in "xy"]
    return states[..., columns]


def matched_car_positions(clip: Clip) -> tuple[np.ndarray, np.ndarray]:
    """-> (truth (T, n_cars, 3), samples (S, T, n_cars, 3)) with same-team slots resolved.

    The permutation is solved per frame against that frame's truth, which is the same convention
    `match_identities` was written for and the one the paper's 1565-2277 uu was measured under. The ego slot is never permuted: the model is told which slot is the ego.
    """
    truth = car_positions(clip.truth, clip.field_names)
    sampled = car_positions(clip.samples, clip.field_names)
    teams = teams_of(clip.truth[0], clip.field_names)
    matched = np.stack(
        [match_identities(sampled[:, t], truth[t], teams, clip.slot) for t in range(clip.n_frames)],
        axis=1,
    )
    return truth, matched


def visibility(clip: Clip, truth_cars: np.ndarray) -> dict[str, np.ndarray]:
    """-> {frustum name: (T, n_cars) bool}, from the *recorded* ego car and ball.

    The camera is reconstructed from the truth, never from a sample: this is the question "was the
    car on screen", which is a fact about the recording, not about what the model believed.
    """
    ego = truth_cars[:, clip.slot]
    ball = clip.truth[:, [clip.field_names.index(f"ball.location.{c}") for c in "xyz"]]
    position, forward = camera_pose(ego.copy(), ball.copy())
    out = {}
    for name, margin in FRUSTUM_MARGINS.items():
        out[name] = np.stack(
            [
                visible(position, forward, truth_cars[:, i], FOV_DEFAULT, margin)
                for i in range(truth_cars.shape[1])
            ],
            axis=1,
        )
    return out


def spread_and_error(
    truth_cars: np.ndarray, sampled_cars: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (predicted, realised, offset), each (T, n_cars), all in uu in the ground plane.

    The pair the reliability diagram plots, and the reason it can be read as a diagonal:

    * `predicted` is the root-mean-square distance between **two independent draws** of the
      posterior, `sqrt(2) * sigma`, where `sigma^2` is the unbiased total ground-plane variance
      across seeds. It uses no ground truth whatsoever -- it is purely what the model says about
      itself.
    * `realised` is the root-mean-square distance from a draw to the **truth**.

    If the samples really are draws from a posterior the truth is also a draw from, those two
    expectations are the same number, so a calibrated model sits on the diagonal. Above the
    diagonal is overconfident (the spread understates the error), below it is underconfident.

    `offset` is the distance from the posterior mean to the truth, which is the ordinary point
    error and is reported alongside so a reader can see how much of `realised` is bias rather
    than spread.
    """
    xy_truth = truth_cars[..., :2]  # (T, n_cars, 2)
    xy_samples = sampled_cars[..., :2]  # (S, T, n_cars, 2)
    # ddof=1: sigma^2 has to be an unbiased estimate of the posterior variance or the diagonal
    # is off by sqrt((S-1)/S), which at S=10 is a 5% tilt and would read as overconfidence.
    variance = xy_samples.var(axis=0, ddof=1).sum(axis=-1)  # (T, n_cars)
    predicted = np.sqrt(2.0 * variance)
    deviation = np.linalg.norm(xy_samples - xy_truth[None], axis=-1)  # (S, T, n_cars)
    realised = np.sqrt((deviation**2).mean(axis=0))
    offset = np.linalg.norm(xy_samples.mean(axis=0) - xy_truth, axis=-1)
    return predicted, realised, offset


def rank_of_truth(truth_cars: np.ndarray, sampled_cars: np.ndarray) -> np.ndarray:
    """-> (T, n_cars, 2) rank of the truth among the S samples, per coordinate, in 0..S.

    The rank histogram, which is the assumption-free calibration test: if the truth really is
    exchangeable with the samples, its rank is uniform over the S+1 slots. A U shape means the
    truth lands outside the ensemble too often -- the posterior is too narrow. A dome means it
    lands in the middle too often -- too wide. Per coordinate rather than per distance, because a
    distance-to-the-mean rank is not uniform even under perfect calibration.
    """
    return (sampled_cars[..., :2] < truth_cars[None, ..., :2]).sum(axis=0)


def covered(truth_cars: np.ndarray, sampled_cars: np.ndarray, level: float = 0.9) -> np.ndarray:
    """-> (T, n_cars) bool: is the truth inside the nominal `level` region of the posterior?

    A Gaussian region, from the sample mean and the sample covariance, inflated by `1 + 1/S` for
    the mean's own error. That the posterior is Gaussian is an assumption and it is the weak point
    of this statistic; `rank_of_truth` is the version that assumes nothing, and the two are
    reported together for exactly that reason. The radius is the chi-squared quantile in 2 degrees
    of freedom, `-2 ln(1 - level)`.
    """
    n_seeds = sampled_cars.shape[0]
    xy = sampled_cars[..., :2]
    centre = xy.mean(axis=0)
    delta = truth_cars[..., :2] - centre
    shape = xy - centre[None]
    # (T, n_cars, 2, 2) covariance, per entity-frame, unbiased and inflated for the mean.
    cov = np.einsum("stci,stcj->tcij", shape, shape) / (n_seeds - 1) * (1.0 + 1.0 / n_seeds)
    # A rank-deficient covariance cannot be inverted; it only happens if every seed agreed
    # exactly, which for a flow sample means the entity is pinned. Nudge by a floor of 1 uu.
    cov = cov + np.eye(2) * 1.0
    solved = np.linalg.solve(cov, delta[..., None])[..., 0]
    mahalanobis = np.einsum("tci,tci->tc", delta, solved)
    return mahalanobis <= -2.0 * np.log(1.0 - level)


def transitions(
    flag: np.ndarray, fps: int = 20, min_run: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """-> (frames where `flag` turns True, frames where it turns False), for one entity's track.

    `min_run` frames of the new value are required on both sides, which drops the flicker the
    camera model produces when a car sits on the edge of the frustum and the reconstructed
    heading jitters. The default is the old dump's 3 frames at 20 fps, 150 ms, in frames of `fps`
    (2 at the paper models' 10 Hz state rate).
    """
    if min_run is None:
        min_run = max(2, round(0.15 * fps))
    flag = np.asarray(flag, dtype=bool)
    ups, downs = [], []
    for t in range(min_run, len(flag) - min_run):
        before, after = flag[t - min_run : t], flag[t : t + min_run]
        if (~before).all() and after.all():
            ups.append(t)
        if before.all() and (~after).all():
            downs.append(t)
    return np.array(ups, dtype=int), np.array(downs, dtype=int)
