"""Figure 6 and Appendix J: does the dual-stream model know where it cannot see?

Everything here runs on a CPU from `scripts/eval_dual_stream_uncertainty.py`'s output (one
condition's directory of clip*.npz). Nothing is sampled, nothing is loaded onto a GPU, and
re-running it after changing a frustum width or a binning costs seconds.

    python scripts/figures/fig5.py --dump-dir <log_dir>/dump/blind --out-dir <log_dir>/figures

Figure 6's three panels (car visible / out of view / back in view) are `ghost_cars.png`; the
reliability diagram, ten-futures and re-entry figures are Appendix J's. The headline numbers the
paper quotes ("spread ~35x wider for hidden cars", "error / spread 0.96-1.10") are under
`headline` in `uncertainty_numbers.json`, each with its definition, because more than one
reasonable definition exists and they give different numbers (see `_headline_numbers`).

Writes, per figure, a light-surface PNG and a `_dark` twin stepped for a dark surface -- the same
data, its colours re-picked for the other background, because a single PNG cannot be legible on
both and an automatic inversion is not a palette. It also writes `uncertainty_numbers.json`, which
holds every number the accompanying document quotes, so the prose and the pictures cannot drift.

The honest framing, kept in front of the code because it is the point:

* The **control** is the ego car. If the posterior were wide everywhere, that would say the state
  flow is undertrained, not that the information is missing. The ego car's spread is what rules
  that out, and `ego_spread_uu` in the JSON is the number to check.
* **Calibration can fail.** A reliability diagram that bends away from the diagonal is a real
  result. Nothing here smooths one.
* This is **one ball-cam corpus** and the camera model is an approximation, so the claim rests on
  the ego-versus-others contrast rather than on the frustum being exactly right.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle

sys.path.insert(0, str(Path(__file__).parent))
from uncertainty_analysis import (
    FOV_DEFAULT,
    FRUSTUM_MARGINS,
    Clip,
    ball_xy,
    camera_pose,
    covered,
    load_clips,
    matched_car_positions,
    rank_of_truth,
    spread_and_error,
    transitions,
    visibility,
)

# Half-extents of the playing surface, in unreal units; the arena is 8192 x 10240 uu.
FIELD_X, FIELD_Y = 4096.0, 5120.0
GOAL_HALF_WIDTH = 893.0
CAR_LENGTH = 120.0

#: The validated three-slot categorical palette, stepped for each surface. Three, not more:
#: scatter puts every pair on screen at once, and only the first three slots clear the
#: all-pairs colour-vision gates in both modes.
THEMES = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "grid": "#d9d8d4",
        "onscreen": "#2a78d6",
        "offscreen": "#eb6834",
        "ego": "#1baf7a",
        "pitch": "#eeede9",
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#ffffff",
        "ink2": "#c3c2b7",
        "grid": "#3a3a37",
        "onscreen": "#3987e5",
        "offscreen": "#d95926",
        "ego": "#199e70",
        "pitch": "#232321",
    },
}


def use_theme(theme: dict) -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": theme["surface"],
            "axes.facecolor": theme["surface"],
            "savefig.facecolor": theme["surface"],
            "text.color": theme["ink"],
            "axes.labelcolor": theme["ink"],
            "axes.edgecolor": theme["grid"],
            "xtick.color": theme["ink2"],
            "ytick.color": theme["ink2"],
            "grid.color": theme["grid"],
            "grid.linewidth": 0.6,
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "font.size": 9,
            "axes.titlesize": 10,
            "lines.linewidth": 2.0,
            "figure.dpi": 160,
        }
    )


# --------------------------------------------------------------------------------------- drawing


def draw_pitch(ax, theme: dict, labels: bool = True) -> None:
    """The arena from above, goals left and right, the same orientation the radar panels use."""
    ax.add_patch(
        Rectangle(
            (-FIELD_Y, -FIELD_X),
            2 * FIELD_Y,
            2 * FIELD_X,
            facecolor=theme["pitch"],
            edgecolor=theme["grid"],
            linewidth=1.0,
            zorder=0,
        )
    )
    ax.add_patch(Circle((0, 0), 900, fill=False, edgecolor=theme["grid"], linewidth=0.8, zorder=1))
    ax.plot([0, 0], [-FIELD_X, FIELD_X], color=theme["grid"], linewidth=0.8, zorder=1)
    for sign in (-1, 1):
        ax.plot(
            [sign * FIELD_Y, sign * FIELD_Y],
            [-GOAL_HALF_WIDTH, GOAL_HALF_WIDTH],
            color=theme["ink2"],
            linewidth=2.5,
            solid_capstyle="butt",
            zorder=2,
        )
    ax.set_xlim(-FIELD_Y - 200, FIELD_Y + 200)
    ax.set_ylim(-FIELD_X - 200, FIELD_X + 200)
    ax.set_aspect("equal")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if labels:
        ax.set_xlabel("arena long axis (uu)")
        ax.set_ylabel("arena short axis (uu)")
    else:
        ax.set_xticks([])
        ax.set_yticks([])


def draw_frustum(ax, position: np.ndarray, forward: np.ndarray, theme: dict) -> None:
    """The reconstructed ball-cam wedge, faint, and labelled as an approximation wherever used."""
    heading = np.arctan2(forward[1], forward[0])
    half = np.radians(FOV_DEFAULT / 2)
    reach = 2.2 * FIELD_Y
    corners = [
        (position[1], position[0]),
        (
            position[1] + reach * np.sin(heading + half),
            position[0] + reach * np.cos(heading + half),
        ),
        (
            position[1] + reach * np.sin(heading - half),
            position[0] + reach * np.cos(heading - half),
        ),
    ]
    ax.add_patch(
        Polygon(corners, closed=True, facecolor=theme["ink2"], alpha=0.10, linewidth=0, zorder=1)
    )


def scatter_world(ax, x: np.ndarray, y: np.ndarray, **kwargs):
    """Arena x is the short axis and y the long one; the pitch is drawn long-axis horizontal."""
    return ax.scatter(y, x, **kwargs)


def _marker_legend(entries: list[tuple[str, str, str, int]]) -> list:
    """Legend handles from (label, colour, marker, size). Identity is never colour alone."""
    return [
        plt.Line2D(
            [], [], color=colour, marker=marker, linestyle="none", markersize=size, label=label
        )
        for label, colour, marker, size in entries
    ]


# ------------------------------------------------------------------------------------ video I/O


def read_mp4(path: Path) -> np.ndarray:
    """(T, H, W, 3) uint8, via the ffmpeg binary -- no torchcodec, so this runs on a login node."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    width, height = (int(v) for v in probe.stdout.strip().split("x"))
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)


def write_mp4(frames_dir: Path, out_path: Path, fps: int) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-framerate", str(fps),
         "-i", str(frames_dir / "f%05d.png"),
         "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
         "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart", str(out_path)],
        check=True,
    )  # fmt: skip
    return out_path


# ------------------------------------------------------------------------------------- analysis


class Analysed:
    """One clip with everything derived from it, computed once."""

    def __init__(self, clip: Clip, frustum: str = "nominal"):
        self.clip = clip
        self.truth, self.samples = matched_car_positions(clip)
        self.visible = visibility(clip, self.truth)
        self.frustum = frustum
        self.on_screen = self.visible[frustum]
        self.predicted, self.realised, self.offset = spread_and_error(self.truth, self.samples)
        self.ranks = rank_of_truth(self.truth, self.samples)
        self.covered = covered(self.truth, self.samples)
        self.sigma = self.predicted / np.sqrt(2.0)

    @property
    def gen(self) -> slice:
        return self.clip.generated

    def others(self) -> np.ndarray:
        """(n_cars,) mask selecting the non-ego cars."""
        mask = np.ones(self.truth.shape[1], dtype=bool)
        mask[self.clip.slot] = False
        return mask


def pooled(analysed: list[Analysed], attr: str, ego: bool) -> np.ndarray:
    """Stack one per-entity-frame quantity over clips, restricted to ego or to the other cars."""
    out = []
    for a in analysed:
        values = getattr(a, attr)[a.gen]
        out.append(values[:, a.clip.slot][:, None] if ego else values[:, a.others()])
    return np.concatenate([v.reshape(-1, *v.shape[2:]) for v in out])


def pooled_onscreen(analysed: list[Analysed], ego: bool) -> np.ndarray:
    out = []
    for a in analysed:
        v = a.on_screen[a.gen]
        out.append(v[:, a.clip.slot][:, None] if ego else v[:, a.others()])
    return np.concatenate([v.reshape(-1) for v in out])


def bootstrap_ci(values: np.ndarray, statistic, n: int = 400, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = [statistic(values[rng.integers(0, len(values), len(values))]) for _ in range(n)]
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


# -------------------------------------------------------------------------------------- figures


def figure_reliability(analysed: list[Analysed], theme: dict, numbers: dict):
    """Predicted spread against realised error, split on-screen / off-screen, plus rank histograms.

    Left panel: if the samples are draws from a posterior the truth is also a draw from, the
    root-mean-square distance between two draws equals the root-mean-square distance from a draw
    to the truth, so the points lie on y = x. Above the line is overconfident.

    Right panel: the rank of the truth among the ten samples, per coordinate. Uniform if
    calibrated; a U shape means the ensemble is too narrow.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    ax, ax_rank = axes

    edges = np.geomspace(3.0, 4000.0, 15)
    series = [
        ("cars off screen", theme["offscreen"], False, False),
        ("cars on screen", theme["onscreen"], False, True),
        ("ego car", theme["ego"], True, None),
    ]
    summary = {}
    for label, colour, ego, want_on in series:
        predicted = pooled(analysed, "predicted", ego)
        realised = pooled(analysed, "realised", ego)
        if want_on is not None:
            keep = pooled_onscreen(analysed, ego) == want_on
            predicted, realised = predicted[keep], realised[keep]
        if len(predicted) < 50:
            continue
        which = np.digitize(predicted, edges) - 1
        xs, ys, los, his, counts = [], [], [], [], []
        for b in range(len(edges) - 1):
            take = which == b
            if take.sum() < 25:
                continue
            xs.append(float(np.sqrt((predicted[take] ** 2).mean())))
            ys.append(float(np.sqrt((realised[take] ** 2).mean())))
            lo, hi = bootstrap_ci(realised[take], lambda v: float(np.sqrt((v**2).mean())))
            los.append(lo)
            his.append(hi)
            counts.append(int(take.sum()))
        if not xs:
            continue
        ax.fill_between(xs, los, his, color=colour, alpha=0.18, linewidth=0)
        ax.plot(xs, ys, color=colour, marker="o", markersize=5, label=label, zorder=3)
        # Direct label the last point: identity is never colour alone, and the aqua slot sits
        # under 3:1 against the light surface, where the relief rule makes a label mandatory.
        ax.annotate(
            label,
            (xs[-1], ys[-1]),
            textcoords="offset points",
            xytext=(-6, -14),
            ha="right",
            color=colour,
            fontsize=8,
            weight="bold",
            annotation_clip=False,
        )
        summary[label] = {
            "n_entity_frames": len(predicted),
            "rms_predicted_uu": float(np.sqrt((predicted**2).mean())),
            "rms_realised_uu": float(np.sqrt((realised**2).mean())),
            "ratio_realised_over_predicted": float(
                np.sqrt((realised**2).mean() / (predicted**2).mean())
            ),
            "bin_counts": counts,
        }

    span = [3.0, 4000.0]
    ax.plot(span, span, color=theme["ink2"], linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
    ax.annotate(
        "calibrated",
        (span[0] * 2.4, span[0] * 2.4),
        textcoords="offset points",
        xytext=(8, -14),
        ha="left",
        color=theme["ink2"],
        fontsize=8,
        rotation=45,
        rotation_mode="anchor",
    )
    ax.axvline(CAR_LENGTH, color=theme["grid"], linewidth=1.0, zorder=0)
    ax.annotate(
        "one car length",
        (CAR_LENGTH, span[0]),
        textcoords="offset points",
        xytext=(4, 4),
        color=theme["ink2"],
        fontsize=8,
        rotation=90,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*span)
    ax.set_ylim(*span)
    ax.set_xlabel("predicted spread, RMS between two posterior draws (uu)")
    ax.set_ylabel("realised error, RMS draw to truth (uu)")
    ax.set_title("Reliability: what the model claims against what it gets")
    ax.legend(loc="upper left")

    n_seeds = analysed[0].clip.n_seeds
    rank_series = [
        ("cars off screen", theme["offscreen"], False, False),
        ("cars on screen", theme["onscreen"], False, True),
        ("ego car", theme["ego"], True, None),
    ]
    width = 0.27
    for i, (label, colour, ego, want_on) in enumerate(rank_series):
        ranks = pooled(analysed, "ranks", ego)
        if want_on is not None:
            ranks = ranks[pooled_onscreen(analysed, ego) == want_on]
        flat = ranks.reshape(-1)
        counts = np.bincount(flat, minlength=n_seeds + 1)[: n_seeds + 1]
        fraction = counts / counts.sum()
        ax_rank.bar(
            np.arange(n_seeds + 1) + (i - 1) * width,
            fraction,
            width=width,
            color=colour,
            label=label,
            zorder=3,
        )
        summary.setdefault(label, {})["rank_histogram"] = [float(f) for f in fraction]
        summary[label]["rank_outer_bin_fraction"] = float(fraction[0] + fraction[-1])
    ax_rank.axhline(
        1.0 / (n_seeds + 1), color=theme["ink2"], linestyle=(0, (4, 3)), linewidth=1.2, zorder=4
    )
    ax_rank.annotate(
        "uniform = calibrated",
        (n_seeds, 1.0 / (n_seeds + 1)),
        textcoords="offset points",
        xytext=(0, 6),
        ha="right",
        color=theme["ink2"],
        fontsize=8,
    )
    ax_rank.set_xlabel(f"rank of the truth among {n_seeds} samples (per coordinate)")
    ax_rank.set_ylabel("fraction of entity-frames")
    ax_rank.set_title("Rank histogram: the assumption-free version")
    ax_rank.legend(loc="upper center")
    ax_rank.set_xticks(range(n_seeds + 1))

    fig.tight_layout()
    numbers["reliability"] = summary
    return fig


def figure_ten_futures(analysed: list[Analysed], theme: dict, numbers: dict, frame: int | None):
    """One observed frame, ten completions of the hidden state, each drawn on its own pitch."""
    a = max(analysed, key=lambda a: _best_futures_frame(a)[1])
    frame = _best_futures_frame(a)[0] if frame is None else frame
    clip = a.clip
    n_seeds = clip.n_seeds

    # Sized so nothing has to be squeezed: the pitch is 1.25:1, five of them across two rows is
    # 6.25 x 2 units, and a 16:9 frame two rows tall is 2.8 units wide beside them.
    fig = plt.figure(figsize=(12.8, 3.9))
    grid = fig.add_gridspec(
        2, 6, width_ratios=[2.8, 1, 1, 1, 1, 1], hspace=0.30, wspace=0.08,
        left=0.015, right=0.975, top=0.86, bottom=0.12,
    )  # fmt: skip
    ax_frame = fig.add_subplot(grid[:, 0])
    if clip.video_path is not None:
        frames = read_mp4(clip.video_path)
        ax_frame.imshow(frames[min(frame, len(frames) - 1)])
    ax_frame.set_xticks([])
    ax_frame.set_yticks([])
    ax_frame.grid(False)
    for spine in ax_frame.spines.values():
        spine.set_visible(False)
    on = a.on_screen[frame]
    n_others = len(on) - 1
    n_others_on = int(on.sum()) - int(on[clip.slot])
    ax_frame.set_title(
        f"the one frame all ten read-outs saw\n{n_others_on} of the {n_others} other cars in frame",
        color=theme["ink"],
        fontsize=9,
    )

    truth = a.truth[frame]
    ball = ball_xy(clip, clip.truth[frame])
    for s in range(n_seeds):
        ax = fig.add_subplot(grid[s // 5, 1 + s % 5])
        draw_pitch(ax, theme, labels=False)
        scatter_world(ax, ball[0:1], ball[1:2], s=14, color=theme["ink2"], zorder=3)
        for car in range(truth.shape[0]):
            is_ego = car == clip.slot
            colour = theme["ego"] if is_ego else (theme["onscreen"] if on[car] else theme["offscreen"])  # fmt: skip
            scatter_world(
                ax,
                a.samples[s, frame, car, 0:1],
                a.samples[s, frame, car, 1:2],
                s=46 if is_ego else 34,
                marker="D" if is_ego else "o",
                color=colour,
                edgecolors=theme["surface"],
                linewidths=0.8,
                zorder=5,
            )
            scatter_world(
                ax,
                truth[car, 0:1],
                truth[car, 1:2],
                s=42,
                marker="x",
                color=theme["ink"],
                linewidths=1.1,
                zorder=4,
            )
        ax.set_title(f"seed {s}", color=theme["ink2"], fontsize=8, pad=2)

    scatter = a.samples[:, frame, :, :2].std(axis=0)
    spread = np.hypot(scatter[:, 0], scatter[:, 1])
    numbers["ten_futures"] = {
        "clip": clip.name,
        "frame": int(frame),
        "seconds_into_clip": float(frame / clip.fps),
        "frustum": a.frustum,
        "on_screen": [bool(v) for v in on],
        "ego_slot": int(clip.slot),
        "per_car_spread_uu": [float(v) for v in spread],
        "ego_spread_uu": float(spread[clip.slot]),
        "offscreen_spread_uu": [
            float(spread[c]) for c in range(len(on)) if c != clip.slot and not on[c]
        ],
    }
    legend = [
        ("ground truth", theme["ink"], "x"),
        ("ego car (all ten overlap)", theme["ego"], "D"),
        ("other car, on screen", theme["onscreen"], "o"),
        ("other car, off screen", theme["offscreen"], "o"),
    ]
    handles = _marker_legend([(lab, c, m, 6) for lab, c, m in legend])
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(
        "Ten completions of the hidden state from one identical observed frame",
        y=0.97,
        color=theme["ink"],
    )
    return fig, a, frame


def _best_futures_frame(a: Analysed) -> tuple[int, float]:
    """The frame with the sharpest on/off contrast: at least one car each way, widest *ratio*.

    A ratio rather than a difference, and the ego car counted among the things that must be tight.
    A difference picks whichever frame has the single widest off-screen car even if everything
    else is loose too, which shows the reader nothing; a ratio picks the frame where the visible
    entities agree and the hidden one does not, which is the whole point of the figure.
    """
    best, score = a.clip.n_context, -np.inf
    others = a.others()
    for t in range(a.clip.n_context, a.clip.n_frames):
        on = a.on_screen[t][others]
        if not on.any() or on.all():
            continue
        spread = a.sigma[t][others]
        visible_spread = max(float(spread[on].max()), float(a.sigma[t, a.clip.slot]))
        ratio = float(spread[~on].min()) / max(visible_spread, 1.0)
        if ratio > score:
            best, score = t, ratio
    return best, score


def figure_reentry(analysed: list[Analysed], theme: dict, numbers: dict):
    """Aligned on the frame a car comes back into view: does the posterior collapse, and is it honest?"""
    fps = analysed[0].clip.fps
    # 1.5 s, not 2: the window has to fit inside the generated frames on both sides,
    # and every 0.5 s of it costs events off both ends of every clip.
    window = round(1.5 * fps)
    lags = np.arange(-window, window + 1)

    def events(kind: str) -> tuple[np.ndarray, np.ndarray]:
        """-> (spread (n_events, 2*window+1), covered (n_events, 2*window+1)) around each event."""
        spreads, covers = [], []
        for a in analysed:
            for car in np.flatnonzero(a.others()):
                flag = a.on_screen[:, car]
                ups, downs = transitions(flag, a.clip.fps)
                for t in ups if kind == "entry" else downs:
                    if t - window < a.clip.n_context or t + window >= a.clip.n_frames:
                        continue
                    spreads.append(a.sigma[t - window : t + window + 1, car])
                    covers.append(a.covered[t - window : t + window + 1, car])
        return np.array(spreads), np.array(covers)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    ax_spread, ax_cover = axes
    summary = {}
    for kind, colour, label in (
        ("entry", theme["onscreen"], "car enters the frame"),
        ("exit", theme["offscreen"], "car leaves the frame"),
    ):
        spreads, covers = events(kind)
        if len(spreads) == 0:
            summary[kind] = {"n_events": 0}
            continue
        median = np.median(spreads, axis=0)
        q1, q3 = np.percentile(spreads, [25, 75], axis=0)
        seconds = lags / fps
        ax_spread.fill_between(seconds, q1, q3, color=colour, alpha=0.18, linewidth=0)
        ax_spread.plot(seconds, median, color=colour, label=f"{label}  (n={len(spreads)})")
        # Binned to 0.25 s: per frame, 25-50 events give a binomial standard error near 0.08,
        # which is most of the range being plotted. Five frames a bin cuts that in half and the
        # curve stops being a picture of its own noise.
        bin_size = max(round(0.25 * fps), 1)
        n_bins = covers.shape[1] // bin_size
        trimmed = covers[:, : n_bins * bin_size].reshape(len(covers), n_bins, bin_size)
        rate = trimmed.mean(axis=(0, 2))
        centres = (lags[: n_bins * bin_size].reshape(n_bins, bin_size).mean(axis=1)) / fps
        ax_cover.plot(
            centres, rate, color=colour, marker="o", markersize=4,
            label=f"{label}  (n={len(covers)})",
        )  # fmt: skip
        before = slice(0, window)
        after = slice(window + 1, 2 * window + 1)
        summary[kind] = {
            "n_events": len(spreads),
            "median_spread_before_uu": float(np.median(spreads[:, before])),
            "median_spread_after_uu": float(np.median(spreads[:, after])),
            "coverage_before": float(covers[:, before].mean()),
            "coverage_after": float(covers[:, after].mean()),
        }

    for ax in axes:
        ax.axvline(0.0, color=theme["ink2"], linewidth=1.0, linestyle=(0, (2, 2)))
        ax.set_xlabel("time from the frustum crossing (s)")
    ax_spread.axhline(CAR_LENGTH, color=theme["grid"], linewidth=1.0)
    ax_spread.annotate(
        "one car length",
        (-window / fps, CAR_LENGTH),
        textcoords="offset points",
        xytext=(2, 4),
        color=theme["ink2"],
        fontsize=8,
    )
    ax_spread.set_yscale("log")
    ax_spread.set_ylabel("posterior spread, 1 sigma (uu)")
    ax_spread.set_title("The posterior blooms and collapses with the frame")
    ax_spread.legend(loc="best")
    ax_cover.axhline(0.9, color=theme["ink2"], linestyle=(0, (4, 3)), linewidth=1.2)
    ax_cover.annotate(
        "nominal 90%",
        (-window / fps, 0.9),
        textcoords="offset points",
        xytext=(2, 4),
        color=theme["ink2"],
        fontsize=8,
    )
    ax_cover.set_ylim(0, 1.02)
    ax_cover.set_ylabel("fraction of frames whose 90% region holds the truth")
    ax_cover.set_title("Coverage: is the wide posterior an honest one?")
    ax_cover.legend(loc="best")

    overall = {}
    for name, ego, want_on in (
        ("ego", True, None),
        ("others_on_screen", False, True),
        ("others_off_screen", False, False),
    ):
        flags = pooled(analysed, "covered", ego)
        if want_on is not None:
            flags = flags[pooled_onscreen(analysed, ego) == want_on]
        overall[name] = {"n": int(flags.size), "coverage": float(flags.mean())}
    summary["overall_coverage_at_nominal_90"] = overall
    numbers["reentry"] = summary
    fig.tight_layout()
    return fig


def ghost_frame(
    a: Analysed, t: int, frames: np.ndarray, theme: dict, fig, axes, focus: int | None = None
) -> None:
    """One frame of the ghost-car clip, drawn into `axes` = (video panel, pitch panel)."""
    ax_video, ax_map = axes
    ax_video.clear()
    ax_map.clear()
    clip = a.clip
    ax_video.imshow(frames[min(t, len(frames) - 1)])
    ax_video.set_xticks([])
    ax_video.set_yticks([])
    ax_video.grid(False)
    for spine in ax_video.spines.values():
        spine.set_visible(False)
    ax_video.set_title(
        f"what the model sees   t = {t / clip.fps:5.2f} s", color=theme["ink2"], fontsize=9
    )

    draw_pitch(ax_map, theme, labels=False)
    ego = a.truth[t, clip.slot]
    ball3 = clip.truth[t, [clip.field_names.index(f"ball.location.{c}") for c in "xyz"]]
    position, forward = camera_pose(ego.copy(), ball3.copy())
    draw_frustum(ax_map, position, forward, theme)
    ball = ball3[:2]
    scatter_world(ax_map, ball[0:1], ball[1:2], s=26, color=theme["ink2"], zorder=4)

    on = a.on_screen[t]
    if focus is not None:
        # Four cars and forty dots is a crowd; a ring says which one the figure is about.
        ax_map.add_patch(
            Circle(
                (a.truth[t, focus, 1], a.truth[t, focus, 0]),
                430,
                fill=False,
                edgecolor=theme["ink"],
                linewidth=1.2,
                linestyle=(0, (3, 2)),
                zorder=8,
            )
        )
    for car in range(a.truth.shape[1]):
        is_ego = car == clip.slot
        colour = theme["ego"] if is_ego else (theme["onscreen"] if on[car] else theme["offscreen"])
        cloud = a.samples[:, t, car, :2]
        scatter_world(
            ax_map,
            cloud[:, 0],
            cloud[:, 1],
            s=26,
            color=colour,
            alpha=0.55,
            edgecolors="none",
            zorder=5,
        )
        scatter_world(
            ax_map,
            a.truth[t, car, 0:1],
            a.truth[t, car, 1:2],
            s=54,
            marker="x",
            color=theme["ink"],
            linewidths=1.4,
            zorder=6,
        )
        ax_map.annotate(
            f"{a.sigma[t, car]:.0f} uu",
            (a.truth[t, car, 1], a.truth[t, car, 0]),
            textcoords="offset points",
            xytext=(7, 5),
            color=colour,
            fontsize=7.5,
            weight="bold",
            zorder=7,
        )
    ax_map.set_title(
        "posterior over where the cars are   (x = truth, cloud = 10 samples)",
        color=theme["ink2"],
        fontsize=9,
    )


def figure_ghost(
    analysed: list[Analysed],
    theme: dict,
    numbers: dict,
    out_dir: Path,
    video: bool,
    pad_s: float = 6.0,
):
    """The headline: a rollout with each car's sampled cloud, blooming off screen and collapsing on.

    Also emits a still filmstrip, because a document needs a picture and an mp4 is not one.
    """
    a, car, exit_t, entry_t = _best_ghost_episode(analysed)
    clip = a.clip
    frames = read_mp4(clip.video_path) if clip.video_path is not None else None
    if frames is None:
        raise FileNotFoundError(f"{clip.name} has no video beside it; the ghost clip needs one")

    # Each panel is the *median* frame of its phase, not the clearest one. The per-frame
    # posterior turns out to be close to bimodal -- either the car is pinned at ~100 uu or it is
    # lost at a couple of thousand -- so a "best frame" rule would let the figure say whatever
    # the author wanted. A median rule cannot, and the strip below shows the whole trace anyway.
    gone = entry_t - exit_t
    phases = [
        (max(exit_t - round(0.6 * clip.fps), clip.n_context), exit_t, "before: car on screen"),
        (exit_t, exit_t + max(round(0.35 * gone), 1), "as it leaves the frame"),
        (exit_t + max(round(0.35 * gone), 1), entry_t, "while it is gone"),
        (entry_t, min(entry_t + clip.fps, clip.n_frames), "just after it comes back"),
    ]
    picks = [(_median_frame(a.sigma[:, car], lo, hi), caption) for lo, hi, caption in phases]

    fig = plt.figure(figsize=(3.1 * len(picks), 6.0))
    grid = fig.add_gridspec(3, len(picks), height_ratios=[0.82, 1.3, 0.8], hspace=0.30)
    axes = np.array([[fig.add_subplot(grid[r, c]) for c in range(len(picks))] for r in range(2)])
    for column, (t, caption) in enumerate(picks):
        ghost_frame(a, t, frames, theme, fig, (axes[0, column], axes[1, column]), focus=car)
        axes[0, column].set_title(f"{caption}\nt = {t / clip.fps:.2f} s", fontsize=9, color=theme["ink"])  # fmt: skip
        axes[1, column].set_title("")
    axes[1, 0].set_ylabel("arena short axis (uu)")
    for column in range(len(picks)):
        axes[1, column].set_xlabel("arena long axis (uu)", fontsize=8)

    ax_strip = fig.add_subplot(grid[2, :])
    _ghost_strip(ax_strip, a, car, theme, picks, exit_t, entry_t, pad_s)

    handles = _marker_legend(
        [
            ("ground truth", theme["ink"], "x", 7),
            ("ego car, 10 samples", theme["ego"], "o", 6),
            ("other car on screen", theme["onscreen"], "o", 6),
            ("other car off screen", theme["offscreen"], "o", 6),
        ]
    )
    handles.append(
        plt.Line2D(
            [],
            [],
            color=theme["ink"],
            marker="o",
            markerfacecolor="none",
            linestyle="none",
            markersize=9,
            markeredgewidth=1.2,
            label="the car this figure follows",
        )
    )
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle(
        f"A car leaves the frame and comes back: the posterior blooms, then collapses "
        f"({clip.name}, car {car})",
        color=theme["ink"],
    )
    numbers["ghost"] = {
        "clip": clip.name,
        "car": int(car),
        "ego_slot": int(clip.slot),
        "frustum": a.frustum,
        "exit_frame": int(exit_t),
        "entry_frame": int(entry_t),
        "seconds_off_screen": float((entry_t - exit_t) / clip.fps),
        "spread_uu": {caption: float(a.sigma[t, car]) for t, caption in picks},
        "ego_spread_uu": {caption: float(a.sigma[t, clip.slot]) for t, caption in picks},
    }

    if video:
        _render_ghost_video(a, car, frames, theme, out_dir, exit_t, entry_t, pad_s)
    return fig


def _median_frame(track: np.ndarray, lo: int, hi: int) -> int:
    """The frame in [lo, hi) whose value is closest to the window's median. Never the extreme."""
    lo, hi = int(lo), max(int(hi), int(lo) + 1)
    window = track[lo:hi]
    return lo + int(np.argmin(np.abs(window - np.median(window))))


def _ghost_strip(
    ax, a: Analysed, car: int, theme: dict, picks, exit_t: int, entry_t: int, pad_s: float
) -> None:
    """The focus car's posterior width over the whole episode, with the four panels marked.

    This is the part that keeps the filmstrip honest. The trace is close to bimodal near the
    frustum boundary -- the car is either pinned or lost, with little in between -- and it
    switches a few frames either side of where the *reconstructed* camera says the boundary is,
    which is the camera model's error, not the model's.
    """
    fps = a.clip.fps
    start = max(a.clip.n_context, exit_t - round(pad_s * fps))
    stop = min(a.clip.n_frames, entry_t + round(pad_s * fps))
    t = np.arange(start, stop) / fps
    ax.plot(t, a.sigma[start:stop, car], color=theme["offscreen"], label=f"car {car}")
    ax.plot(t, a.sigma[start:stop, a.clip.slot], color=theme["ego"], label="ego car")
    off = ~a.on_screen[start:stop, car]
    ax.fill_between(
        t, 1, 1e4, where=off, color=theme["ink2"], alpha=0.10, linewidth=0, step="mid",
        label="off screen (reconstructed camera)",
    )  # fmt: skip
    for frame, _ in picks:
        ax.axvline(frame / fps, color=theme["ink2"], linewidth=0.9, linestyle=(0, (2, 2)))
    ax.axhline(CAR_LENGTH, color=theme["grid"], linewidth=1.0)
    ax.set_yscale("log")
    ax.set_ylim(20, 6000)
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("time (s)")
    ax.set_ylabel("posterior\nspread, 1 sigma (uu)", fontsize=8)
    ax.legend(loc="upper left", ncol=3, fontsize=7.5)


def _best_ghost_episode(analysed: list[Analysed]) -> tuple[Analysed, int, int, int]:
    """Pick the clearest off-screen episode: on screen, gone for a while, then back."""
    best = None
    for a in analysed:
        for car in np.flatnonzero(a.others()):
            flag = a.on_screen[:, car]
            ups, downs = transitions(flag, a.clip.fps)
            for exit_t in downs:
                after = ups[ups > exit_t]
                if len(after) == 0 or exit_t < a.clip.n_context + a.clip.fps:
                    continue
                entry_t = int(after[0])
                gone = entry_t - exit_t
                if not (1.5 * a.clip.fps <= gone <= 8 * a.clip.fps):
                    continue
                # Score against *both* visible ends, not just the one after re-entry: an
                # episode whose "before" panel is already a wash shows the reader nothing.
                bloom = float(np.median(a.sigma[exit_t:entry_t, car]))
                half = max(a.clip.fps // 2, 1)
                before = float(np.median(a.sigma[max(exit_t - half, 0) : exit_t, car]))
                after = float(
                    np.median(a.sigma[entry_t : min(entry_t + half, a.clip.n_frames), car])
                )
                settled = max(before, after)
                if settled > 800.0:
                    continue
                score = bloom / max(settled, 1.0)
                if best is None or score > best[0]:
                    best = (score, a, int(car), int(exit_t), entry_t)
    if best is None:
        raise RuntimeError("no clean off-screen episode found; widen the frustum or the duration")
    return best[1], best[2], best[3], best[4]


def _render_ghost_video(a, car, frames, theme, out_dir, exit_t, entry_t, pad_s: float) -> None:
    """The mp4 the still is a filmstrip of: `pad_s` seconds either side of the absence."""
    clip = a.clip
    pad = round(pad_s * clip.fps)
    start = max(clip.n_context, exit_t - pad)
    stop = min(clip.n_frames, entry_t + pad)
    tmp = out_dir / "_ghost_frames"
    tmp.mkdir(parents=True, exist_ok=True)
    for old in tmp.glob("*.png"):
        old.unlink()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.6))
    for i, t in enumerate(range(start, stop)):
        ghost_frame(a, t, frames, theme, fig, axes, focus=car)
        fig.tight_layout()
        fig.savefig(tmp / f"f{i:05d}.png")
    plt.close(fig)
    out = write_mp4(tmp, out_dir / "ghost_cars.mp4", clip.fps)
    for old in tmp.glob("*.png"):
        old.unlink()
    tmp.rmdir()
    print(f"-> {out}")


# ----------------------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dump-dir",
        required=True,
        help="one condition's directory of clip*.npz from eval_dual_stream_uncertainty.py",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--video-dir", default=None, help="default: <out-dir>/../videos")
    parser.add_argument("--frustum", default="nominal", choices=["narrow", "nominal", "wide"])
    parser.add_argument("--futures-frame", type=int, default=None)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument(
        "--ghost-window", type=float, default=6.0, help="seconds either side of the absence"
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_dir = Path(args.video_dir) if args.video_dir else out_dir.parent / "videos"

    clips = load_clips(args.dump_dir)
    analysed = [Analysed(c, args.frustum) for c in clips]
    print(f"{len(analysed)} clips, {analysed[0].clip.n_seeds} seeds, frustum {args.frustum!r}")

    numbers: dict = {
        "dump_dir": str(args.dump_dir),
        "frustum": args.frustum,
        "n_clips": len(analysed),
        "n_seeds": int(analysed[0].clip.n_seeds),
        "fps": int(analysed[0].clip.fps),
        "clips": [c.name for c in clips],
    }
    numbers["control_ego_vs_others"] = _control_numbers(analysed)
    numbers["headline"] = _headline_numbers(analysed)
    print(json.dumps(numbers["headline"], indent=2))

    for mode, theme in THEMES.items():
        use_theme(theme)
        suffix = "" if mode == "light" else "_dark"
        for name, build in (
            ("reliability", figure_reliability),
            ("reentry_coverage", figure_reentry),
        ):
            fig = build(analysed, theme, numbers)
            fig.savefig(out_dir / f"{name}{suffix}.png", bbox_inches="tight")
            plt.close(fig)
            print(f"-> {out_dir / f'{name}{suffix}.png'}")

        fig, _, _ = figure_ten_futures(analysed, theme, numbers, args.futures_frame)
        fig.savefig(out_dir / f"ten_futures{suffix}.png", bbox_inches="tight")
        plt.close(fig)
        print(f"-> {out_dir / f'ten_futures{suffix}.png'}")

        fig = figure_ghost(
            analysed,
            theme,
            numbers,
            video_dir,
            video=(mode == "light" and not args.no_video),
            pad_s=args.ghost_window,
        )
        fig.savefig(out_dir / f"ghost_cars{suffix}.png", bbox_inches="tight")
        plt.close(fig)
        print(f"-> {out_dir / f'ghost_cars{suffix}.png'}")

    path = out_dir / "uncertainty_numbers.json"
    path.write_text(json.dumps(numbers, indent=2, sort_keys=True) + "\n")
    print(f"-> {path}")


def _control_numbers(analysed: list[Analysed]) -> dict:
    """The ego/others contrast, which is the control the whole story rests on."""
    out = {}
    for name, ego, want_on in (
        ("ego", True, None),
        ("others_on_screen", False, True),
        ("others_off_screen", False, False),
        ("others_all", False, None),
    ):
        sigma = pooled(analysed, "sigma", ego)
        realised = pooled(analysed, "realised", ego)
        offset = pooled(analysed, "offset", ego)
        if want_on is not None:
            keep = pooled_onscreen(analysed, ego) == want_on
            sigma, realised, offset = sigma[keep], realised[keep], offset[keep]
        out[name] = {
            "n_entity_frames": int(sigma.size),
            "mean_spread_uu": float(sigma.mean()),
            "median_spread_uu": float(np.median(sigma)),
            "mean_realised_error_uu": float(realised.mean()),
            "mean_posterior_mean_error_uu": float(offset.mean()),
        }
    out["frustum_sensitivity"] = {
        name: _visibility_split(analysed, name) for name in FRUSTUM_MARGINS
    }
    out["ego_visibility"] = _ego_visibility(analysed)
    out["distance_matched"] = _distance_matched(analysed)
    return out


def _headline_numbers(analysed: list[Analysed]) -> dict:
    """The paper's two quoted numbers, under every definition that has been used for them.

    "Spread ~35x wider for hidden cars" has two parents in the old pipeline, which give different
    numbers on the same samples:

    * `seed_spread_others_over_ego` -- paper_facts 5.6, `spread_rollout.py`'s `sample_spreads`:
      per frame the ground-plane std over seeds (ddof 0, hypot of the x and y stds), averaged over
      frames, all three non-ego cars (on or off screen) against the ego car. On the 5-seed run
      that was 1285-1532 uu against 32-42 uu, the "~35x".
    * `mean_sigma_off_over_ego` / `rms_predicted_off_over_ego` -- the 10-seed dump's
      `uncertainty_numbers.json`: off-screen non-ego cars only, against the ego car; sigma is
      sqrt(unbiased total variance). There the mean ratio was 33.9x and the RMS ratio 24.8x (the
      "25x narrower" of docs/uncertainty_figures.md); the medians gave 48x.

    "Error / spread 0.96-1.10" is `ratio_realised_over_predicted` per group: RMS distance from a
    draw to the truth over RMS distance between two draws, 1.0 when calibrated.
    """

    def groups(a: Analysed) -> dict[str, np.ndarray]:
        others = a.others()[None, :] & np.ones_like(a.on_screen, dtype=bool)
        ego = np.zeros_like(others)
        ego[:, a.clip.slot] = True
        return {
            "ego": ego[a.gen],
            "others_on_screen": (others & a.on_screen)[a.gen],
            "others_off_screen": (others & ~a.on_screen)[a.gen],
            "others_all": others[a.gen],
        }

    sigma, predicted, realised = {}, {}, {}
    for name in ("ego", "others_on_screen", "others_off_screen", "others_all"):
        sigma[name] = np.concatenate([a.sigma[a.gen][groups(a)[name]] for a in analysed])
        predicted[name] = np.concatenate([a.predicted[a.gen][groups(a)[name]] for a in analysed])
        realised[name] = np.concatenate([a.realised[a.gen][groups(a)[name]] for a in analysed])

    def rms(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean(x**2)))

    # paper_facts 5.6's definition, per clip, then pooled over clips.
    seed_spread = {"ego": [], "others_all": []}
    for a in analysed:
        xy = a.samples[:, a.gen, :, :2]  # (S, T, cars, 2)
        spread = np.hypot(*xy.std(axis=0).transpose(2, 0, 1))  # (T, cars)
        seed_spread["ego"].append(float(spread[:, a.clip.slot].mean()))
        seed_spread["others_all"].append(float(spread[:, a.others()].mean()))
    ratios_per_clip = [
        o / max(e, 1e-9) for o, e in zip(seed_spread["others_all"], seed_spread["ego"])
    ]

    return {
        "seed_spread_uu_per_clip": seed_spread,
        "seed_spread_others_over_ego": float(
            np.mean(seed_spread["others_all"]) / max(np.mean(seed_spread["ego"]), 1e-9)
        ),
        "seed_spread_others_over_ego_per_clip": ratios_per_clip,
        "mean_sigma_uu": {k: float(v.mean()) for k, v in sigma.items()},
        "median_sigma_uu": {k: float(np.median(v)) for k, v in sigma.items()},
        "rms_predicted_uu": {k: rms(v) for k, v in predicted.items()},
        "mean_sigma_off_over_ego": float(sigma["others_off_screen"].mean() / sigma["ego"].mean()),
        "median_sigma_off_over_ego": float(
            np.median(sigma["others_off_screen"]) / np.median(sigma["ego"])
        ),
        "rms_predicted_off_over_ego": rms(predicted["others_off_screen"]) / rms(predicted["ego"]),
        "mean_sigma_off_over_on": float(
            sigma["others_off_screen"].mean() / sigma["others_on_screen"].mean()
        ),
        "median_sigma_off_over_on": float(
            np.median(sigma["others_off_screen"]) / np.median(sigma["others_on_screen"])
        ),
        "ratio_realised_over_predicted": {
            k: rms(realised[k]) / max(rms(predicted[k]), 1e-9) for k in predicted
        },
    }


def _ego_visibility(analysed: list[Analysed]) -> dict:
    """How often is the *ego* car in its own frame, and does its posterior care?

    It is tempting to assume the ball cam always shows the ego car, since it sits behind it. It
    does not: when the ball goes high the camera tilts up to follow it and the car leaves the
    bottom of the frame, on 40% of frames here. That makes the comparison below the interesting
    one -- if the ego posterior is as tight off screen as on, the pixels are not localising the
    ego car by *showing* it. The ball cam is rigidly tied to the ego car and the ball, so the
    viewpoint of every frame encodes where the ego car is whether or not it is in shot.
    """
    out = {}
    for frustum in FRUSTUM_MARGINS:
        on, off = [], []
        for a in analysed:
            flag = a.visible[frustum][a.gen][:, a.clip.slot]
            sigma = a.sigma[a.gen][:, a.clip.slot]
            on.append(sigma[flag])
            off.append(sigma[~flag])
        on, off = np.concatenate(on), np.concatenate(off)
        out[frustum] = {
            "fraction_of_frames_ego_on_screen": float(len(on) / (len(on) + len(off))),
            "median_ego_spread_on_screen_uu": float(np.median(on)) if len(on) else None,
            "median_ego_spread_off_screen_uu": float(np.median(off)) if len(off) else None,
        }
    return out


def _visibility_split(analysed: list[Analysed], frustum: str) -> dict:
    """The on/off contrast at one frustum width, so the reader can see it is not a boundary effect."""
    on, off = [], []
    for a in analysed:
        others = a.others()
        sigma = a.sigma[a.gen][:, others].reshape(-1)
        flag = a.visible[frustum][a.gen][:, others].reshape(-1)
        on.append(sigma[flag])
        off.append(sigma[~flag])
    on, off = np.concatenate(on), np.concatenate(off)
    return {
        "fraction_of_frames_on_screen": float(len(on) / (len(on) + len(off))),
        "median_spread_on_screen_uu": float(np.median(on)),
        "median_spread_off_screen_uu": float(np.median(off)),
        "ratio_off_over_on": float(np.median(off) / max(np.median(on), 1e-9)),
    }


def _distance_matched(analysed: list[Analysed]) -> dict:
    """Is "off screen" just "far away"? The same contrast inside bands of distance from the ego car.

    Off-screen cars are on average farther from the camera than on-screen ones, and distance alone
    could widen a posterior. Binning on distance and comparing within a bin removes that: if the
    off-screen spread stays far above the on-screen one at matched distance, visibility is doing
    the work and distance is not.
    """
    distances, sigmas, flags = [], [], []
    for a in analysed:
        others = a.others()
        ego = a.truth[a.gen][:, a.clip.slot, :2]
        rest = a.truth[a.gen][:, others, :2]
        distances.append(np.linalg.norm(rest - ego[:, None], axis=-1).reshape(-1))
        sigmas.append(a.sigma[a.gen][:, others].reshape(-1))
        flags.append(a.on_screen[a.gen][:, others].reshape(-1))
    distance = np.concatenate(distances)
    sigma = np.concatenate(sigmas)
    flag = np.concatenate(flags)
    edges = np.array([0.0, 1500.0, 3000.0, 4500.0, 6000.0, 20000.0])
    bands = []
    for lo, hi in itertools.pairwise(edges):
        take = (distance >= lo) & (distance < hi)
        on, off = sigma[take & flag], sigma[take & ~flag]
        if len(on) < 30 or len(off) < 30:
            continue
        bands.append(
            {
                "distance_from_ego_uu": [float(lo), float(hi)],
                "n_on_screen": len(on),
                "n_off_screen": len(off),
                "median_spread_on_screen_uu": float(np.median(on)),
                "median_spread_off_screen_uu": float(np.median(off)),
                "ratio_off_over_on": float(np.median(off) / max(np.median(on), 1e-9)),
            }
        )
    return {"bands": bands}


if __name__ == "__main__":
    main()
