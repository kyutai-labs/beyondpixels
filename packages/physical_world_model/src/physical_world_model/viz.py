"""Rich GT-vs-generated visualization for the physical world model.

One panel per frame, laid out [GT half | action grid | GENERATED half]. Each half shows
every modeled state:

- Field radar: cars as yaw-oriented triangles - solid outline for even player_id, dashed for
  odd (all solid when player_id is not loaded) - blue/orange by team, numbered, with
  height-scaled size (like the ball), velocity arrows, yaw-rate arcs
  (angular_velocity.z, dot at the leading end), vertical-speed chevrons, short fading position
  trails, ball with height-scaled radius + z gauge and an orientation line, boost flame while
  the meter drains, supersonic ring, demolished X, and a soft view cone from the ego car
  toward the ball (ball cam).
- Header: [tag] time_remaining + overtime, score.
- Per-car status rows: boost bar, the 8 boolean flags as labeled dots, jump/dodge timers.
- Actions (shared by both halves - they are inputs, not predictions): one keyboard-shaped
  overlay per player (QWE / ASD cluster, Shift-Space-Ctrl below, labels inside the boxes),
  showing only keys pressed at least once in the window; other used keys flow in below.

NaN rows (glitch frames in the GT) render as a MISSING half.

Rendering needs numpy + pillow; mp4 encoding shells out to ffmpeg (libx264).
"""

from __future__ import annotations

import functools
import math
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from physical_world_model.model import FIELD_Y, GOAL_HALF_WIDTH

FIELD_X = 4096.0
FIELD_Z = 2044.0

_PANEL_BG = (14, 16, 22)
_MINIMAP_BG = (18, 20, 26)
_FIELD_FILL = (28, 32, 42)
_FIELD_LINE = (70, 78, 96)
_BALL_COLOR = (236, 238, 244)
_TEAM_COLORS = {0: (56, 135, 255), 1: (255, 146, 41)}  # Rocket League blue / orange
_LABEL_COLOR = (228, 230, 236)
_GRID_OFF = (44, 48, 60)

_FLAG_NAMES = [  # 2-char labels for the status dots
    ("is_on_ground", "gd"),
    ("is_supersonic", "ss"),
    ("is_demolished", "dm"),
    ("has_jumped", "jp"),
    ("has_double_jumped", "dj"),
    ("has_flip", "fl"),
    ("is_dodging", "dg"),
    ("is_on_wall", "wl"),
]
_KEY_SHORT = {"LShiftKey": "Sft", "LControlKey": "Ctl", "LButton": "LMB",
              "RButton": "RMB", "MButton": "MMB", "XButton1": "X1", "XButton2": "X2",
              "Space": "Spc", "Back": "Bck"}  # fmt: skip
# Keyboard-shaped action overlay: (column, row) per key, mirroring the physical layout.
# Keys without a position (mouse buttons, digits, ...) flow into extra rows below.
_KEY_POSITIONS = {
    "Q": (0, 0), "W": (1, 0), "E": (2, 0),
    "A": (0, 1), "S": (1, 1), "D": (2, 1),
    "LShiftKey": (0, 2), "Space": (1, 2), "LControlKey": (2, 2),
}  # fmt: skip
_KEY_BOX_W, _KEY_BOX_H, _KEY_GAP = 26, 16, 3
_SS = 2  # radar supersampling factor: drawn at _SS x and Lanczos-downscaled for antialiasing
_SPIN_MIN, _SPIN_MAX = 0.8, 6.0  # yaw-rate arc range in rad/s; cars cap around 5.5
_VZ_MIN, _VZ_MAX = 150.0, 2300.0  # vertical-speed chevron range in uu/s; 2300 = supersonic


@functools.lru_cache
def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=size)


class PositionIndices:
    """The Rocket-League-free stand-in for FieldIndices (any other state schema): the location
    columns of each player slot, its `alive` flag if present, and the axis extent to draw in."""

    def __init__(self, field_names: list[str], schema):
        group = schema.player_group
        self.n_players = schema.n_players
        self.extent = schema.rope_extent
        self.players = []
        for i in range(self.n_players):
            if f"{group}.{i}.location.x" not in field_names:
                continue
            alive = f"{group}.{i}.alive"
            self.players.append(
                (
                    i,
                    [field_names.index(f"{group}.{i}.location.{c}") for c in "xy"],
                    field_names.index(alive) if alive in field_names else None,
                )
            )


def field_indices_for(field_names: list[str], n_players: int, schema=None):
    """FieldIndices for a Rocket League layout, PositionIndices for any other schema."""
    if schema is None or schema.is_rocket_league:
        return FieldIndices(field_names, n_players)
    return PositionIndices(field_names, schema)


def position_radar(
    states: np.ndarray, idx: PositionIndices, size: int, ego_slot=None
) -> np.ndarray:
    """(T, size, size, 3) uint8 top-down dots of every alive player slot (ego white)."""
    out = np.full((states.shape[0], size, size, 3), _MINIMAP_BG, dtype=np.uint8)
    ex, ey = idx.extent[0], idx.extent[1]
    palette = [(56, 135, 255), (255, 146, 41), (90, 200, 90), (220, 80, 220), (0, 210, 210),
               (240, 220, 60), (230, 70, 70), (150, 150, 255), (190, 120, 60)]  # fmt: skip
    for t in range(states.shape[0]):
        im = Image.fromarray(out[t])
        draw = ImageDraw.Draw(im)
        for slot, (cx, cy), alive in idx.players:
            x, y = states[t, cx], states[t, cy]
            if not (np.isfinite(x) and np.isfinite(y)) or (
                alive is not None and states[t, alive] < 0.5
            ):
                continue
            u = (x / ex * 0.5 + 0.5) * (size - 1)
            v = (0.5 - y / ey * 0.5) * (size - 1)
            r = 3 if slot == ego_slot else 2
            col = (255, 255, 255) if slot == ego_slot else palette[slot % len(palette)]
            draw.ellipse([u - r, v - r, u + r, v + r], fill=col)
        out[t] = np.asarray(im)
    return out


class FieldIndices:
    """Column indices of everything the renderer reads, resolved once from field names."""

    def __init__(self, field_names: list[str], n_players: int):
        index = field_names.index
        self.n_players = n_players
        self.game = {
            key: index(f"game.{key}")
            for key in ("time_remaining", "score_blue", "score_orange", "is_overtime")
        }
        self.ball = {
            key: [index(f"ball.{key}.{c}") for c in components]
            for key, components in (
                ("location", "xyz"),
                ("velocity", "xyz"),
                ("rotation", "xyzw"),
                ("angular_velocity", "xyz"),
            )
        }
        self.cars = []
        for i in range(n_players):
            car: dict = {
                key: [index(f"cars.{i}.{key}.{c}") for c in components]
                for key, components in (
                    ("location", "xyz"),
                    ("velocity", "xyz"),
                    ("rotation", "xyzw"),
                    ("angular_velocity", "xyz"),
                )
            }
            for key in ("team", "boost_amount", "jump_time", "dodge_time"):
                car[key] = index(f"cars.{i}.{key}")
            for flag, _ in _FLAG_NAMES:
                car[flag] = index(f"cars.{i}.{flag}")
            self.cars.append(car)
        self.player_id = (
            [index(f"cars.{i}.player_id") for i in range(n_players)]
            if "cars.0.player_id" in field_names
            else None
        )


def vector_to_frame_state(vector: np.ndarray, idx: FieldIndices) -> dict:
    """One raw state vector -> the nested {game, ball, cars} dict the renderer consumes."""

    def vec3(cols):
        return dict(zip("xyz", vector[cols]))

    def quat(cols):
        return dict(zip("xyzw", vector[cols]))

    cars = []
    for slot, car_idx in enumerate(idx.cars):
        car = {
            "team": round(float(vector[car_idx["team"]])),
            "location": vec3(car_idx["location"]),
            "velocity": vec3(car_idx["velocity"]),
            "rotation": quat(car_idx["rotation"]),
            "angular_velocity": vec3(car_idx["angular_velocity"]),
            "boost_amount": float(vector[car_idx["boost_amount"]]),
            "jump_time": float(vector[car_idx["jump_time"]]),
            "dodge_time": float(vector[car_idx["dodge_time"]]),
        }
        for flag, _ in _FLAG_NAMES:
            car[flag] = bool(vector[car_idx[flag]] > 0.5)
        if idx.player_id is not None:
            car["player_id"] = round(float(vector[idx.player_id[slot]]))
        cars.append(car)
    return {
        "game": {key: float(vector[col]) for key, col in idx.game.items()},
        "ball": {
            "location": vec3(idx.ball["location"]),
            "velocity": vec3(idx.ball["velocity"]),
            "rotation": quat(idx.ball["rotation"]),
            "angular_velocity": vec3(idx.ball["angular_velocity"]),
        },
        "cars": cars,
    }


def used_keys(actions: torch.Tensor) -> list[int]:
    """Indices of keys pressed at least once in the window, across all players."""
    return (actions.reshape(-1, actions.shape[-1]).amax(dim=0) > 0).nonzero().flatten().tolist()


def _yaw_of(rotation: dict) -> float:
    """Heading angle in the xy plane from an xyzw quaternion (z-up)."""
    x, y, z, w = rotation["x"], rotation["y"], rotation["z"], rotation["w"]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _world_to_img(
    x: float, y: float, w: int, h: int, pad: int, sideways: bool = False
) -> tuple[float, float]:
    """Map an arena (x, y) in uu to pixel (col, row). Portrait: y is drawn upward, x
    leftward. Sideways: the same view turned 90 degrees clockwise (y rightward, x upward)."""
    fx = (FIELD_X - x) / (2 * FIELD_X)
    fy = (y + FIELD_Y) / (2 * FIELD_Y)
    if sideways:
        return pad + fy * (w - 2 * pad), pad + fx * (h - 2 * pad)
    return pad + fx * (w - 2 * pad), pad + (1 - fy) * (h - 2 * pad)


def _draw_field(draw: ImageDraw.ImageDraw, w: int, h: int, pad: int, ss: int, sideways) -> None:
    """Pitch outline, halfway line, centre circle, and the two goal mouths."""
    c0 = _world_to_img(FIELD_X, -FIELD_Y, w, h, pad, sideways)
    c1 = _world_to_img(-FIELD_X, FIELD_Y, w, h, pad, sideways)
    box = [min(c0[0], c1[0]), min(c0[1], c1[1]), max(c0[0], c1[0]), max(c0[1], c1[1])]
    draw.rectangle(box, fill=_FIELD_FILL, outline=_FIELD_LINE, width=2 * ss)
    ml = _world_to_img(-FIELD_X, 0, w, h, pad, sideways)
    mr = _world_to_img(FIELD_X, 0, w, h, pad, sideways)
    draw.line([ml, mr], fill=_FIELD_LINE, width=ss)
    cx, cy = _world_to_img(0, 0, w, h, pad, sideways)
    r = 0.10 * (box[3] - box[1] if sideways else box[2] - box[0])
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=_FIELD_LINE, width=ss)
    for team, gy in ((0, -FIELD_Y), (1, FIELD_Y)):
        gl = _world_to_img(GOAL_HALF_WIDTH, gy, w, h, pad, sideways)
        gr = _world_to_img(-GOAL_HALF_WIDTH, gy, w, h, pad, sideways)
        draw.line([gl, gr], fill=(*_TEAM_COLORS[team], 255), width=4 * ss)


def _draw_view_cone(draw, px, py, tx, ty, radius) -> None:
    """Soft fading wedge from the ego car toward the ball: the rough camera direction
    (ball cam), deliberately fuzzy because it is not the exact camera frustum."""
    angle = math.degrees(math.atan2(ty - py, tx - px))
    half = 26
    for k in range(4, 0, -1):
        rr = radius * k / 4
        draw.pieslice(
            [px - rr, py - rr, px + rr, py + rr],
            angle - half,
            angle + half,
            fill=(235, 238, 245, 26),
        )


def _dashed_polygon(draw, pts, *, fill, outline, width, dash) -> None:
    """Filled polygon whose outline is stroked in dashes; every edge starts on a dash so the
    corners stay marked."""
    draw.polygon(pts, fill=fill)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
        n = max(1, round(math.hypot(x1 - x0, y1 - y0) / (2 * dash)))
        for k in range(n):
            t0, t1 = k / n, (k + 0.5) / n
            draw.line(
                [
                    (x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0),
                    (x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1),
                ],
                fill=outline,
                width=width,
            )


def _draw_car(
    draw, px, py, yaw, r, color, *, number, odd, demolished, supersonic, boosting, ego, ss
):
    if demolished:
        w = 2 * ss
        draw.line([(px - r, py - r), (px + r, py + r)], fill=(200, 60, 60, 255), width=w)
        draw.line([(px - r, py + r), (px + r, py - r)], fill=(200, 60, 60, 255), width=w)
        return
    # Triangle pointing along yaw (screen y is flipped); odd player_id gets a dashed outline.
    c, s = math.cos(yaw), math.sin(yaw)
    to_img = lambda ax, ay: (px + c * ax - s * ay, py - (s * ax + c * ay))
    if boosting:  # flame: a hot white-yellow triangle trailing behind the car
        flame = [(-0.9 * r, 0.5 * r), (-0.9 * r, -0.5 * r), (-2.8 * r, 0.0)]
        draw.polygon(
            [to_img(*p) for p in flame], fill=(255, 252, 190, 245), outline=(255, 210, 60, 255)
        )
    pts = [to_img(*p) for p in ((1.6 * r, 0.0), (-0.9 * r, 0.85 * r), (-0.9 * r, -0.85 * r))]
    width = round(1.5 * ss) if ego else ss
    if odd:  # hollow, thin dashed edge in the team color (white for the ego)
        edge = (255, 255, 255, 255) if ego else (*color, 255)
        _dashed_polygon(draw, pts, fill=(*color, 90), outline=edge, width=width, dash=0.45 * r)
    else:
        outline = (255, 255, 255, 255) if ego else (0, 0, 0, 160)
        draw.polygon(pts, fill=(*color, 255), outline=outline, width=width)
    if supersonic:
        rr = 1.9 * r
        draw.ellipse([px - rr, py - rr, px + rr, py + rr], outline=(255, 255, 255, 190), width=ss)
    draw.text(
        (px + 1.2 * r, py + 0.4 * r), str(number), fill=(*_LABEL_COLOR, 255), font=_font(10 * ss)
    )


def radar(
    frame_state: dict,
    trail: list[dict],
    *,
    size: int,
    ego_slot: int | None = None,
    pad: int | None = None,
    sideways: bool = False,
) -> np.ndarray:
    """Field view of one frame; ``trail`` is the last few frames' state dicts (oldest first).

    ``size`` is the pixel extent of the arena's short (x) axis: the image width in portrait,
    the image height when ``sideways``. UI elements (numbers, gauges) stay upright either way.
    """
    ss = _SS
    long_side = round(size * FIELD_Y / FIELD_X)
    out_w, out_h = (long_side, size) if sideways else (size, long_side)
    w, h = out_w * ss, out_h * ss
    pad = (max(8, size // 24) if pad is None else pad) * ss
    img = Image.new("RGB", (w, h), _MINIMAP_BG)
    draw = ImageDraw.Draw(img, "RGBA")
    _draw_field(draw, w, h, pad, ss, sideways)
    vel_scale = ((h if sideways else w) - 2 * pad) / (2 * FIELD_X) * 0.45
    car_r = max(6, size // 48) * ss

    def to_screen(dx, dy):
        """World-space delta -> (rightward, upward) screen components."""
        return (dy, dx) if sideways else (-dx, dy)

    def screen_yaw(yaw):
        rx, ry = to_screen(math.cos(yaw), math.sin(yaw))
        return math.atan2(ry, rx)

    # Whether a world-CCW spin (+angular_velocity.z) turns CCW or CW on screen in this view.
    hand = 1.0 if screen_yaw(0.1) > screen_yaw(0.0) else -1.0

    def spin_arc(px, py, rr, omega_z):
        """Yaw-rate arc: sweep grows with |angular_velocity.z|, a dot marks the leading end."""
        if abs(omega_z) < _SPIN_MIN:
            return
        sweep = 40 + 110 * min(abs(omega_z) / _SPIN_MAX, 1.0)
        signed = -hand * math.copysign(sweep, omega_z)  # PIL angles increase clockwise
        start, end = (-90, -90 + signed) if signed > 0 else (-90 + signed, -90)
        draw.arc(
            [px - rr, py - rr, px + rr, py + rr], start, end, fill=(255, 255, 255, 200), width=ss
        )
        lead = math.radians(-90 + signed)
        lx, ly = px + rr * math.cos(lead), py + rr * math.sin(lead)
        d = 1.5 * ss
        draw.ellipse([lx - d, ly - d, lx + d, ly + d], fill=(255, 255, 255, 230))

    def vz_chevron(px, py, vz):
        """Up/down chevron for significant vertical speed, sized by magnitude."""
        if abs(vz) < _VZ_MIN:
            return
        hh = ss * (3 + 4 * min(abs(vz) / _VZ_MAX, 1.0))
        tip = py - hh if vz > 0 else py + hh  # screen y is down
        draw.polygon([(px - 3 * ss, py), (px + 3 * ss, py), (px, tip)], fill=(255, 255, 255, 220))

    ball = frame_state["ball"]
    bx, by, bz = ball["location"]["x"], ball["location"]["y"], ball["location"]["z"]
    pbx, pby = _world_to_img(bx, by, w, h, pad, sideways)
    if ego_slot is not None and not frame_state["cars"][ego_slot]["is_demolished"]:
        loc = frame_state["cars"][ego_slot]["location"]
        ex, ey = _world_to_img(loc["x"], loc["y"], w, h, pad, sideways)
        _draw_view_cone(draw, ex, ey, pbx, pby, 10 * car_r)

    for k, past in enumerate(trail):
        alpha = int(120 * (k + 1) / (len(trail) + 1))
        bl = past["ball"]["location"]
        tbx, tby = _world_to_img(bl["x"], bl["y"], w, h, pad, sideways)
        r2 = 2 * ss
        draw.ellipse([tbx - r2, tby - r2, tbx + r2, tby + r2], fill=(*_BALL_COLOR, alpha))
        for car in past["cars"]:
            color = _TEAM_COLORS.get(car["team"], (140, 140, 140))
            cx, cy = _world_to_img(car["location"]["x"], car["location"]["y"], w, h, pad, sideways)
            draw.ellipse([cx - r2, cy - r2, cx + r2, cy + r2], fill=(*color, alpha))

    def _arrow(px, py, vx, vy, color, width=2 * ss):
        rx, ry = to_screen(vx, vy)
        draw.line(
            [(px, py), (px + rx * vel_scale, py - ry * vel_scale)], fill=(*color, 220), width=width
        )

    _arrow(pbx, pby, ball["velocity"]["x"], ball["velocity"]["y"], _BALL_COLOR)
    z_frac = max(0.0, min(1.0, bz / FIELD_Z))
    base_r = max(4, size // 70) * ss
    r_ball = base_r * (1 + z_frac)
    draw.ellipse(
        [pbx - r_ball, pby - r_ball, pbx + r_ball, pby + r_ball],
        fill=_BALL_COLOR,
        outline=(0, 0, 0, 180),
        width=ss,
    )
    ball_yaw = screen_yaw(_yaw_of(ball["rotation"]))
    draw.line(
        [(pbx, pby), (pbx + r_ball * math.cos(ball_yaw), pby - r_ball * math.sin(ball_yaw))],
        fill=(90, 95, 110, 255),
        width=ss,
    )
    spin_arc(pbx, pby, r_ball + 2 * ss, ball["angular_velocity"]["z"])
    zbx, zb_h = pbx + base_r * 2.4, max(10, size // 12) * ss
    zb_bot = pby + zb_h / 2
    draw.line([(zbx, pby - zb_h / 2), (zbx, zb_bot)], fill=(*_FIELD_LINE, 200), width=2 * ss)
    draw.line(
        [(zbx, zb_bot), (zbx, zb_bot - z_frac * zb_h)], fill=(*_BALL_COLOR, 230), width=3 * ss
    )
    vz_chevron(zbx + 5 * ss, pby, ball["velocity"]["z"])

    prev_cars = trail[-1]["cars"] if trail else None
    for slot, car in enumerate(frame_state["cars"]):
        color = _TEAM_COLORS.get(car["team"], (140, 140, 140))
        px, py = _world_to_img(car["location"]["x"], car["location"]["y"], w, h, pad, sideways)
        r = car_r * (1 + max(0.0, min(1.0, car["location"]["z"] / FIELD_Z)))
        if not car["is_demolished"]:
            _arrow(px, py, car["velocity"]["x"], car["velocity"]["y"], color)
        # Boosting = boost meter dropped since the previous frame (boost_amount is 0-1 and
        # only ever increases on pickups). No explicit is_boosting flag exists in the dump.
        boosting = (
            prev_cars is not None
            and slot < len(prev_cars)
            and prev_cars[slot]["boost_amount"] - car["boost_amount"] > 0.01
        )
        _draw_car(
            draw, px, py, screen_yaw(_yaw_of(car["rotation"])), r, color,
            number=slot + 1, odd=car.get("player_id", 0) % 2 == 1,
            demolished=car["is_demolished"], supersonic=car["is_supersonic"],
            boosting=boosting, ego=slot == ego_slot, ss=ss,
        )  # fmt: skip
        if not car["is_demolished"]:
            spin_arc(px, py, 1.45 * r, car["angular_velocity"]["z"])
            vz_chevron(px, py - 2.4 * r, car["velocity"]["z"])
    return np.asarray(img.resize((out_w, out_h), Image.LANCZOS))


def _header(frame_state: dict, width: int, *, tag: str) -> np.ndarray:
    game = frame_state["game"]
    h = 18
    img = Image.new("RGB", (width, h), _PANEL_BG)
    draw = ImageDraw.Draw(img, "RGBA")
    t = max(0.0, game["time_remaining"])
    clock = f"{int(t // 60)}:{int(t % 60):02d}"
    ot = "  OT!" if game["is_overtime"] > 0.5 else ""
    draw.text((4, 3), f"[{tag}]  {clock}{ot}", fill=(*_LABEL_COLOR, 255))
    blue, orange = round(game["score_blue"]), round(game["score_orange"])
    draw.text((width - 70, 3), str(blue), fill=(*_TEAM_COLORS[0], 255))
    draw.text((width - 58, 3), "-", fill=(*_LABEL_COLOR, 255))
    draw.text((width - 46, 3), str(orange), fill=(*_TEAM_COLORS[1], 255))
    return np.asarray(img)


def _status_column(frame_state: dict, height: int, *, width: int = 150) -> np.ndarray:
    """Four car rows: swatch+number, boost bar, 8 flag dots with labels, timer bars."""
    img = Image.new("RGB", (width, height), _PANEL_BG)
    draw = ImageDraw.Draw(img, "RGBA")
    row_h = height // 4
    for slot, car in enumerate(frame_state["cars"]):
        y0 = slot * row_h
        color = _TEAM_COLORS.get(car["team"], (140, 140, 140))
        draw.rectangle([4, y0 + 6, 16, y0 + 18], fill=(*color, 255))
        draw.text((7, y0 + 6), str(slot + 1), fill=(0, 0, 0, 255))
        boost = max(0.0, min(1.0, car["boost_amount"]))
        bx0, bx1, by0 = 22, width - 8, y0 + 8
        draw.rectangle([bx0, by0, bx1, by0 + 7], outline=(*_GRID_OFF, 255))
        draw.rectangle([bx0, by0, bx0 + boost * (bx1 - bx0), by0 + 7], fill=(255, 200, 40, 255))
        fy = y0 + 24
        for j, (flag, label) in enumerate(_FLAG_NAMES):
            fx = 6 + j * ((width - 10) // len(_FLAG_NAMES))
            fill = (120, 230, 120, 255) if car[flag] else (*_GRID_OFF, 255)
            draw.ellipse([fx, fy, fx + 7, fy + 7], fill=fill)
            draw.text((fx - 1, fy + 9), label, fill=(*_LABEL_COLOR, 190))
        # Timers, each scaled to its engine range: jump hold caps at 0.2 s, dodges ~0.65 s.
        ty = fy + 22
        for j, (name, val, tmax) in enumerate(
            [("jump", car["jump_time"], 0.2), ("dodge", car["dodge_time"], 0.7)]
        ):
            tx0 = 6 + j * (width // 2)
            frac = max(0.0, min(1.0, val / tmax))
            draw.text((tx0, ty - 1), name[0].upper(), fill=(*_LABEL_COLOR, 190))
            draw.rectangle([tx0 + 10, ty + 1, tx0 + 58, ty + 6], outline=(*_GRID_OFF, 255))
            draw.rectangle(
                [tx0 + 10, ty + 1, tx0 + 10 + frac * 48, ty + 6], fill=(120, 180, 255, 255)
            )
    return np.asarray(img)


def _keyboard_layout(keys: list[int], key_names: list[str]) -> dict[int, tuple[int, int]]:
    """Key index -> (column, row) box position; extras flow into rows below the cluster."""
    layout = {}
    extras = []
    for key in keys:
        position = _KEY_POSITIONS.get(key_names[key])
        if position is not None:
            layout[key] = position
        else:
            extras.append(key)
    n_cluster_rows = 1 + max((row for _, row in layout.values()), default=-1)
    for j, key in enumerate(extras):
        layout[key] = (j % 3, n_cluster_rows + j // 3)
    return layout


def _action_keyboards(
    actions_frame: np.ndarray, height: int, keys: list[int], key_names: list[str]
) -> np.ndarray:
    """(P, K) multi-hot -> one keyboard-shaped overlay per player, labels inside the boxes."""
    n_players = actions_frame.shape[0]
    layout = _keyboard_layout(keys, key_names)
    n_rows = 1 + max((row for _, row in layout.values()), default=0)
    width = 8 + 3 * (_KEY_BOX_W + _KEY_GAP) + 5
    block_h = 13 + n_rows * (_KEY_BOX_H + _KEY_GAP)

    img = Image.new("RGB", (width, height), _PANEL_BG)
    draw = ImageDraw.Draw(img, "RGBA")
    for p in range(n_players):
        color = _TEAM_COLORS[0] if p < 2 else _TEAM_COLORS[1]
        y0 = 2 + p * max(block_h + 6, (height - 4) // n_players)
        draw.text((6, y0), str(p + 1), fill=(*color, 255))
        for key, (col, row) in layout.items():
            x = 8 + col * (_KEY_BOX_W + _KEY_GAP)
            y = y0 + 13 + row * (_KEY_BOX_H + _KEY_GAP)
            name = key_names[key]
            label = _KEY_SHORT.get(name, name[:3])
            if actions_frame[p, key] > 0.5:
                draw.rectangle([x, y, x + _KEY_BOX_W, y + _KEY_BOX_H], fill=(*color, 255))
                label_fill = (0, 0, 0, 255)
            else:
                draw.rectangle(
                    [x, y, x + _KEY_BOX_W, y + _KEY_BOX_H],
                    fill=(*_GRID_OFF, 120),
                    outline=(*_GRID_OFF, 255),
                )
                label_fill = (*_LABEL_COLOR, 180)
            draw.text((x + _KEY_BOX_W / 2 - 3 * len(label), y + 3), label, fill=label_fill)
    return np.asarray(img)


def _half_panel(
    vector: np.ndarray,
    trail_vecs: list[np.ndarray],
    idx: FieldIndices,
    *,
    tag: str,
    size: int,
    ego_slot: int | None = None,
) -> np.ndarray:
    """Header over [radar | status column] for one raw state vector."""
    state = vector_to_frame_state(vector, idx)
    trail = [vector_to_frame_state(v, idx) for v in trail_vecs]
    radar_img = radar(state, trail, size=size, ego_slot=ego_slot)
    status = _status_column(state, radar_img.shape[0])
    body = np.concatenate([radar_img, status], axis=1)
    header = _header(state, body.shape[1], tag=tag)
    return np.concatenate([header, body], axis=0)


def _missing_half(width: int, height: int, tag: str) -> np.ndarray:
    img = Image.new("RGB", (width, height), _PANEL_BG)
    draw = ImageDraw.Draw(img)
    draw.text((width // 2 - 30, height // 2), f"{tag}: MISSING", fill=_LABEL_COLOR)
    return np.asarray(img)


def render_frames(
    gt: torch.Tensor,  # (T, D) raw states, NaN rows allowed
    generated: torch.Tensor,  # (T, D) raw states
    actions: torch.Tensor,  # (T, P, K) multi-hot
    key_names: list[str],
    field_names: list[str],
    n_context: int,
    size: int = 300,
    trail_frames: int = 5,
    ego_slot: int | None = None,
) -> np.ndarray:
    """-> (T, H, W, 3) uint8 RGB frames, even H and W (libx264-friendly)."""
    idx = FieldIndices(field_names, actions.shape[1])
    keys = used_keys(actions)
    gt_np = gt.float().cpu().numpy().astype(np.float64)
    gen_np = generated.float().cpu().numpy().astype(np.float64)
    actions_np = actions.cpu().numpy().astype(np.float64)
    gutter = 8

    # States are parsed from the lowest-player_id perspective, so its local (ego) car is the
    # slot with the smallest player_id. Without player_id columns the ego is unknown.
    if ego_slot is None and idx.player_id is not None:
        valid = [v for v in gt_np if not np.isnan(v).any()]
        if valid:
            ego_slot = int(np.argmin(valid[0][idx.player_id]))

    frames = []
    for t in range(len(gt_np)):
        lo = max(0, t - trail_frames)
        gt_trail = [v for v in gt_np[lo:t] if not np.isnan(v).any()]
        gen_trail = [v for v in gen_np[lo:t] if not np.isnan(v).any()]

        ref = _half_panel(
            gt_np[t] if not np.isnan(gt_np[t]).any() else np.zeros_like(gt_np[t]),
            gt_trail,
            idx,
            tag="GT",
            size=size,
            ego_slot=ego_slot,
        )
        h, w = ref.shape[:2]
        gt_half = ref if not np.isnan(gt_np[t]).any() else _missing_half(w, h, "GT")
        gen_tag = "GENERATED" if t >= n_context else "CONTEXT"
        gen_half = (
            _half_panel(gen_np[t], gen_trail, idx, tag=gen_tag, size=size, ego_slot=ego_slot)
            if not np.isnan(gen_np[t]).any()
            else _missing_half(w, h, gen_tag)
        )
        grid = _action_keyboards(actions_np[t], h, keys, key_names)
        gut = np.full((h, gutter, 3), _PANEL_BG, np.uint8)
        frames.append(np.concatenate([gt_half, gut, grid, gut, gen_half], axis=1))

    video = np.stack(frames)
    return video[:, : video.shape[1] - video.shape[1] % 2, : video.shape[2] - video.shape[2] % 2]


def encode_mp4(frames: np.ndarray, path: str | Path, fps: int) -> Path:
    """Encode (T, H, W, 3) uint8 RGB frames with ffmpeg/libx264 (raises if ffmpeg is missing)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = np.ascontiguousarray(frames, dtype=np.uint8)
    _, height, width, _ = frames.shape
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(path),
    ]  # fmt: skip
    subprocess.run(command, input=frames.tobytes(), check=True)
    return path
