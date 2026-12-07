"""What a game-state frame *is*: fields, plausible ranges, and the cross-field invariants a range
check cannot express. `sim/run.py` validates generated frames against `SOCCAR` before writing them.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any


@dataclass(frozen=True)
class Field:
    """One leaf value in a game-state frame."""

    kind: str  # scalar | vec3 | quat | bool | int
    lo: float | None = None  # inclusive plausible bound, per component for vec3
    hi: float | None = None

    def check(self, value: Any, path: str, errs: list[str]) -> None:
        if self.kind == "bool":
            if not isinstance(value, bool) and value not in (0, 1):
                errs.append(f"{path}: expected bool, got {value!r}")
            return
        if self.kind == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                errs.append(f"{path}: expected int, got {value!r}")
            return
        if self.kind == "scalar":
            self._num(value, path, errs)
            return
        if self.kind in ("vec3", "quat"):
            keys = ("x", "y", "z") if self.kind == "vec3" else ("x", "y", "z", "w")
            if not isinstance(value, dict):
                errs.append(f"{path}: expected object with {keys}, got {type(value).__name__}")
                return
            for k in keys:
                if k not in value:
                    errs.append(f"{path}.{k}: missing")
                else:
                    self._num(value[k], f"{path}.{k}", errs)
            if self.kind == "quat" and not errs:
                n = math.sqrt(sum(float(value[k]) ** 2 for k in keys))
                if not (0.9 < n < 1.1):
                    errs.append(f"{path}: quaternion norm {n:.4f} is not ~1")
            return
        errs.append(f"{path}: unknown field kind {self.kind!r}")

    def _num(self, v: Any, path: str, errs: list[str]) -> None:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            errs.append(f"{path}: expected number, got {v!r}")
            return
        f = float(v)
        if not math.isfinite(f):
            errs.append(f"{path}: {f} is not finite")
            return
        if self.lo is not None and f < self.lo:
            errs.append(f"{path}: {f:g} below plausible minimum {self.lo:g}")
        if self.hi is not None and f > self.hi:
            errs.append(f"{path}: {f:g} above plausible maximum {self.hi:g}")


@dataclass(frozen=True)
class Schema:
    """A complete description of one frame's shape. Any roster size is accepted, and car fields
    beyond `car` (a behaviour's `car.extra`, e.g. `is_using_magnet`) pass through."""

    game: dict[str, Field]
    ball: dict[str, Field]
    car: dict[str, Field]
    dt: float = 0.05
    # Cross-field rules that a single Field cannot express (flag causality, roster stability...).
    invariants: Sequence[Callable[[dict], Iterable[str]]] = dc_field(default_factory=tuple)

    # -- validation ---------------------------------------------------------

    def validate_frame(self, frame: Any, where: str = "frame") -> list[str]:
        """Return a list of human-readable problems; empty means the frame conforms."""
        errs: list[str] = []
        if not isinstance(frame, dict):
            return [f"{where}: expected a JSON object, got {type(frame).__name__}"]

        for section, fields in (("game", self.game), ("ball", self.ball)):
            sub = frame.get(section)
            if not isinstance(sub, dict):
                errs.append(f"{where}.{section}: missing or not an object")
                continue
            for key, spec in fields.items():
                if key not in sub:
                    errs.append(f"{where}.{section}.{key}: missing")
                else:
                    spec.check(sub[key], f"{where}.{section}.{key}", errs)

        cars = frame.get("cars")
        if not isinstance(cars, list):
            errs.append(f"{where}.cars: missing or not a list")
            return errs
        for i, c in enumerate(cars):
            if not isinstance(c, dict):
                errs.append(f"{where}.cars[{i}]: not an object")
                continue
            for key, spec in self.car.items():
                if key not in c:
                    errs.append(f"{where}.cars[{i}].{key}: missing")
                else:
                    spec.check(c[key], f"{where}.cars[{i}].{key}", errs)

        for inv in self.invariants:
            errs.extend(inv(frame))
        return errs


# ---- invariants that span fields -------------------------------------------


def _flag_causality(frame: dict) -> list[str]:
    """Flag combinations the real data never produces. Getting these wrong is the difference
    between 'physically in range' and 'actually looks like a game' -- see OBSERVATIONS.md #10."""
    errs = []
    for i, c in enumerate(frame.get("cars", [])):
        if not isinstance(c, dict):
            continue
        p = f"cars[{i}]"
        if not c.get("has_jumped", False):
            if c.get("jump_time", 0.0):
                errs.append(f"{p}: jump_time>0 while has_jumped is false")
            if c.get("has_double_jumped", False):
                errs.append(f"{p}: has_double_jumped while has_jumped is false")
        if c.get("is_dodging", False) and not c.get("has_jumped", False):
            errs.append(f"{p}: is_dodging while has_jumped is false")
        if c.get("is_on_ground", False) and c.get("is_on_wall", False):
            errs.append(f"{p}: is_on_ground and is_on_wall simultaneously")
        # attacker_player_id set on a live car is NOT an error: it is sticky (OBSERVATIONS.md #2).
    return errs


def _one_local_car(frame: dict) -> list[str]:
    cars = frame.get("cars", [])
    n = sum(1 for c in cars if isinstance(c, dict) and c.get("is_local"))
    return [] if n == 1 else [f"expected exactly one is_local car, found {n}"]


# ---- the Rocket League soccar schema ---------------------------------------


def _soccar() -> Schema:
    vec = ("vec3", -20000, 20000)  # uu
    vel = ("vec3", -100000, 100000)  # uu/s; ball speed caps near 6000 in real play
    quat = ("quat", -1.001, 1.001)
    ang = ("vec3", -1000, 1000)  # rad/s
    flag = ("bool",)
    game = {
        "time_remaining": Field("scalar", 0.0, 3600.0),  # freezes during the goal replay
        "score_blue": Field("int"),
        "score_orange": Field("int"),
        "is_overtime": Field(*flag),
    }
    ball = {
        "location": Field(*vec),
        "velocity": Field(*vel),
        "rotation": Field(*quat),
        "angular_velocity": Field(*ang),
    }
    car = {
        "player_id": Field("int"),
        "team": Field("int", 0, 1),  # 0 blue, 1 orange
        "is_local": Field(*flag),  # exactly one per frame (an invariant)
        "location": Field(*vec),
        "velocity": Field(*vel),
        "rotation": Field(*quat),
        "angular_velocity": Field(*ang),
        "boost_amount": Field("scalar", 0.0, 1.0),  # a fraction, not 0-100
        "is_on_ground": Field(*flag),
        "is_supersonic": Field(*flag),
        "is_demolished": Field(*flag),
        "has_jumped": Field(*flag),
        "has_double_jumped": Field(*flag),
        "has_flip": Field(*flag),
        "is_dodging": Field(*flag),
        "jump_time": Field("scalar", 0.0, 60.0),
        "dodge_time": Field("scalar", 0.0, 60.0),
        "max_dodge_time": Field("scalar", 0.0, 60.0),  # constant 1.25
        "is_on_wall": Field(*flag),
        "attacker_player_id": Field("int"),  # sticky: the last demolisher (OBSERVATIONS.md #2)
    }
    return Schema(game, ball, car, invariants=(_flag_causality, _one_local_car))


SOCCAR = _soccar()
