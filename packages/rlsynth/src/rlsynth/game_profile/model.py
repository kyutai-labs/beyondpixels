"""Game-behaviour profiles: what a player *tries* to do, as data rather than as code.

Three layers, all declared in `defaults.json`:

* **param_spec** -- the closed set of behaviour knobs, each with a default, an optional range,
  units and a docstring. This is the only place a behaviour number lives. Python holds the loader
  and the reads (`car.p["knob"]`); it holds no values.
* **player_profiles** -- a base behaviour + temperament + param overrides, i.e. one player.
* **game_profiles** -- a roster of player profiles, i.e. one *game* archetype.

This is deliberately NOT the `world_profile`, which is fitted from real gameplay. Behaviour
parameters are asserted design knobs: multi-minute strategy -- rotations, kickoff commitment, how
good a player is -- is not measurable from four-second clips, so it is chosen, not fitted.

A player profile declaring no params reproduces the spec defaults, which are the values the
engine once hardcoded.
"""

from __future__ import annotations

import json
import os
from itertools import pairwise
from typing import Any

DEFAULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "defaults.json")

#: The temperament traits `match.py` samples per car. A player profile may pin any subset; the
#: rest stay randomly sampled, which is what makes one profile a *distribution* over players.
TEMPERAMENT_KEYS = ("aggression", "boost_greed", "discipline")


class ProfileError(ValueError):
    """A malformed profile file, an unknown knob, or an out-of-range value.

    Always raised at load time rather than tolerated: a misspelled knob that silently did nothing
    would look exactly like a knob that had no effect, which is the worst possible failure mode
    for a config layer whose entire job is to make behaviour legible.
    """


def _clock_score_diff(car, world) -> float:
    return float(world.score[car.team] - world.score[1 - car.team])


def _clock_since_spawn(car, world) -> float:
    return float(world.match_elapsed_s - car.state.get("spawned_at_s", 0.0))


#: The clocks a schedule may be driven by. Each is `(car, world) -> float`, except `phase` which is
#: categorical and only valid with the `cases` form. Keeping this a closed registry means a typo in
#: `on` is a load-time error rather than a schedule that silently never fires.
#: Every clock takes `(car, world)` so schedules can call them uniformly; the match-wide ones
#: ignore the car, hence `_car`.
CLOCKS: dict[str, Any] = {
    "match_elapsed_s": lambda _car, world: world.match_elapsed_s,
    "since_kickoff_s": lambda _car, world: world.since_kickoff_s,
    "time_remaining": lambda _car, world: world.time_remaining,
    "phase_timer": lambda _car, world: world.phase_timer,
    "tick": lambda _car, world: float(world.tick),
    "since_spawn_s": _clock_since_spawn,
    "score_diff": _clock_score_diff,
}

CATEGORICAL_CLOCKS = {"phase": lambda _car, world: world.phase}


class Schedule:
    """A knob whose value depends on a clock instead of being constant.

    Two forms::

        {"on": "match_elapsed_s", "interp": "step", "points": [[0, 0.0], [45, 1.0]]}
        {"on": "phase", "cases": {"KICKOFF": 0.0, "*": 0.1}}

    Everything is validated and closed over at **load** time -- the clock name, the point ordering,
    the value ranges -- so evaluating one per tick is a dict lookup and a comparison. Crucially a
    schedule consumes **no randomness**, so adding one to a profile cannot shift the rng stream and
    perturb the simulation it is supposed to be steering.
    """

    def __init__(self, knob: str, raw: dict, spec: ParamSpec, where: str):
        self.knob = knob
        self.on = raw.get("on")
        if self.on is None:
            raise ProfileError(f"{where}: {knob!r} schedule needs an 'on' clock")
        self.cases = raw.get("cases")
        self.points = raw.get("points")
        self.interp = raw.get("interp", "step")
        if self.interp not in ("step", "linear"):
            raise ProfileError(
                f"{where}: {knob!r} schedule interp must be 'step' or 'linear', got {self.interp!r}"
            )

        if self.cases is not None:
            if self.on not in CATEGORICAL_CLOCKS:
                raise ProfileError(
                    f"{where}: {knob!r} uses 'cases', which needs a categorical clock "
                    f"({', '.join(CATEGORICAL_CLOCKS)}), got {self.on!r}"
                )
            if self.points is not None:
                raise ProfileError(f"{where}: {knob!r} schedule has both 'cases' and 'points'")
            for case, value in self.cases.items():
                spec.check(knob, value, f"{where} (case {case!r})")
            self._read = CATEGORICAL_CLOCKS[self.on]
            return

        if self.points is None:
            raise ProfileError(f"{where}: {knob!r} schedule needs 'points' or 'cases'")
        if self.on not in CLOCKS:
            raise ProfileError(
                f"{where}: {knob!r} unknown clock {self.on!r}; known: "
                f"{', '.join(sorted(CLOCKS) + sorted(CATEGORICAL_CLOCKS))}"
            )
        if len(self.points) < 1 or any(
            not (isinstance(p, list) and len(p) == 2) for p in self.points
        ):
            raise ProfileError(f"{where}: {knob!r} schedule points must be [clock, value] pairs")
        xs = [p[0] for p in self.points]
        if any(b < a for a, b in pairwise(xs)):
            raise ProfileError(f"{where}: {knob!r} schedule points must ascend by clock, got {xs}")
        for _, value in self.points:
            spec.check(knob, value, where)
        self._read = CLOCKS[self.on]

    def value(self, car, world):
        if self.cases is not None:
            key = self._read(car, world)
            if key in self.cases:
                return self.cases[key]
            if "*" in self.cases:
                return self.cases["*"]
            raise ProfileError(
                f"{self.knob!r} schedule on {self.on!r} has no case for {key!r} and no '*' fallback"
            )
        t = self._read(car, world)
        points = self.points
        if t <= points[0][0]:
            return points[0][1]
        if t >= points[-1][0]:
            return points[-1][1]
        i = 0
        while i + 1 < len(points) and points[i + 1][0] <= t:
            i += 1
        if self.interp == "step":
            return points[i][1]
        (x0, y0), (x1, y1) = points[i], points[i + 1]
        return y0 if x1 == x0 else y0 + (y1 - y0) * (t - x0) / (x1 - x0)


def _is_schedule(value: Any) -> bool:
    return isinstance(value, dict) and "on" in value


class ParamSpec:
    """The closed set of behaviour knobs."""

    def __init__(self, raw: dict[str, dict]):
        if not raw:
            raise ProfileError("param_spec is empty")
        self.spec: dict[str, dict] = {}
        for name, entry in raw.items():
            if not isinstance(entry, dict) or "default" not in entry:
                raise ProfileError(f"param_spec[{name!r}] needs at least a 'default'")
            self.spec[name] = entry

    def __contains__(self, name: str) -> bool:
        return name in self.spec

    def defaults(self) -> dict[str, Any]:
        return {name: entry["default"] for name, entry in self.spec.items()}

    def check(self, name: str, value: Any, where: str) -> Any:
        """Validate one declared value, returning it unchanged."""
        if name not in self.spec:
            near = [k for k in self.spec if k.startswith(name[:4])][:5]
            hint = f" Did you mean one of {near}?" if near else ""
            raise ProfileError(f"{where}: unknown parameter {name!r}.{hint}")
        entry = self.spec[name]
        if entry.get("kind") == "curve":
            if value is None:
                return value
            if (
                not isinstance(value, list)
                or len(value) < 2
                or any(not (isinstance(p, list) and len(p) == 2) for p in value)
            ):
                raise ProfileError(
                    f"{where}: {name!r} must be null or >=2 [x, y] points, got {value!r}"
                )
            xs = [p[0] for p in value]
            if any(b <= a for a, b in pairwise(xs)):
                raise ProfileError(f"{where}: {name!r} x values must strictly ascend, got {xs}")
            return value
        if isinstance(entry["default"], bool):
            if not isinstance(value, bool):
                raise ProfileError(f"{where}: {name!r} must be true/false, got {value!r}")
            return value
        if isinstance(entry["default"], list):
            if not isinstance(value, list) or len(value) != len(entry["default"]):
                raise ProfileError(
                    f"{where}: {name!r} must be a list of {len(entry['default'])} numbers, "
                    f"got {value!r}"
                )
            return value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ProfileError(f"{where}: {name!r} must be a number, got {value!r}")
        lo, hi = entry.get("range") or [None, None]
        if lo is not None and not (lo <= value <= hi):
            raise ProfileError(f"{where}: {name!r} = {value} outside range [{lo}, {hi}]")
        return value


class PlayerProfile:
    """One player's behaviour: a base behaviour, a temperament, and param overrides."""

    def __init__(self, name: str, raw: dict, spec: ParamSpec):
        self.name = name
        self.extends = raw.get("extends")
        self.base_behavior = raw.get("base_behavior")
        self.temperament = dict(raw.get("temperament") or {})
        for key in self.temperament:
            if key not in TEMPERAMENT_KEYS:
                raise ProfileError(
                    f"player_profiles[{name!r}].temperament: unknown trait {key!r}; "
                    f"known: {list(TEMPERAMENT_KEYS)}"
                )
        self.params: dict[str, Any] = {}
        for knob, value in (raw.get("params") or {}).items():
            where = f"player_profiles[{name!r}].params"
            if _is_schedule(value):
                if knob not in spec:
                    raise ProfileError(f"{where}: unknown parameter {knob!r}")
                self.params[knob] = Schedule(knob, value, spec, where)
            else:
                self.params[knob] = spec.check(knob, value, where)
        self.sample: dict[str, dict] = dict(raw.get("sample") or {})
        for knob in self.sample:
            if knob not in spec:
                raise ProfileError(f"player_profiles[{name!r}].sample: unknown parameter {knob!r}")


class GameProfile:
    """One game archetype: a roster of player-profile names."""

    def __init__(self, name: str, raw: dict):
        self.name = name
        self.roster: list[str] = list(raw.get("roster") or [])
        if not self.roster:
            raise ProfileError(f"game_profiles[{name!r}] has an empty roster")
        # The world a roster needs, when it uses an ability: an ability is a property of the world,
        # so recording it here means the pair cannot be got wrong by hand.
        self.world_profile = raw.get("world_profile")
        self.assign = raw.get("assign", "shuffle")
        if self.assign not in ("shuffle", "by_team"):
            raise ProfileError(
                f"game_profiles[{name!r}].assign must be 'shuffle' or 'by_team', "
                f"got {self.assign!r}"
            )


class ProfileBook:
    """Everything loaded: the knob spec, the player profiles, the game profiles."""

    def __init__(
        self, spec: ParamSpec, players: dict[str, PlayerProfile], games: dict[str, GameProfile]
    ):
        self.spec = spec
        self.players = players
        self.games = games
        for game in self.games.values():
            for entry in game.roster:
                if entry not in self.players:
                    raise ProfileError(
                        f"game_profiles[{game.name!r}] names unknown player profile {entry!r}; "
                        f"known: {sorted(self.players)}"
                    )

    def resolved_params(self, player_name: str) -> dict[str, Any]:
        """Spec defaults <- the `extends` chain <- this profile's own params."""
        if player_name not in self.players:
            raise ProfileError(
                f"unknown player profile {player_name!r}; known: {sorted(self.players)}"
            )
        chain, seen, cursor = [], set(), player_name
        while cursor is not None:
            if cursor in seen:
                raise ProfileError(f"player profile {player_name!r} has a cyclic 'extends' chain")
            seen.add(cursor)
            if cursor not in self.players:
                raise ProfileError(
                    f"player_profiles[{cursor!r}] referenced by 'extends' does not exist"
                )
            chain.append(self.players[cursor])
            cursor = self.players[cursor].extends
        out = self.spec.defaults()
        for profile in reversed(chain):  # base-most first, so the named profile wins
            out.update(profile.params)
        return out

    def resolved_temperament(self, player_name: str) -> dict[str, float]:
        chain, cursor = [], player_name
        while cursor is not None:
            chain.append(self.players[cursor])
            cursor = self.players[cursor].extends
        out: dict[str, float] = {}
        for profile in reversed(chain):
            out.update(profile.temperament)
        return out

    def base_behavior_of(self, player_name: str) -> str:
        """The registry behaviour (or `module:function`) this profile drives.

        Walks the `extends` chain so a profile only has to name a base if it changes one. Base
        names are looked up in the behaviour REGISTRY, never in `player_profiles`, so a profile
        called `normal` that drives the `normal` behaviour cannot recurse.
        """
        cursor = player_name
        while cursor is not None:
            profile = self.players[cursor]
            if profile.base_behavior:
                return profile.base_behavior
            cursor = profile.extends
        raise ProfileError(
            f"player profile {player_name!r} declares no base_behavior anywhere in its "
            "'extends' chain"
        )


class ResolvedParams:
    """One car's knob values, ready to read each tick.

    Split into `static` (constant for the car's life) and `scheduled` (recomputed per tick from a
    clock). With no schedules `tick()` returns the same dict object every time, so the common case
    costs one attribute lookup.
    """

    def __init__(self, static: dict[str, Any], scheduled: dict[str, Any] | None = None):
        self.static = static
        self.scheduled = scheduled or {}

    def tick(self, car, world) -> dict[str, Any]:
        if not self.scheduled:
            return self.static
        out = dict(self.static)
        for knob, schedule in self.scheduled.items():
            out[knob] = schedule.value(car, world)
        return out


class SlotSpec:
    """What `make_match` needs to build one car: behaviour, temperament override, and the player
    profile to draw per-car params from.

    Params are resolved *per car* rather than stored here, because a profile's `sample` block makes
    it a distribution: two cars sharing a profile must get independent draws.
    """

    __slots__ = ("behavior", "book", "profile_name", "temperament")

    def __init__(
        self, behavior, temperament: dict | None = None, *, book: ProfileBook, profile_name: str
    ) -> None:
        self.behavior = behavior
        self.temperament = temperament
        self.book = book
        self.profile_name = profile_name

    def resolve(self, rng) -> ResolvedParams:
        return resolve_params(self.book, self.profile_name, rng)


_BOOK: list[ProfileBook] = []


def default_book() -> ProfileBook:
    """The shipped profile book, parsed once per process."""
    if not _BOOK:
        _BOOK.append(load())
    return _BOOK[0]


def default_params() -> dict[str, Any]:
    """A fresh dict of spec defaults.

    The fallback for cars built without a profile, so every behaviour can read `car.p["knob"]`
    unconditionally and never has to guard for a missing key.
    """
    return default_book().spec.defaults()


def resolve_params(book: ProfileBook, player_name: str, rng) -> ResolvedParams:
    """Resolve one player profile into per-car params, drawing any `sample` entries.

    Draws happen only when the profile declares a `sample` block, so profiles without one consume
    no randomness.
    """
    static = book.resolved_params(player_name)
    profile = book.players[player_name]
    # Scheduled knobs come out of `static` and are evaluated per tick instead. Their spec default
    # is left in `static` as the value to fall back on, so nothing downstream sees a hole.
    scheduled = {knob: value for knob, value in static.items() if isinstance(value, Schedule)}
    for knob in scheduled:
        static[knob] = book.spec.defaults()[knob]
    if profile.sample:
        for knob in sorted(profile.sample):  # sorted: draw order must not depend on dict order
            spec = profile.sample[knob]
            dist = spec.get("dist")
            if dist == "uniform":
                value = rng.uniform(spec["lo"], spec["hi"])
            elif dist == "choice":
                value = rng.choice(spec["values"])
            else:
                raise ProfileError(
                    f"player_profiles[{player_name!r}].sample[{knob!r}]: unknown dist {dist!r}; "
                    "known: uniform, choice"
                )
            static[knob] = book.spec.check(knob, value, f"player_profiles[{player_name!r}].sample")
    return ResolvedParams(static, scheduled)


def load() -> ProfileBook:
    """Parse `defaults.json` (use `default_book()` for the cached copy)."""
    with open(DEFAULTS_PATH, encoding="utf-8") as fh:
        raw = json.load(fh)
    spec = ParamSpec(raw["param_spec"])
    players = {
        name: PlayerProfile(name, entry, spec) for name, entry in raw["player_profiles"].items()
    }
    games = {name: GameProfile(name, entry) for name, entry in raw["game_profiles"].items()}
    return ProfileBook(spec, players, games)
