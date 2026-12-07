from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import orjson
import torch

N_CARS = 4

XYZ = ("x", "y", "z")
XYZW = ("x", "y", "z", "w")

# The schema of a `.physics` JSONL record, in the order the values are flattened into the per-frame
# vector. `None` means a scalar, otherwise the components of a nested vector.
GROUPS: dict[str, list[tuple[str, tuple[str, ...] | None]]] = {
    "game": [
        ("time_remaining", None),
        ("score_blue", None),
        ("score_orange", None),
        ("is_overtime", None),
    ],
    "ball": [
        ("location", XYZ),
        ("velocity", XYZ),
        ("rotation", XYZW),
        ("angular_velocity", XYZ),
    ],
    "cars": [
        ("player_id", None),
        ("team", None),
        ("is_local", None),
        ("location", XYZ),
        ("velocity", XYZ),
        ("rotation", XYZW),
        ("angular_velocity", XYZ),
        ("boost_amount", None),
        ("is_on_ground", None),
        ("is_supersonic", None),
        ("is_demolished", None),
        ("has_jumped", None),
        ("has_double_jumped", None),
        ("has_flip", None),
        ("is_dodging", None),
        ("jump_time", None),
        ("dodge_time", None),
        ("is_on_wall", None),
    ],
}


# Shortest frozen run treated as a replay; below this it is a dropped frame or two. The RoLe
# runs are bimodal (<= 2 frames or >= 20), so the exact value does not matter.
MIN_REPLAY_FRAMES = 10

# Boolean-valued fields plus team: they live in {0, 1} and models treat them as flags
# (predicted with BCE, exempt from normalization) rather than as continuous values.
FLAG_FIELDS = {
    "game.is_overtime",
    "cars.team",
    "cars.is_on_ground",
    "cars.is_supersonic",
    "cars.is_demolished",
    "cars.has_jumped",
    "cars.has_double_jumped",
    "cars.has_flip",
    "cars.is_dodging",
    "cars.is_on_wall",
}


# --- State schemas --------------------------------------------------------------------------
# The constants above describe Rocket League. A StateSchema bundles them (and the RL-only rules:
# car ordering, usability, the ego slot) so another game can describe its own state record. The
# Rocket League schema reproduces the module-level behaviour exactly; every RL call site that
# does not pass a schema keeps using it.

Fields = list[tuple[str, tuple[str, ...] | None]]


@dataclass(frozen=True, eq=False)
class StateSchema:
    """How a game's per-frame state record flattens into a vector, and what the models need to
    know about it.

    groups:            group name -> its fields, in record (and column) order; the player
                       group must come last (the models put the env tokens first, then the
                       player slots, and index both in column order)
    slots:             group name -> number of slots for a list-valued group (absent = one entry)
    player_group:      the list-valued group holding one slot per player (shares an encoder)
    flag_fields:       base field names (`group.field`) of {0, 1} flags
    quaternion_field:  field name of [x, y, z, w] rotations (canonicalised along time), if any
    unit_fields:       other fields whose components form a unit vector (renormalised when a
                       generated state is projected), e.g. a yaw stored as (cos, sin)
    position_entities: entity keys (`ball`, or a player-group slot prefix) whose `location`
                       counts as a position: position RoPE, position metrics, wall projection
    rope_extent:       per-axis half-extent (x, y, z) positions are divided by before RoPE
    families:          substring -> PWM loss family, first match wins (see `family_of`)
    """

    name: str
    groups: dict[str, Fields]
    slots: dict[str, int]
    player_group: str
    flag_fields: frozenset[str]
    quaternion_field: str | None
    unit_fields: dict[str, tuple[str, ...]]
    position_entities: tuple[str, ...]
    rope_extent: tuple[float, float, float]
    families: tuple[tuple[str, str], ...]
    replays: bool = False  # records may carry goal-replay markers
    # integer-valued counters a generated state rounds (the transition model's projection)
    integer_fields: tuple[str, ...] = ()
    # `group.field` names a record may lack (read as 0): state a world only has sometimes, like
    # the RoLeSynth abilities' car fields, absent from the corpus and from every other world
    optional_fields: frozenset[str] = frozenset()

    @property
    def is_rocket_league(self) -> bool:
        """Rocket League's record rules (car ordering, ego slot, player_id routing, the arena),
        which the ability variant shares: it only adds car fields."""
        return self.name.startswith("rocket_league")

    @property
    def n_players(self) -> int:
        return self.slots[self.player_group]

    def slot_group(self, group: str) -> bool:
        return group in self.slots

    def position_entity_keys(self) -> list[str]:
        """`ball`, `cars.0`, ... - the entity keys (as in entity_index_groups) with positions."""
        keys = []
        for entity in self.position_entities:
            if entity in self.slots:
                keys += [f"{entity}.{i}" for i in range(self.slots[entity])]
            else:
                keys.append(entity)
        return keys

    def family_of(self, name: str) -> str | None:
        for needle, family in self.families:
            if needle in name:
                return family
        return None

    # record rules -------------------------------------------------------------------------
    def is_unusable(self, record: dict) -> bool:
        if self.is_rocket_league:
            return _is_unusable(record)
        if any(record.get(group) is None for group in self.groups):
            return True
        return any(
            len(record[g]) != n or any(e is None for e in record[g]) for g, n in self.slots.items()
        )

    def entries(self, record: dict, group: str) -> list[dict]:
        if group not in self.slots:
            return [record[group]]
        if self.is_rocket_league:
            return order_cars(record[group])
        return record[group]

    def ego_slot(self, physics_lines) -> int | None:
        if self.is_rocket_league:
            return ego_slot(physics_lines)
        return 0  # the ego is always player slot 0


ROCKET_LEAGUE = StateSchema(
    name="rocket_league",
    groups=GROUPS,
    slots={"cars": N_CARS},
    player_group="cars",
    flag_fields=frozenset(FLAG_FIELDS),
    quaternion_field="rotation",
    unit_fields={},
    position_entities=("ball", "cars"),
    rope_extent=(4096.0, 5120.0, 2044.0),
    families=(
        (".location.", "position"),
        (".angular_velocity.", "angular_velocity"),
        (".velocity.", "velocity"),
        (".rotation.", "orientation"),
        ("game.time_remaining", "game_clock"),
        (".boost_amount", "boost"),
    ),
    replays=True,
)

# RoLeSynth's two invented abilities (packages/rlsynth/src/rlsynth/sim/behaviors/{magnet,hover}.py)
# write their state into the car record (`car.extra`). Appended after the Rocket League car fields
# so every other column keeps its index; a record without them (the corpus, a world without the
# ability, a magnet car before its first pull) reads 0 = not using it, no cooldown.
ABILITY_CAR_FIELDS: Fields = [
    ("is_using_magnet", None),
    ("magnet_time", None),  # seconds into the current pull, 0 -> 1
    ("magnet_cooldown", None),  # seconds until the magnet can be used again
    ("is_hovering", None),
    ("hover_time", None),  # seconds into the current hover
    ("hover_cooldown", None),  # seconds until the hover can be used again
]

ROCKET_LEAGUE_ABILITIES = dataclasses.replace(
    ROCKET_LEAGUE,
    name="rocket_league_abilities",
    groups={**GROUPS, "cars": GROUPS["cars"] + ABILITY_CAR_FIELDS},
    flag_fields=frozenset(FLAG_FIELDS | {"cars.is_using_magnet", "cars.is_hovering"}),
    optional_fields=frozenset(f"cars.{name}" for name, _ in ABILITY_CAR_FIELDS),
)

_RGB = ("r", "g", "b")
VIZDOOM_V1 = StateSchema(
    name="vizdoom_v1",
    groups={
        "game": [("time", None), ("n_players", None)],
        "ego": [
            ("health", None),
            ("armor", None),
            ("ammo", None),
            ("frags", None),
            ("deaths", None),
            ("attack_ready", None),
            ("dead", None),
            ("damage_taken", None),
            *[(f"weapon_{k}", None) for k in range(1, 8)],
        ],
        "projectiles": [
            ("present", None),
            ("rocket", None),
            ("plasma", None),
            ("bfg", None),
            ("location", XYZ),
            ("velocity", XYZ),
        ],
        "items": [
            ("present", None),
            ("health", None),
            ("armor", None),
            ("ammo", None),
            ("weapon", None),
            ("powerup", None),
            ("location", XYZ),
        ],
        "players": [
            ("present", None),
            ("alive", None),
            ("just_respawned", None),
            ("location", XYZ),
            ("velocity", XYZ),
            ("yaw", ("c", "s")),
            ("color", _RGB),
        ],
    },  # fmt: skip
    slots={"players": 9, "projectiles": 12, "items": 8},
    player_group="players",
    flag_fields=frozenset(
        ["ego.attack_ready", "ego.dead", *[f"ego.weapon_{k}" for k in range(1, 8)]]
        + [f"players.{f}" for f in ("present", "alive", "just_respawned")]
        + [f"projectiles.{f}" for f in ("present", "rocket", "plasma", "bfg")]
        + [f"items.{f}" for f in ("present", "health", "armor", "ammo", "weapon", "powerup")]
    ),
    quaternion_field=None,
    unit_fields={"yaw": ("c", "s")},
    # all three carry a location; RoPE (the renderer's all-entity arm), never a wall clamp
    position_entities=("players", "projectiles", "items"),
    # Doom map units: the curated maps span at most ~+-4096 in x/y; floors within +-1024
    rope_extent=(4096.0, 4096.0, 1024.0),
    families=(
        (".location.", "position"),
        (".velocity.", "velocity"),
        (".yaw.", "orientation"),
        ("game.time", "game_clock"),
    ),
    integer_fields=(
        "game.n_players",
        "ego.health",
        "ego.armor",
        "ego.ammo",
        "ego.frags",
        "ego.deaths",
        "ego.damage_taken",
    ),  # fmt: skip
)

SCHEMAS = {s.name: s for s in (ROCKET_LEAGUE, ROCKET_LEAGUE_ABILITIES, VIZDOOM_V1)}


def get_schema(schema: "str | StateSchema | None") -> StateSchema:
    if schema is None:
        return ROCKET_LEAGUE
    if isinstance(schema, StateSchema):
        return schema
    if schema not in SCHEMAS:
        raise ValueError(f"unknown state schema {schema!r}, one of {sorted(SCHEMAS)}")
    return SCHEMAS[schema]


def _is_unusable(record: dict) -> bool:
    """Rare glitch frames: a null group ("ball": null during a reset) or a cars list that
    cannot be ego-ordered (e.g. brief spectator windows where no car is local)."""
    if any(record.get(group) is None for group in GROUPS):
        return True
    cars = record["cars"]
    if len(cars) != N_CARS or any(car is None for car in cars):
        return True
    return sum(1 for car in cars if car["is_local"]) != 1


def base_field_name(column: str) -> str:
    """`cars.2.location.x` -> `cars.location`, `game.is_overtime` -> `game.is_overtime`.

    Collapses both the car slot and the vector component, so all columns of one physical
    quantity share a name - the grouping to use when a decision must apply to a field as a
    whole (flag membership, per-field normalization choices) rather than per column.
    """
    parts = column.split(".")
    if parts[1].isdigit():  # a slot of a list-valued group (cars, players, projectiles, ...)
        return f"{parts[0]}.{parts[2]}"
    return f"{parts[0]}.{parts[1]}"


def canonicalize_quaternions(states: torch.Tensor, groups: list[list[int]]) -> torch.Tensor:
    """Flip quaternion signs along time so that dot(q_t, q_{t-1}) >= 0.

    q and -q are the same rotation and the source data flips sign on ~1.5% of consecutive
    frames, which would poison frame-to-frame deltas. NaN frames pass the sign through.
    `states` is (..., T, D).
    """
    out = states.clone()
    for group in groups:
        q = out[..., group]
        dots = (q[..., 1:, :] * q[..., :-1, :]).sum(-1)
        flips = torch.where(dots.isnan() | (dots >= 0), 1.0, -1.0)
        signs = torch.cumprod(flips, dim=-1)
        signs = torch.cat([torch.ones_like(signs[..., :1]), signs], dim=-1)
        out[..., group] = q * signs[..., None]
    return out


def pin_quaternion_hemisphere(states: torch.Tensor, quat_groups: list[list[int]]) -> torch.Tensor:
    """Flip each quaternion track so the clip's first frame has w >= 0.

    `canonicalize_quaternions` makes a track internally consistent but leaves its overall sign
    to whatever the recording started with, so across clips both signs still appear. Pinning
    the first frame picks one hemisphere and leaves the target distribution single-moded.
    Applied per clip, after slicing, so it is the clip's own first frame that decides.
    `states` is (..., T, D).
    """
    out = states.clone()
    for group in quat_groups:
        w = out[..., 0, group[3]]
        flip = (w.isfinite() & (w < 0))[..., None, None]
        out[..., group] = torch.where(flip, -out[..., group], out[..., group])
    return out


def live_frame_indices(states: torch.Tensor, min_run: int = MIN_REPLAY_FRAMES) -> torch.Tensor:
    """Indices of the frames of `states` (T, D) outside a goal replay, i.e. not in a run of at
    least `min_run` frames whose whole state vector repeats the previous frame's.

    A replay holds the state at the goal - through the replay and the kickoff countdown after it -
    while the video plays footage from other cameras, so ~24% of RoLe frames pair a stale state
    with unrelated pixels. The `GoalReplay*` anchors in `gi_metadata` mark the same intervals but
    on a clock the index does not pin to the recording, so the freeze itself is the signal.
    NaN never equals itself, so NaN frames are never frozen.
    """
    n_frames = states.shape[0]
    if n_frames == 0:
        return torch.zeros(0, dtype=torch.long)

    frozen = torch.zeros(n_frames, dtype=torch.bool)
    frozen[1:] = (states[1:] == states[:-1]).all(dim=-1)

    # +1 where a run starts, -1 one past where it ends
    padded = torch.zeros(n_frames + 2, dtype=torch.int8)
    padded[1:-1] = frozen
    edges = padded[1:] - padded[:-1]
    starts = (edges == 1).nonzero().flatten()
    ends = (edges == -1).nonzero().flatten()
    for start, end in zip(starts.tolist(), ends.tolist()):
        if end - start < min_run:
            frozen[start:end] = False

    return (~frozen).nonzero().flatten()


def order_cars(cars: list[dict]) -> list[dict]:
    """Order cars by (team, player_id) - canonical, identical across a match's perspectives.

    On disk the `cars` order is arbitrary from recording to recording, so a slot index only means
    something after this. Slots 0-1 are always team 0 and slots 2-3 team 1.
    """
    if len(cars) != N_CARS:
        raise ValueError(f"Expected {N_CARS} cars, got {len(cars)}")

    return sorted(cars, key=lambda car: (car["team"], car["player_id"]))


def ego_slot(physics_lines: Iterable[bytes | str]) -> int | None:
    """Canonical slot index of the ego (is_local) car, or None if no record is usable."""
    for line in physics_lines:
        record = orjson.loads(line)
        if record is None or _is_unusable(record):
            continue
        cars = order_cars(record["cars"])
        return next(i for i, car in enumerate(cars) if car["is_local"])
    return None


def slots_by_player(physics_lines: Iterable[bytes | str]) -> dict[int, int] | None:
    """player_id -> canonical slot index, from the first usable record; None if none is.

    Lets a match-level stream assign every perspective its ego slot without re-parsing the
    stream once per perspective (`is_local` is the only per-perspective field)."""
    for line in physics_lines:
        record = orjson.loads(line)
        if record is None or _is_unusable(record):
            continue
        return {car["player_id"]: i for i, car in enumerate(order_cars(record["cars"]))}
    return None


class PhysicalStateSpec:
    """Which physical state fields to load, and how they flatten into a per-frame vector."""

    def __init__(self, exclude: Sequence[str] = (), schema: "str | StateSchema | None" = None):
        self.schema = get_schema(schema)
        known = {
            f"{group}.{name}" for group, fields in self.schema.groups.items() for name, _ in fields
        }
        unknown = sorted(set(exclude) - known)
        if unknown:
            raise ValueError(
                f"Unknown physical state fields to exclude: {unknown}. Known: {sorted(known)}"
            )

        self.exclude = set(exclude)
        self.fields = {
            group: [field for field in fields if f"{group}.{field[0]}" not in self.exclude]
            for group, fields in self.schema.groups.items()
        }

    @property
    def field_names(self) -> list[str]:
        """Name of every column, e.g. ball.location.x or cars.0.boost_amount."""
        names = []
        for group, fields in self.fields.items():
            n = self.schema.slots.get(group)
            slots = [f"{group}.{i}" for i in range(n)] if n is not None else [group]
            for slot in slots:
                for name, components in fields:
                    if components is None:
                        names.append(f"{slot}.{name}")
                    else:
                        names.extend(f"{slot}.{name}.{c}" for c in components)
        return names

    @property
    def dim(self) -> int:
        return len(self.field_names)

    def flag_indices(self) -> list[int]:
        return [
            i
            for i, name in enumerate(self.field_names)
            if base_field_name(name) in self.schema.flag_fields
        ]

    def entity_index_groups(self) -> list[tuple[str, list[int]]]:
        """The columns of each physical entity: the game group, the ball, then one per car slot.

        Models that condition on the state as a set of per-entity tokens rather than one flat
        vector slice the per-frame vector with this. Car groups always have equal length (the
        same fields survive `exclude` in every slot), so one encoder can be shared across them.
        """
        groups: dict[str, list[int]] = {}
        for i, name in enumerate(self.field_names):
            parts = name.split(".")
            key = f"{parts[0]}.{parts[1]}" if parts[0] in self.schema.slots else parts[0]
            groups.setdefault(key, []).append(i)
        return list(groups.items())

    def quaternion_index_groups(self) -> list[list[int]]:
        """The 4-column [x, y, z, w] index group of every rotation field present."""
        names = self.field_names
        groups = []
        if self.schema.quaternion_field is None:
            return groups
        for i, name in enumerate(names):
            if name.endswith(f".{self.schema.quaternion_field}.x"):
                stem = name[: -len(".x")]
                assert names[i : i + 4] == [f"{stem}.{c}" for c in XYZW]
                groups.append(list(range(i, i + 4)))
        return groups

    def unit_vector_index_groups(self) -> list[list[int]]:
        """Every column group that must have unit norm: the quaternions, then the schema's other
        unit-vector fields (a (cos, sin) yaw). For Rocket League this is the quaternions alone."""
        groups = self.quaternion_index_groups()
        names = self.field_names
        for field, comps in self.schema.unit_fields.items():
            for i, name in enumerate(names):
                if name.endswith(f".{field}.{comps[0]}"):
                    stem = name[: -len(comps[0]) - 1]
                    assert names[i : i + len(comps)] == [f"{stem}.{c}" for c in comps]
                    groups.append(list(range(i, i + len(comps))))
        return groups

    def position_index_groups(self) -> list[list[int]]:
        """The (x, y, z) location columns of every positioned entity present, in
        `schema.position_entity_keys()` order (RL: ball, cars.0..3)."""
        names = self.field_names
        return [
            [names.index(f"{entity}.location.{c}") for c in "xyz"]
            for entity in self.schema.position_entity_keys()
            if f"{entity}.location.x" in names
        ]

    def ego_slot(self, physics_lines: Iterable[bytes | str]) -> int | None:
        return self.schema.ego_slot(physics_lines)

    def _row(self, record: dict) -> list[float]:
        row: list[float] = []
        for group, fields in self.fields.items():
            # Ordering reads is_local/team/player_id off the raw record, so it works even when those
            # fields are excluded from the output.
            entries = self.schema.entries(record, group)
            optional = self.schema.optional_fields
            for entry in entries:
                for name, components in fields:
                    if f"{group}.{name}" in optional and name not in entry:
                        row.extend([0.0] * (1 if components is None else len(components)))
                        continue
                    value = entry[name]
                    if components is None:
                        row.append(float(value))
                    else:
                        row.extend(float(value[c]) for c in components)
        return row

    def parse(self, lines: Iterable[bytes | str], ego_player_id: int | None = None) -> torch.Tensor:
        """Parse a whole `.physics.jsonl` stream into a (n_frames, dim) float32 tensor.

        Records are read as-is: no field is derived or corrected here.
        """
        return self.parse_with_replay(lines, ego_player_id)[0]

    def parse_with_replay(
        self, lines: Iterable[bytes | str], ego_player_id: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`parse` plus the (n_frames,) bool replay mask read off the records' markers:
        `is_replay` in labeled data, `"replay"` in merge-stage data. A replay frame repeats
        the last live frame; the live original itself is never marked. Null/glitch frames
        are NaN rows and not replays."""
        rows: list[list[float]] = []
        replay: list[bool] = []
        nan_row = [float("nan")] * self.dim

        for line in lines:
            record = orjson.loads(line)
            if record is None or self.schema.is_unusable(record):
                # The generator null-pads frames it had no data for; see _is_unusable for the
                # in-game glitch frames.
                rows.append(nan_row)
                replay.append(False)
                continue
            if ego_player_id is not None:
                # _is_unusable guarantees exactly one local car.
                local = next(car for car in record["cars"] if car["is_local"])
                if local["player_id"] != ego_player_id:
                    raise ValueError(
                        f"Physical states belong to another perspective: local car is "
                        f"{local['player_id']}, expected {ego_player_id}"
                    )
                ego_player_id = None  # Checking the first record is enough
            rows.append(self._row(record))
            replay.append(bool(record.get("is_replay", record.get("replay", False))))

        if not rows:
            return torch.zeros((0, self.dim), dtype=torch.float32), torch.zeros(0, dtype=torch.bool)
        return torch.tensor(rows, dtype=torch.float32), torch.tensor(replay, dtype=torch.bool)
