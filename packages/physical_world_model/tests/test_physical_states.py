import io
import json

import pytest
import torch

from data.physical_states import (
    GROUPS,
    N_CARS,
    PhysicalStateSpec,
    canonicalize_quaternions,
    ego_slot,
    live_frame_indices,
    order_cars,
)


def make_car(player_id: int, team: int, is_local: bool, x: float = 0.0) -> dict:
    return {
        "player_id": player_id,
        "team": team,
        "is_local": is_local,
        "location": {"x": x, "y": 0.0, "z": 17.0},
        "velocity": {"x": 0.0, "y": 0.0, "z": 0.0},
        "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        "angular_velocity": {"x": 0.0, "y": 0.0, "z": 0.0},
        "boost_amount": 0.33,
        "is_on_ground": True,
        "is_supersonic": False,
        "is_demolished": False,
        "has_jumped": False,
        "has_double_jumped": False,
        "has_flip": True,
        "is_dodging": False,
        "jump_time": 0.0,
        "dodge_time": 0.0,
        "is_on_wall": False,
    }


def make_record() -> dict:
    return {
        "game": {
            "time_remaining": 298.5,
            "score_blue": 1,
            "score_orange": 2,
            "is_overtime": False,
        },
        "ball": {
            "location": {"x": 1.0, "y": 2.0, "z": 3.0},
            "velocity": {"x": 4.0, "y": 5.0, "z": 6.0},
            "rotation": {"x": 7.0, "y": 8.0, "z": 9.0, "w": 10.0},
            "angular_velocity": {"x": 11.0, "y": 12.0, "z": 13.0},
        },
        # Deliberately not ego-first, and teams interleaved, like the real data.
        "cars": [
            make_car(player_id=30, team=1, is_local=False, x=30.0),
            make_car(player_id=10, team=0, is_local=False, x=10.0),
            make_car(player_id=40, team=1, is_local=False, x=40.0),
            make_car(player_id=20, team=0, is_local=True, x=20.0),
        ],
    }


def test_dim_and_field_names():
    spec = PhysicalStateSpec()

    # 4 game scalars + 13 ball floats + 4 cars x 27 fields
    assert spec.dim == 4 + 13 + N_CARS * 27 == 125
    assert spec.dim == len(spec.field_names)
    assert len(set(spec.field_names)) == spec.dim

    assert spec.field_names[:5] == [
        "game.time_remaining",
        "game.score_blue",
        "game.score_orange",
        "game.is_overtime",
        "ball.location.x",
    ]
    # Cars are slot-major: all of car 0, then all of car 1, ...
    assert spec.field_names[17] == "cars.0.player_id"
    assert spec.field_names[17 + 27] == "cars.1.player_id"


def test_ego_slot_canonical_order():
    # Sorted by (team, player_id): 10, 20, 30, 40 -- the default record's ego is player 20.
    record = make_record()
    assert ego_slot([json.dumps(record)]) == 1
    record["cars"] = [
        make_car(player_id=30, team=1, is_local=True),
        make_car(player_id=10, team=0, is_local=False),
        make_car(player_id=40, team=1, is_local=False),
        make_car(player_id=20, team=0, is_local=False),
    ]
    assert ego_slot([json.dumps(record)]) == 2


def test_ego_slot_skips_unusable():
    bad = make_record()
    bad["ball"] = None
    assert ego_slot([json.dumps(bad), "null", json.dumps(make_record())]) == 1
    assert ego_slot(["null"]) is None


def test_exclusion_drops_exactly_those_columns():
    full = PhysicalStateSpec()
    spec = PhysicalStateSpec(["cars.player_id", "cars.is_local", "ball.rotation"])

    # 2 scalars per car, plus the ball quaternion's 4 components
    assert spec.dim == full.dim - N_CARS * 2 - 4

    assert "ball.rotation.w" not in spec.field_names
    assert "cars.0.player_id" not in spec.field_names
    assert "cars.3.is_local" not in spec.field_names
    # Same-named fields on another group survive
    assert "cars.0.rotation.w" in spec.field_names
    assert "cars.0.boost_amount" in spec.field_names

    # Order of the survivors is unchanged
    excluded = {"ball.rotation.x", "ball.rotation.y", "ball.rotation.z", "ball.rotation.w"}
    expected = [
        n
        for n in full.field_names
        if n not in excluded and not n.endswith((".player_id", ".is_local"))
    ]
    assert spec.field_names == expected


def test_entity_index_groups_partition_the_state():
    spec = PhysicalStateSpec(["cars.player_id", "cars.is_local"])
    groups = spec.entity_index_groups()

    assert [name for name, _ in groups] == ["game", "ball"] + [f"cars.{i}" for i in range(N_CARS)]
    # Every column belongs to exactly one entity, in order.
    assert [i for _, columns in groups for i in columns] == list(range(spec.dim))
    # Car slots have equal width, so one encoder can be shared across them.
    assert len({len(columns) for name, columns in groups if name.startswith("cars.")}) == 1

    by_name = dict(groups)
    assert [spec.field_names[i] for i in by_name["game"]] == [
        "game.time_remaining",
        "game.score_blue",
        "game.score_orange",
        "game.is_overtime",
    ]
    assert all(spec.field_names[i].startswith("cars.2.") for i in by_name["cars.2"])


def test_order_cars_is_team_then_player_id_and_permutation_invariant():
    cars = make_record()["cars"]
    ordered = order_cars(cars)

    assert [c["player_id"] for c in ordered] == [10, 20, 30, 40]
    assert [c["team"] for c in ordered] == [0, 0, 1, 1]

    for shift in range(N_CARS):
        rotated = cars[shift:] + cars[:shift]
        assert [c["player_id"] for c in order_cars(rotated)] == [10, 20, 30, 40]


def test_parse_shapes_dtype_and_values():
    spec = PhysicalStateSpec()
    record = make_record()
    lines = io.StringIO("\n".join(json.dumps(record) for _ in range(3)))

    states = spec.parse(lines)

    assert states.shape == (3, spec.dim)
    assert states.dtype == torch.float32

    names = spec.field_names
    row = states[0]

    # Booleans flatten to 0/1
    assert row[names.index("game.is_overtime")] == 0.0
    assert row[names.index("cars.0.is_on_ground")] == 1.0
    # The local player (pid 20) sorts to slot 1 under (team, player_id) ordering
    assert [row[names.index(f"cars.{i}.is_local")].item() for i in range(N_CARS)] == [0, 1, 0, 0]
    assert [row[names.index(f"cars.{i}.team")].item() for i in range(N_CARS)] == [0, 0, 1, 1]

    assert row[names.index("game.score_orange")] == 2.0
    assert row[names.index("ball.location.z")] == 3.0
    assert row[names.index("ball.rotation.w")] == 10.0
    # Canonical ordering is applied to the flattened values, not just to order_cars
    assert [row[names.index(f"cars.{i}.location.x")].item() for i in range(N_CARS)] == [
        10.0,
        20.0,
        30.0,
        40.0,
    ]


def test_parse_excluded_columns_still_drive_ordering():
    """team/player_id drive the canonical ordering even when excluded from the output."""
    spec = PhysicalStateSpec(["cars.player_id", "cars.team", "cars.is_local"])
    lines = io.StringIO(json.dumps(make_record()))

    states = spec.parse(lines)
    names = spec.field_names

    assert states.shape == (1, spec.dim)
    assert not any("is_local" in n for n in names)
    assert [states[0][names.index(f"cars.{i}.location.x")].item() for i in range(N_CARS)] == [
        10.0,
        20.0,
        30.0,
        40.0,
    ]


def test_parse_null_line_becomes_nan_row():
    spec = PhysicalStateSpec()
    lines = io.StringIO("\n".join([json.dumps(make_record()), "null", json.dumps(make_record())]))

    states = spec.parse(lines)

    assert states.shape == (3, spec.dim)
    assert states[1].isnan().all()
    assert states[0].isfinite().all()
    assert states[2].isfinite().all()


def test_parse_glitch_frames_become_nan_rows():
    """Rare in-game glitch frames: null groups, null cars, or no local car."""
    spec = PhysicalStateSpec()
    null_ball = dict(make_record(), ball=None)
    null_car = make_record()
    null_car["cars"][2] = None
    no_local = make_record()
    for car in no_local["cars"]:
        car["is_local"] = False
    records = (make_record(), null_ball, null_car, no_local)

    # The first record is complete, so the ego check still runs against it
    states = spec.parse(io.StringIO("\n".join(json.dumps(r) for r in records)), ego_player_id=20)

    assert states.shape == (4, spec.dim)
    assert states[0].isfinite().all()
    for i in (1, 2, 3):
        assert states[i].isnan().all()


def test_parse_checks_ego_player_id():
    spec = PhysicalStateSpec()
    lines = io.StringIO(json.dumps(make_record()))

    # The local car in the fixture is player 20
    assert spec.parse(io.StringIO(json.dumps(make_record())), ego_player_id=20).shape[0] == 1

    with pytest.raises(ValueError, match="belong to another perspective"):
        spec.parse(lines, ego_player_id=10)


def test_flag_indices():
    spec = PhysicalStateSpec()
    flags = spec.flag_indices()

    # game.is_overtime + 9 flags per car (team + 8 booleans)
    assert len(flags) == 1 + 4 * 9 == 37
    names = [spec.field_names[i] for i in flags]
    assert "game.is_overtime" in names
    assert "cars.0.team" in names
    assert "cars.3.is_on_wall" in names
    # Continuous fields and identity ints are not flags
    assert not any("boost_amount" in n or "player_id" in n or "is_local" in n for n in names)

    excluded = PhysicalStateSpec(["cars.team", "game.is_overtime"])
    assert len(excluded.flag_indices()) == 4 * 8


def test_quaternion_index_groups():
    spec = PhysicalStateSpec()
    groups = spec.quaternion_index_groups()

    assert len(groups) == 5  # ball + 4 cars
    for group in groups:
        assert len(group) == 4
        names = [spec.field_names[i] for i in group]
        assert [n.rsplit(".", 1)[1] for n in names] == ["x", "y", "z", "w"]

    # Indices shift under exclusion but the groups are still found
    excluded = PhysicalStateSpec(["ball.rotation"])
    assert len(excluded.quaternion_index_groups()) == 4


def test_canonicalize_quaternions():
    spec = PhysicalStateSpec()
    groups = spec.quaternion_index_groups()
    q = torch.tensor([0.5, 0.5, 0.5, 0.5])

    states = torch.zeros((6, spec.dim))
    for group in groups:
        states[:, group] = q
    # Flip the ball quat's sign on frames 2-3 (a sign glitch that later reverts)
    ball = groups[0]
    states[2, ball] = -q
    states[3, ball] = -q

    fixed = canonicalize_quaternions(states, groups)

    assert torch.equal(fixed[:, ball], q.expand(6, 4))
    for group in groups[1:]:
        assert torch.equal(fixed[:, group], states[:, group])
    # Non-quat columns untouched
    non_quat = [i for i in range(spec.dim) if not any(i in g for g in groups)]
    assert torch.equal(fixed[:, non_quat], states[:, non_quat])


def test_canonicalize_quaternions_nan_gap():
    spec = PhysicalStateSpec()
    groups = spec.quaternion_index_groups()
    q = torch.tensor([1.0, 0.0, 0.0, 0.0])

    states = torch.zeros((5, spec.dim))
    for group in groups:
        states[:, group] = q
    states[2] = float("nan")
    states[3, groups[0]] = -q  # sign flip right after the gap

    fixed = canonicalize_quaternions(states, groups)

    assert fixed[2].isnan().all()
    assert torch.equal(fixed[0, groups[0]], q)
    assert torch.equal(fixed[1, groups[0]], q)
    # Frames after a NaN gap keep their own consistent signs
    assert torch.equal(fixed[3, groups[0]], fixed[4, groups[0]])


def moving_states(n_frames: int, frozen: dict[slice, int] = {}, nan=()) -> torch.Tensor:  # noqa: B006
    """A state that changes every frame, but holds frame `v`'s value over each `frozen` slice."""
    states = torch.arange(n_frames, dtype=torch.float32)[:, None].repeat(1, 3)
    for span, source in frozen.items():
        states[span] = states[source]
    states[list(nan)] = float("nan")
    return states


@pytest.mark.parametrize(
    "states,min_run,live",
    [
        # A frozen run goes; the live frame it froze at stays.
        (moving_states(20, {slice(5, 15): 4}), 5, [*range(5), *range(15, 20)]),
        # A short freeze is a telemetry hiccup, not a replay.
        (moving_states(20, {slice(5, 8): 4}), 5, list(range(20))),
        (moving_states(20, {slice(5, 8): 4}), 3, [0, 1, 2, 3, 4, *range(8, 20)]),
        # Runs at the edges (frame 0 has no predecessor).
        (moving_states(20, {slice(1, 6): 0, slice(15, 20): 14}), 4, [0, *range(6, 15)]),
        # NaN frames stay and split a run: frame 10 repeats nothing, its predecessor is NaN.
        (
            moving_states(20, {slice(5, 15): 4}, nan=(8, 9)),
            3,
            [0, 1, 2, 3, 4, 8, 9, 10, *range(15, 20)],
        ),
        (torch.zeros((0, 3)), 5, []),
        (torch.zeros((1, 3)), 5, [0]),
        (torch.zeros((30, 3)), 5, [0]),  # an entirely frozen recording keeps its first frame
    ],
)
def test_live_frame_indices(states, min_run, live):
    assert live_frame_indices(states, min_run=min_run).tolist() == live


def test_live_frame_indices_on_parsed_states():
    """End to end from the JSONL: a repeated record is a frozen run."""
    spec = PhysicalStateSpec()
    moving = [json.dumps(dict(make_record(), game=dict(make_record()["game"], time_remaining=t)))
              for t in range(4)]  # fmt: skip
    replay = [json.dumps(make_record())] * 6
    states = spec.parse(io.StringIO("\n".join(moving + replay)))

    # The first replay line differs from the last moving line only in time_remaining, so the
    # frozen run is the 5 lines after it.
    assert live_frame_indices(states, min_run=4).tolist() == [0, 1, 2, 3, 4]


def test_groups_match_the_on_disk_record():
    """The schema declares exactly the keys the real .physics records carry."""
    record = make_record()

    for group, fields in GROUPS.items():
        entry = record[group][0] if group == "cars" else record[group]
        assert [name for name, _ in fields] == list(entry.keys())
        for name, components in fields:
            if components is None:
                assert not isinstance(entry[name], dict)
            else:
                assert tuple(entry[name].keys()) == components


def test_ability_schema_reads_missing_ability_fields_as_zero():
    import json

    from data.physical_states import ABILITY_CAR_FIELDS, ROCKET_LEAGUE_ABILITIES

    spec = PhysicalStateSpec(("cars.is_local",), schema="rocket_league_abilities")
    plain = PhysicalStateSpec(("cars.is_local",))
    car = {
        "player_id": 0, "team": 0, "is_local": True,
        "location": {"x": 1.0, "y": 2.0, "z": 3.0}, "velocity": {"x": 0.0, "y": 0.0, "z": 0.0},
        "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        "angular_velocity": {"x": 0.0, "y": 0.0, "z": 0.0}, "boost_amount": 0.5,
        "is_on_ground": True, "is_supersonic": False, "is_demolished": False,
        "has_jumped": False, "has_double_jumped": False, "has_flip": True, "is_dodging": False,
        "jump_time": 0.0, "dodge_time": 0.0, "is_on_wall": False,
    }  # fmt: skip
    cars = [dict(car, player_id=i, team=i // 2, is_local=i == 0) for i in range(4)]
    cars[3].update(is_using_magnet=True, magnet_time=0.25, magnet_cooldown=0.0)
    record = {
        "game": {"time_remaining": 100.0, "score_blue": 0, "score_orange": 0, "is_overtime": False},
        "ball": {"location": {"x": 0.0, "y": 0.0, "z": 93.0}, "velocity": {"x": 0.0, "y": 0.0, "z": 0.0},
                 "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
                 "angular_velocity": {"x": 0.0, "y": 0.0, "z": 0.0}},
        "cars": cars,
    }  # fmt: skip
    row = spec.parse([json.dumps(record)])[0]
    names = spec.field_names
    assert spec.dim == plain.dim + 4 * len(ABILITY_CAR_FIELDS)
    assert row[names.index("cars.3.is_using_magnet")] == 1.0
    assert row[names.index("cars.3.magnet_time")] == 0.25
    assert row[names.index("cars.0.is_hovering")] == 0.0
    # every Rocket League column reads the same value as under the plain schema
    base = plain.parse([json.dumps(record)])[0]
    torch.testing.assert_close(row[[names.index(n) for n in plain.field_names]], base)
    assert names.index("cars.3.is_using_magnet") in spec.flag_indices()
    assert ROCKET_LEAGUE_ABILITIES.is_rocket_league
