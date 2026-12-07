"""The merged physics contract: each car from its owning client, death-cam spans recovered
from the live clients, whole-match freezes repeating the last live frame as flagged replays,
glitch frames filled, and per-recording renders differing only in `is_local`."""

import json

from build_physics_dataset import merge_match, render_for_player, stale_mask

from data.physical_states import PhysicalStateSpec, ego_slot, live_frame_indices

PIDS = [11, 12, 13, 14]
FRAMES = 60
DEATH_CAM = range(20, 36)  # client 12's whole export freezes (16 frames >= MIN_REPLAY_FRAMES)
REPLAY = range(40, 52)  # every client freezes: a goal replay


def make_client_records(pid: int) -> list[dict | None]:
    """Client `pid`'s recording: it sees its OWN car exactly (x = 1000*pid + frame) and every
    other car lagged 2 frames behind; frame 5 is a glitch for client 11 only."""

    def car(owner: int, frame: int) -> dict:
        seen_at = frame if owner == pid else max(frame - 2, 0)
        x = 1000.0 * owner + seen_at
        return {"player_id": owner, "team": 0 if owner in (11, 12) else 1, "is_local": owner == pid,
                "location": {"x": x, "y": 0.0, "z": 17.0}, "velocity": {"x": 20.0, "y": 0.0, "z": 0.0},
                "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
                "angular_velocity": {"x": 0.0, "y": 0.0, "z": 0.0}, "boost_amount": 0.3,
                "is_on_ground": True, "is_supersonic": False, "is_demolished": False,
                "has_jumped": False, "has_double_jumped": False, "has_flip": True,
                "is_dodging": False, "jump_time": 0.0, "dodge_time": 0.0, "max_dodge_time": 1.25,
                "is_on_wall": False, "attacker_player_id": -1}  # fmt: skip

    records: list[dict | None] = []
    for frame in range(FRAMES):
        if pid == 11 and frame == 5:
            records.append(None)  # glitch line
            continue
        source = frame
        if pid == 12 and frame in DEATH_CAM:
            source = DEATH_CAM.start  # own death cam: the whole export freezes
        if frame in REPLAY:
            source = REPLAY.start  # goal replay: every client freezes
        records.append(
            {
                "game": {
                    "time_remaining": 300.0 - source,
                    "score_blue": 0,
                    "score_orange": 0,
                    "is_overtime": False,
                },
                "ball": {
                    "location": {"x": float(source), "y": 0.0, "z": 100.0},
                    "velocity": {"x": 1.0, "y": 0.0, "z": 0.0},
                    "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
                    "angular_velocity": {"x": 0.0, "y": 0.0, "z": 0.0},
                },
                "cars": [car(owner, source) for owner in PIDS],
            }
        )
    return records


def test_merge_sources_cars_from_owners_and_flags_replays():
    records, counts = merge_match({pid: make_client_records(pid) for pid in PIDS})
    assert counts["frames"] == FRAMES
    assert counts["replay"] == len(REPLAY) - 1  # the run's first frame is the live original
    assert counts["invalid"] == 0

    for r in records:
        if r is None or r.get("replay"):
            continue
        frame = int(300.0 - r["game"]["time_remaining"])
        for car in r["cars"]:
            owner, x = car["player_id"], car["location"]["x"]
            owner_stale = (owner == 12 and frame in DEATH_CAM and frame != DEATH_CAM.start) or (
                owner == 11 and frame == 5  # its own glitch frame
            )
            if owner_stale:
                # Owner's export is unusable: the fallback client sees the car 2 frames stale
                assert x == 1000.0 * owner + max(frame - 2, 0), frame
            else:
                assert x == 1000.0 * owner + frame, (owner, frame)  # fresh, from the owner

    # The glitch frame (client 11, frame 5) is filled from the other clients
    assert records[5] is not None and not records[5].get("replay")


def test_render_for_player_marks_only_that_recordings_car():
    records, _ = merge_match({pid: make_client_records(pid) for pid in PIDS})
    lines_12 = render_for_player(records, 12).splitlines()
    lines_14 = render_for_player(records, 14).splitlines()
    for line in lines_12:
        record = json.loads(line)
        if record is None:
            continue
        assert [car["is_local"] for car in record["cars"]] == [c["player_id"] == 12 for c in record["cars"]]  # fmt: skip
    # Teams (11, 12) = slots 0, 1 and (13, 14) = slots 2, 3 in the canonical order
    assert ego_slot(lines_12) == 1
    assert ego_slot(lines_14) == 3

    # The four renders are the same stream: identical after dropping is_local
    def strip(lines):
        return [
            {**r, "cars": [{k: v for k, v in c.items() if k != "is_local"} for c in r["cars"]]}
            if (r := json.loads(line)) is not None
            else None
            for line in lines
        ]

    assert strip(lines_12) == strip(lines_14)


def test_death_cam_span_stays_live_but_replays_are_cut():
    records, _ = merge_match({pid: make_client_records(pid) for pid in PIDS})
    spec = PhysicalStateSpec(("cars.is_local",))
    states = spec.parse(render_for_player(records, 12).splitlines())
    live = set(live_frame_indices(states).tolist())

    assert set(DEATH_CAM) <= live  # recovered: only client 12's export froze
    assert not set(range(REPLAY.start + 1, REPLAY.stop)) & live  # true replays still cut
    # Client 12's own recording, by contrast, loses its death-cam span to the freeze cut
    own = spec.parse(json.dumps(r) if r else "null" for r in make_client_records(12))
    own_live = set(live_frame_indices(own).tolist())
    assert not set(range(DEATH_CAM.start + 1, DEATH_CAM.stop)) & own_live


def test_stale_mask_keeps_short_freezes():
    records = make_client_records(13)
    stale = stale_mask(records)
    assert not any(stale[: REPLAY.start])  # lag repeats are < MIN_REPLAY_FRAMES: usable
    assert all(stale[REPLAY.start + 1 : REPLAY.stop])
