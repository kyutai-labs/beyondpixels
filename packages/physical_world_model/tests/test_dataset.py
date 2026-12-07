import io
import itertools
import json
import os
import tarfile
from collections.abc import Container, Iterable
from pathlib import Path

import pytest
import torch
from build_physics_dataset import merge_match, render_for_player
from label_physics_dataset import label_match

from data.unified_dataset import UnifiedDataset, create_unified_dataloader
from physical_world_model.model import PhysicalWorldModel, PhysicalWorldModelConfig

KEYS = [f"K{i}" for i in range(19)]
EXCLUDE = ("cars.is_local",)
# (player_id, team): interleaved teams like the real data
MATCH_PLAYERS = {"m0": [(11, 1), (12, 0), (13, 0), (14, 1)], "m1": [(5, 0), (6, 1), (7, 1), (8, 0)]}


def make_record(players: list[tuple[int, int]], frame: int, local_pid: int) -> dict:
    def vec3(value):
        return {"x": value, "y": -value, "z": abs(value)}

    return {
        "game": {"time_remaining": 300.0 - frame, "score_blue": 0, "score_orange": 0,
                 "is_overtime": False},
        "ball": {"location": vec3(10.0 + frame), "velocity": vec3(1.0),
                 "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
                 "angular_velocity": vec3(0.1)},
        "cars": [
            {"player_id": pid, "team": team, "is_local": pid == local_pid,
             "location": vec3(float(pid)), "velocity": vec3(0.5),
             "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
             "angular_velocity": vec3(0.0), "boost_amount": 0.5, "is_on_ground": True,
             "is_supersonic": False, "is_demolished": False, "has_jumped": False,
             "has_double_jumped": False, "has_flip": True, "is_dodging": False,
             "jump_time": 0.0, "dodge_time": 0.0, "max_dodge_time": 1.25, "is_on_wall": False,
             "attacker_player_id": -1}
            for pid, team in players
        ],
    }  # fmt: skip


def source_frames(frames: int, frozen: Container[int]) -> list[int]:
    """Which frame's record each frame carries: a frozen frame repeats the last live one."""
    out, last = [], 0
    for frame in range(frames):
        if frame in frozen and frame > 0:
            out.append(last)
        else:
            out.append(frame)
            last = frame
    return out


def add_member(tar: tarfile.TarFile, name: str, payload: bytes):
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    tar.addfile(info, io.BytesIO(payload))


def write_fixture(tmp_path: Path, frames: int = 24, frozen: Iterable[int] = ()) -> Path:
    """A video shard as scripts/build_physics_dataset.py leaves it: per recording a dummy mp4,
    its own key presses, and the match-merged physics with is_local marking its car."""
    frozen = set(frozen)
    entries = []
    with tarfile.open(tmp_path / "dataset_00.tar", "w") as tar:
        for match_id, players in MATCH_PLAYERS.items():
            recordings = {
                pid: [
                    make_record(players, frame, local_pid=pid)
                    for frame in source_frames(frames, frozen)
                ]
                for pid, _team in players
            }
            merged, _counts = merge_match(recordings)
            label_match(merged)
            for pid, _team in players:
                key = f"{match_id}_p{pid}"
                # One pressed key per perspective (index = pid % 19) so routing is checkable,
                # plus K0 exactly on the frozen frames so the gathered actions are checkable too.
                keys = [
                    [f"K{pid % 19}"] + (["K0"] if frame in frozen else [])
                    for frame in range(frames)
                ]
                add_member(tar, f"{key}.mp4", b"not-a-real-video")
                add_member(tar, f"{key}.physics.jsonl", render_for_player(merged, pid).encode())
                add_member(
                    tar, f"{key}.jsonl",
                    "\n".join(json.dumps({"keys": k}) for k in keys).encode(),
                )  # fmt: skip
                entries.append(
                    {
                        "key": key,
                        "shard": "dataset_00.tar",
                        "frames": frames,
                        "duration": frames / 20,
                        "has_physics": True,
                        "gi_metadata": {"match_id": match_id, "player_id": pid},
                    }
                )
    (tmp_path / "index.json").write_text(json.dumps({"entries": entries}))
    return tmp_path / "index.json"


def test_batches_follow_the_one_row_per_match_contract(tmp_path):
    index_path = write_fixture(tmp_path)
    dl = create_unified_dataloader(
        index_path, modalities=["states", "actions"], num_frames=8, target_fps=20, n_players=4,
        valid_keys=KEYS, exclude_physical_states=EXCLUDE,
        batch_size=1, shuffle=False, num_workers=0,
    )  # fmt: skip

    model = PhysicalWorldModel(
        PhysicalWorldModelConfig(
            hidden_dim=32, n_head=2, n_kv_heads=1, n_layers=2, clip_length=8, context_length=7
        )
    )

    seen_matches = set()
    for batch, metadata in dl:
        assert batch.physical_states.shape == (1, 8, 121)
        assert batch.actions.key_presses.shape == (4, 8, 19)
        assert len(metadata) == 1
        seen_matches.add(metadata[0].match_id)

        # Perspectives are stacked in ascending player_id order, each with its own actions
        players = sorted(MATCH_PLAYERS[metadata[0].match_id])
        for perspective, (pid, _team) in enumerate(players):
            pressed = batch.actions.key_presses[perspective].sum(0)
            assert pressed[pid % 19] == 8 and pressed.sum() == 8

        # The model consumes it end to end, and routing maps slot -> that car's player
        raw, valid, _actions = model.prepare_batch(batch)
        assert raw.shape == (1, 8, 117) and bool(valid.all())
        losses = model(batch)
        assert losses["loss_total"].isfinite()
    assert seen_matches == set(MATCH_PLAYERS)


def test_window_offsets_vary_between_passes(tmp_path):
    index_path = write_fixture(tmp_path, frames=64)
    dataset = UnifiedDataset(
        index_path, modalities=["states", "actions"], num_frames=8, target_fps=20, n_players=4,
        valid_keys=KEYS, exclude_physical_states=EXCLUDE,
        shuffle=True, seed=11, infinite=True,
    )  # fmt: skip

    starts = []
    iterator = iter(dataset)
    for _ in range(3):  # three passes over the two matches
        pass_starts = set()
        for _ in range(2 * (64 // 8 - 1)):  # windows per pass, lower bound
            pass_starts.add(next(iterator)["metadata"].frame_indices[0] % 8)
        starts.append(pass_starts)
    assert len(set().union(*starts)) > 1  # offsets differ across passes


def test_omit_replays_compacts_the_timeline(tmp_path):
    replay = set(range(10, 26))  # 16 frozen frames in the middle of a 40-frame match
    index_path = write_fixture(tmp_path, frames=40, frozen=replay)
    dl = create_unified_dataloader(
        index_path, modalities=["states", "actions"], num_frames=8, target_fps=20, n_players=4,
        valid_keys=KEYS, exclude_physical_states=EXCLUDE,
        omit_replays=True, batch_size=1, shuffle=False, num_workers=0,
    )  # fmt: skip

    # 40 frames minus the replay = 24 live frames = three windows per match
    windows = {}
    for batch, metadata in dl:
        indices = metadata[0].frame_indices
        assert not set(indices) & replay
        windows.setdefault(metadata[0].match_id, []).append(indices)

        # game.time_remaining (column 0) is 300 - frame, so this pins the states to the native
        # frame indices the metadata reports
        assert batch.physical_states[0, :, 0].tolist() == [300.0 - i for i in indices]
        # K0 is pressed only during the replay, so no kept window may contain it
        assert batch.actions.key_presses[..., 0].sum() == 0
        players = sorted(MATCH_PLAYERS[metadata[0].match_id])
        for perspective, (pid, _team) in enumerate(players):
            assert batch.actions.key_presses[perspective].sum(0)[pid % 19] == 8

    assert set(windows) == set(MATCH_PLAYERS)
    for match_id, indices in windows.items():
        assert indices == [
            list(range(8)),
            [8, 9, 26, 27, 28, 29, 30, 31],  # stitched across the cut
            list(range(32, 40)),
        ], match_id


def test_replays_are_kept_by_default(tmp_path):
    index_path = write_fixture(tmp_path, frames=40, frozen=range(10, 26))
    dl = create_unified_dataloader(
        index_path, modalities=["states", "actions"], num_frames=8, target_fps=20, n_players=4,
        valid_keys=KEYS, exclude_physical_states=EXCLUDE,
        batch_size=1, shuffle=False, num_workers=0,
    )  # fmt: skip

    seen = set()
    for _batch, metadata in dl:
        seen |= set(metadata[0].frame_indices)
    assert seen == set(range(40))


def test_deterministic_for_fixed_seed(tmp_path):
    index_path = write_fixture(tmp_path)
    make = lambda: create_unified_dataloader(
        index_path, modalities=["states", "actions"], num_frames=8, target_fps=20, n_players=4,
        valid_keys=KEYS, exclude_physical_states=EXCLUDE,
        batch_size=1, shuffle=True, seed=37, num_workers=0,
    )  # fmt: skip
    (batch_a, meta_a), (batch_b, meta_b) = next(iter(make())), next(iter(make()))
    assert [m.key for m in meta_a] == [m.key for m in meta_b]
    torch.testing.assert_close(batch_a.physical_states, batch_b.physical_states)


def test_real_physics_test_split():
    index_path = (
        Path(os.environ.get("DATA_ROOT", "data"))
        / "role_multi_260605_576p_20fps_physics_test_label_v4/index.json"
    )
    if not index_path.exists():
        pytest.skip(f"{index_path} missing")

    valid_keys = ["W", "A", "S", "D", "Q", "E", "Space", "LShiftKey", "LControlKey", "LButton",
                  "RButton", "Tab", "XButton2", "MButton", "Back", "D1", "XButton1", "C", "D2"]  # fmt: skip
    dl = create_unified_dataloader(
        index_path, modalities=["states", "actions"], num_frames=80, target_fps=20, n_players=4,
        valid_keys=valid_keys, exclude_physical_states=EXCLUDE,
        batch_size=2, shuffle=False, num_workers=0,
    )  # fmt: skip
    batch, metadata = next(iter(dl))
    assert batch.physical_states.shape == (2, 80, 121)
    assert batch.actions.key_presses.shape == (8, 80, 19)
    assert len(metadata) == 2  # consecutive windows, same match without shuffling
    assert metadata[0].frame_indices != metadata[1].frame_indices
    assert not batch.physical_states.isinf().any()
    assert batch.actions.key_presses.sum() > 0


def test_real_physics_test_split_omit_replays():
    """On real data, ~24% of frames are frozen replay frames; none may survive the cut."""
    index_path = (
        Path(os.environ.get("DATA_ROOT", "data"))
        / "role_multi_260605_576p_20fps_physics_test_label_v4/index.json"
    )
    if not index_path.exists():
        pytest.skip(f"{index_path} missing")

    dataset = UnifiedDataset(
        index_path, modalities=["states", "actions"], num_frames=80, target_fps=20, n_players=4,
        valid_keys=["W", "A", "S", "D"], exclude_physical_states=EXCLUDE,
        omit_replays=True, shuffle=False,
    )  # fmt: skip

    n_stitched = 0
    for i, sample in enumerate(dataset):
        states, indices = sample["physical_states"], sample["metadata"].frame_indices
        assert indices == sorted(indices) and len(set(indices)) == 80
        # Freezes of a dropped frame or two are kept by design; replay-length runs never are.
        frozen = (states[1:] == states[:-1]).all(-1)
        run = longest = 0
        for f in frozen.tolist():
            run = run + 1 if f else 0
            longest = max(longest, run)
        assert longest < 10
        n_stitched += any(b - a > 1 for a, b in itertools.pairwise(indices))
        if i >= 200:
            break
    assert dataset.n_frames_dropped / dataset.n_frames_seen > 0.15
    assert n_stitched > 0  # windows really do span the cuts
