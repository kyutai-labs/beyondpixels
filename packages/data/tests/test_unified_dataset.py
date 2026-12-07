"""The unified loader's per-recording contract: modality selection, modality-driven window
validity, the marker-based replay cut, and the tar-to-batch path. The per-match unit is
covered by the physical world model's test_dataset.py; grouped loading by the real-data tests
at the bottom."""

import io
import itertools
import json
import logging
import os
import random
import tarfile
from pathlib import Path

import pytest
import torch

from data import unified_dataset as unified_dataset_module
from data.unified_dataset import (
    UnifiedDataset,
    _UncutRecording,
    collate_unified,
    create_unified_dataloader,
    split_member_name,
)
from training.distributed_utils import DistributedSettings

PLAYERS = [(30, 1, 0), (10, 0, 0), (40, 1, 1), (20, 0, 0)]


def make_record(players, ball_ok=True, ball_z=100.0):
    def car(player_id, team, is_local):
        return {
            "player_id": player_id,
            "team": team,
            "is_local": is_local,
            "location": {"x": 1.0, "y": 2.0, "z": 3.0},
            "velocity": {"x": 0.0, "y": 0.0, "z": 0.0},
            "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
            "angular_velocity": {"x": 0.0, "y": 0.0, "z": 0.0},
            "boost_amount": 0.5,
            "is_on_ground": 1,
            "is_supersonic": 0,
            "is_demolished": 0,
            "has_jumped": 0,
            "has_double_jumped": 0,
            "has_flip": 1,
            "is_dodging": 0,
            "jump_time": 0.0,
            "dodge_time": 0.0,
            "is_on_wall": 0,
        }

    return {
        "game": {"time_remaining": 100.0, "score_blue": 0, "score_orange": 1, "is_overtime": 0},
        "ball": {
            "location": {"x": 0.0, "y": 0.0, "z": ball_z},
            "velocity": {"x": 0.0, "y": 0.0, "z": 0.0},
            "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
            "angular_velocity": {"x": 0.0, "y": 0.0, "z": 0.0},
        }
        if ball_ok
        else None,
        "cars": [car(pid, team, local) for pid, team, local in players],
    }


def make_lines(n_frames, nan_frames=()):
    return [
        "null" if i in nan_frames else json.dumps(make_record(PLAYERS)) for i in range(n_frames)
    ]


def make_replay_lines(n_frames, replay=()):
    """A match whose ball rises one unit per frame; `replay` frames repeat the last live
    frame and carry the merge stage's marker, like the real merged streams."""
    replay, lines, last = set(replay), [], 0.0
    for frame in range(n_frames):
        if frame not in replay or frame == 0:
            last = float(frame)
            lines.append(json.dumps(make_record(PLAYERS, ball_z=last)))
        else:
            lines.append(json.dumps({"replay": True, **make_record(PLAYERS, ball_z=last)}))
    return lines


def parse_actions(dataset, key_lists):
    return dataset._parse_actions(
        io.BytesIO("\n".join(json.dumps({"keys": list(k)}) for k in key_lists).encode()),
        source_fps=20,
    )


def flush(dataset, entry, lines, actions=None):
    """Flush one complete recording into its window members."""
    uncut = _UncutRecording(video_bytes=b"x", physics_lines=lines, actions=actions)
    return [unit[0] for unit in dataset._flush_recording(entry, uncut)]


class FakeDecoder:
    """Frame i decodes to a constant image of value i % 256."""

    def __init__(self, video_bytes, device="cpu"):
        pass

    def get_frames_at(self, indices):
        class Frames:
            data = torch.stack(
                [torch.full((3, 4, 4), float(i % 256), dtype=torch.uint8) for i in indices]
            )

        return Frames()


def make_dataset(
    tmp_path,
    monkeypatch,
    n_frames=400,
    num_frames=80,
    clips_per_recording=4,
    modalities=("video", "states"),
    **kwargs,
):
    entry = {
        "key": "rec0",
        "shard": "dataset_00.tar",
        "frames": n_frames,
        "duration": n_frames / 20,
        "has_physics": True,
        "gi_metadata": {"player_id": 40, "team": 1, "arena": "stadium", "match_id": "m0"},
    }
    (tmp_path / "dataset_00.tar").write_bytes(b"")
    (tmp_path / "index.json").write_text(json.dumps({"entries": [entry]}))
    dataset = UnifiedDataset(
        tmp_path / "index.json",
        modalities=modalities,
        num_frames=num_frames,
        target_fps=20,
        clips_per_recording=clips_per_recording,
        seed=0,
        **kwargs,
    )
    monkeypatch.setattr(unified_dataset_module, "VideoDecoder", FakeDecoder)
    return dataset, entry


def test_window_starts_respect_valid_stretches():
    dataset = UnifiedDataset.__new__(UnifiedDataset)
    dataset.num_frames = 10
    dataset.clips_per_recording = None
    dataset._clip_offset_rng = None
    dataset.latents_downsampling = 1

    valid = torch.ones(100, dtype=torch.bool)
    valid[35] = False  # splits the timeline into a 35- and a 64-frame stretch
    starts = dataset._window_starts(valid)
    assert starts == [0, 10, 20, 36, 46, 56, 66, 76, 86]

    dataset._clip_offset_rng = random.Random(0)
    offset_starts = dataset._window_starts(valid)
    for start in offset_starts:
        assert not valid[start : start + 10].logical_not().any()
    assert len(offset_starts) >= len(starts) - 2  # each stretch's offset costs at most a window


def test_modalities_are_validated(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="modalities"):
        make_dataset(tmp_path, monkeypatch, modalities=("video", "sound"))
    with pytest.raises(ValueError, match="valid_keys"):
        make_dataset(tmp_path, monkeypatch, modalities=("video", "actions"))
    with pytest.raises(ValueError, match="states"):
        make_dataset(tmp_path, monkeypatch, modalities=("video",), omit_replays=True)
    with pytest.raises(AssertionError, match="is_local"):
        make_dataset(tmp_path, monkeypatch, modalities=("states",))


def test_wanted_extensions_follow_modalities(tmp_path, monkeypatch):
    dataset, _ = make_dataset(tmp_path, monkeypatch, modalities=("video", "states"))
    assert ".physics.jsonl" in dataset._wanted_extensions()
    assert ".jsonl" not in dataset._wanted_extensions()
    dataset, _ = make_dataset(tmp_path, monkeypatch, modalities=("video",))
    assert dataset._wanted_extensions() == dataset.video_extensions


def test_windows_avoid_nan_frames(tmp_path, monkeypatch):
    dataset, entry = make_dataset(tmp_path, monkeypatch)
    dataset._clip_offset_rng = random.Random(0)
    nan_frames = {100, 250}
    units = flush(dataset, entry, make_lines(entry["frames"], nan_frames))
    assert len(units) >= 1
    for unit in units:
        assert unit.sample["slot"] == 3
        assert not set(unit.frame_indices) & nan_frames
        assert unit.frame_indices[-1] < entry["frames"]
        assert not unit.sample["physical_states"].isnan().any()
    # Non-overlapping.
    for a, b in zip(units, units[1:]):
        assert b.frame_indices[0] >= a.frame_indices[0] + dataset.num_frames


def test_clip_contiguity_and_state_alignment(tmp_path, monkeypatch):
    dataset, entry = make_dataset(tmp_path, monkeypatch, n_frames=200, num_frames=80)
    units = flush(dataset, entry, make_lines(entry["frames"]))
    assert len(units) == 2
    for unit in units:
        (sample,) = dataset._decode_unit([unit])
        assert sample["video"].shape == (80, 3, 4, 4)
        assert sample["video"].dtype == torch.uint8
        start = unit.frame_indices[0]
        for i in (0, 40, 79):
            assert int(sample["video"][i, 0, 0, 0].item()) == (start + i) % 256
        assert torch.equal(sample["physical_states"], unit.sample["physical_states"])
        assert sample["slot"] == 3
        assert sample["map_id"] == -1
        assert sample["metadata"].key == "rec0"
        assert sample["metadata"].frame_indices == unit.frame_indices


def test_no_valid_stretch_skipped(tmp_path, monkeypatch):
    dataset, entry = make_dataset(tmp_path, monkeypatch, n_frames=200, num_frames=80)
    # A NaN every 50 frames: no NaN-free stretch of 80 frames exists.
    nan_frames = set(range(0, 200, 50))
    assert flush(dataset, entry, make_lines(entry["frames"], nan_frames)) == []
    assert dataset.n_skipped == 1


def test_clips_per_recording_cap(tmp_path, monkeypatch):
    dataset, entry = make_dataset(
        tmp_path, monkeypatch, n_frames=1000, num_frames=80, clips_per_recording=3
    )
    dataset._clip_offset_rng = random.Random(0)
    units = flush(dataset, entry, make_lines(entry["frames"]))
    assert len(units) == 3
    starts = [unit.frame_indices[0] for unit in units]
    assert starts == sorted(starts)


def test_deterministic_offset_when_not_shuffling(tmp_path, monkeypatch):
    dataset, entry = make_dataset(tmp_path, monkeypatch, n_frames=160, num_frames=80)
    units = flush(dataset, entry, make_lines(entry["frames"]))
    assert [unit.frame_indices[0] for unit in units] == [0, 80]


def test_omit_replays_stitches_across_the_cut(tmp_path, monkeypatch):
    dataset, entry = make_dataset(
        tmp_path, monkeypatch, n_frames=200, num_frames=80, omit_replays=True
    )
    replay = set(range(60, 140))
    units = flush(dataset, entry, make_replay_lines(entry["frames"], replay=replay))

    # 200 frames minus an 80-frame replay = 120 live frames = one 80-frame window
    assert len(units) == 1
    (unit,) = units
    assert unit.frame_indices == list(range(60)) + list(range(140, 160))
    assert not set(unit.frame_indices) & replay
    assert dataset.n_frames_dropped == 80 and dataset.n_frames_seen == 200

    states = unit.sample["physical_states"]
    assert not (states[1:] == states[:-1]).all(-1).any()

    # The decoded video follows the same native indices, so the pixels are stitched too
    (sample,) = dataset._decode_unit([unit])
    assert int(sample["video"][59, 0, 0, 0].item()) == 59
    assert int(sample["video"][60, 0, 0, 0].item()) == 140


def test_replays_are_kept_by_default(tmp_path, monkeypatch):
    dataset, entry = make_dataset(tmp_path, monkeypatch, n_frames=200, num_frames=80)
    units = flush(dataset, entry, make_replay_lines(entry["frames"], replay=range(60, 140)))

    assert [unit.frame_indices[0] for unit in units] == [0, 80]
    assert dataset.n_frames_dropped == 0
    # The second window is entirely inside the replay: frozen states, live video
    states = units[1].sample["physical_states"]
    assert (states[1:60] == states[0:59]).all()


def test_actions_follow_the_cut_and_windows(tmp_path, monkeypatch):
    dataset, entry = make_dataset(
        tmp_path,
        monkeypatch,
        n_frames=200,
        num_frames=80,
        omit_replays=True,
        modalities=("video", "states", "actions"),
        valid_keys=("A", "B"),
    )
    replay = set(range(60, 140))
    # A pressed on even native frames only; B pressed inside the replay only.
    actions = parse_actions(
        dataset,
        [
            (["A"] if i % 2 == 0 else []) + (["B"] if i in replay else [])
            for i in range(entry["frames"])
        ],
    )
    (unit,) = flush(dataset, entry, make_replay_lines(entry["frames"], replay=replay), actions)
    key_presses = unit.sample["actions"].key_presses[0]
    expected = torch.tensor([i % 2 == 0 for i in unit.frame_indices], dtype=torch.int32)
    assert torch.equal(key_presses[:, 0], expected)
    assert not key_presses[:, 1].any()  # the replay frames were cut
    (sample,) = dataset._decode_unit([unit])
    assert torch.equal(sample["actions"].key_presses, unit.sample["actions"].key_presses)


def test_windows_without_full_actions_are_dropped(tmp_path, monkeypatch):
    """Actions must cover the whole window: a short action stream drops the windows it
    cannot cover instead of zero-padding them."""
    dataset, entry = make_dataset(
        tmp_path,
        monkeypatch,
        n_frames=160,
        num_frames=80,
        modalities=("video", "states", "actions"),
        valid_keys=("A",),
    )
    actions = parse_actions(dataset, [["A"] for _ in range(100)])  # frames 100-159 uncovered
    units = flush(dataset, entry, make_lines(entry["frames"]), actions)
    assert [unit.frame_indices[0] for unit in units] == [0]
    assert units[0].sample["actions"].key_presses[0, :, 0].all()


def test_actions_below_the_video_rate_pool_into_frame_groups(tmp_path, monkeypatch):
    """action_target_fps under target_fps: one step per group of frames, for a consumer whose
    frame is a group of video frames."""
    dataset, entry = make_dataset(
        tmp_path,
        monkeypatch,
        n_frames=200,
        num_frames=80,
        modalities=("video", "states", "actions"),
        valid_keys=("A",),
        action_target_fps=10,
    )
    # A on every fourth native frame, so it lands in every other pooled step.
    actions = parse_actions(dataset, [["A"] if i % 4 == 0 else [] for i in range(entry["frames"])])
    units = flush(dataset, entry, make_lines(entry["frames"]), actions)
    assert [unit.frame_indices[0] for unit in units] == [0, 80]
    for unit in units:
        key_presses = unit.sample["actions"].key_presses[0]
        assert key_presses.shape[0] == 40  # one step per pair of the window's 80 frames
        first = unit.frame_indices[0] // 2
        expected = torch.tensor([(first + j) % 2 == 0 for j in range(40)], dtype=torch.int32)
        assert torch.equal(key_presses[:, 0], expected)


def test_frame_groups_align_the_window_starts(tmp_path, monkeypatch):
    """A stretch beginning on an odd frame starts its windows one frame later, so no group
    straddles two action steps."""
    kwargs = {
        "n_frames": 200,
        "num_frames": 80,
        "modalities": ("video", "states", "actions"),
        "valid_keys": ("A",),
    }
    lines = make_lines(200, nan_frames=(0,))  # the valid stretch starts at frame 1
    dataset, entry = make_dataset(tmp_path, monkeypatch, action_target_fps=10, **kwargs)
    actions = parse_actions(dataset, [["A"] for _ in range(entry["frames"])])
    assert [unit.frame_indices[0] for unit in flush(dataset, entry, lines, actions)] == [2, 82]

    dataset, entry = make_dataset(tmp_path, monkeypatch, **kwargs)
    actions = parse_actions(dataset, [["A"] for _ in range(entry["frames"])])
    assert [unit.frame_indices[0] for unit in flush(dataset, entry, lines, actions)] == [1, 81]


def test_a_cut_inside_a_frame_group_drops_the_window(tmp_path, monkeypatch):
    """A replay cut of odd length splices two frames into one group; that window goes, rather
    than pairing frames from two different action steps."""
    kwargs = {
        "n_frames": 200,
        "num_frames": 80,
        "omit_replays": True,
        "modalities": ("video", "states", "actions"),
        "valid_keys": ("A",),
    }
    replay = range(101, 132)
    lines = make_replay_lines(200, replay=replay)
    dataset, entry = make_dataset(tmp_path, monkeypatch, action_target_fps=10, **kwargs)
    actions = parse_actions(dataset, [["A"] for _ in range(entry["frames"])])
    assert [unit.frame_indices[0] for unit in flush(dataset, entry, lines, actions)] == [0]

    dataset, entry = make_dataset(tmp_path, monkeypatch, **kwargs)
    actions = parse_actions(dataset, [["A"] for _ in range(entry["frames"])])
    assert [unit.frame_indices[0] for unit in flush(dataset, entry, lines, actions)] == [0, 80]


def test_sub_rate_action_fps_is_validated(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="must divide target_fps"):
        make_dataset(tmp_path, monkeypatch, action_target_fps=8)
    with pytest.raises(ValueError, match="whole groups of 4 frames"):
        make_dataset(tmp_path, monkeypatch, num_frames=30, action_target_fps=5)


def test_is_complete_follows_modalities(tmp_path, monkeypatch):
    dataset, _ = make_dataset(
        tmp_path, monkeypatch, modalities=("video", "states", "actions"), valid_keys=("A",)
    )
    uncut = _UncutRecording(video_bytes=b"x")
    assert not dataset._is_complete(uncut)
    uncut.physics_lines = make_lines(8)
    assert not dataset._is_complete(uncut)
    uncut.actions = parse_actions(dataset, [["A"]] * 8)
    assert dataset._is_complete(uncut)


def test_map_id_from_arena(tmp_path, monkeypatch):
    dataset, entry = make_dataset(
        tmp_path, monkeypatch, n_frames=160, num_frames=80, maps=("other_map", "stadium")
    )
    units = flush(dataset, entry, make_lines(entry["frames"]))
    assert all(dataset._decode_unit([unit])[0]["map_id"] == 1 for unit in units)


def test_unknown_arena_fails_at_construction(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="stadium"):
        make_dataset(tmp_path, monkeypatch, maps=("other_map",))


def write_recording(tmp_path, n_frames=240):
    """One recording, rec0, in a real tar with its index: video, physics, then actions."""
    entry = {
        "key": "rec0",
        "shard": "dataset_00.tar",
        "frames": n_frames,
        "duration": n_frames / 20,
        "has_physics": True,
        "gi_metadata": {"player_id": 40, "team": 1, "arena": "stadium", "match_id": "m0"},
    }
    physics = "\n".join(make_lines(n_frames)).encode()
    actions = "\n".join(
        json.dumps({"keys": ["W"] if i % 2 == 0 else []}) for i in range(n_frames)
    ).encode()
    members = (
        ("rec0.mp4", b"fake"),
        ("rec0.physics.jsonl", physics),
        ("rec0.jsonl", actions),  # after the video: the flush must wait for it
    )
    with tarfile.open(tmp_path / "dataset_00.tar", "w") as tar:
        for name, payload in members:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    (tmp_path / "index.json").write_text(json.dumps({"entries": [entry]}))
    return UnifiedDataset(
        tmp_path / "index.json",
        modalities=("video", "states", "actions"),
        num_frames=80,
        target_fps=20,
        valid_keys=("W", "S"),
        seed=0,
        shuffle=False,
    )


def test_iter_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(unified_dataset_module, "VideoDecoder", FakeDecoder)
    dataset = write_recording(tmp_path)
    samples = list(dataset)
    assert len(samples) == 3
    starts = sorted(int(s["video"][0, 0, 0, 0].item()) for s in samples)
    assert starts == [0, 80, 160]

    batch, metadata = collate_unified(samples)
    assert batch.video.shape == (3, 80, 3, 4, 4)
    assert batch.slot.tolist() == [3, 3, 3]
    assert batch.actions.key_presses.shape == (3, 80, 2)
    assert len(metadata) == 3 and all(m.key == "rec0" for m in metadata)
    for sample in samples:
        start = int(sample["video"][0, 0, 0, 0].item())
        expected = torch.tensor([(start + i) % 2 == 0 for i in range(80)], dtype=torch.int32)
        assert torch.equal(sample["actions"].key_presses[0, :, 0], expected)
    assert not batch.actions.key_presses[..., 1].any()


def test_a_clip_list_loads_its_windows_dealt_by_rank_in_order(tmp_path, monkeypatch):
    monkeypatch.setattr(unified_dataset_module, "VideoDecoder", FakeDecoder)
    dataset = write_recording(tmp_path)
    walked = {s["metadata"].frame_indices[0]: s for s in dataset}
    loaded = dataset.load_window("rec0", 80)
    for field in ("video", "physical_states", "slot", "map_id"):
        assert torch.equal(torch.as_tensor(loaded[field]), torch.as_tensor(walked[80][field]))
    assert torch.equal(loaded["actions"].key_presses, walked[80]["actions"].key_presses)

    clips = [("rec0", 160), ("rec0", 0), ("rec0", 80), ("rec0", 160)]
    monkeypatch.setattr(
        unified_dataset_module,
        "get_distributed_settings",
        lambda: DistributedSettings(device=0, rank=1, world_size=2),
    )
    loader = create_unified_dataloader(
        tmp_path / "index.json", ("video", "states", "actions"), num_frames=80, target_fps=20,
        valid_keys=("W", "S"), batch_size=1, num_workers=0, clips=clips,
    )  # fmt: skip
    assert [m.frame_indices[0] for _, [m] in loader] == [0, 160]  # clips[1::2]


# --- real-data integration (skipped without the corpus under DATA_ROOT) -----------------------


def test_real_group_by_match():
    """Multiplayer RoLe: n_players=N with video yields whole match groups."""
    index_path = (
        Path(os.environ.get("DATA_ROOT", "data"))
        / "role_multi_260605_576p_20fps_resharded_test/index.json"
    )
    if not index_path.exists():
        pytest.skip(f"{index_path} missing")

    group_size = 4
    num_frames = 16

    # batch_size=1 with n_players=group_size yields one match's group_size perspectives per batch.
    dl = create_unified_dataloader(
        index_path,
        modalities=["video", "actions"],
        num_frames=num_frames,
        target_fps=10,
        valid_keys=["W", "A", "S", "D"],
        batch_size=1,
        n_players=group_size,
        shuffle=False,
        num_workers=2,
    )

    for batch, metadata in itertools.islice(iter(dl), 3):
        assert batch.video.shape[:3] == (group_size, num_frames, 3)
        assert batch.video.dtype == torch.uint8
        assert batch.actions.key_presses.shape[:2] == (group_size, num_frames)

        assert len(metadata) == group_size
        # With shuffle=False and batch_size=1, each batch is one match's
        # group_size perspectives (0..group_size-1), all sharing one match_id.
        assert len({m.match_id for m in metadata}) == 1
        assert all(m.match_id is not None for m in metadata)
        assert sorted(m.perspective for m in metadata) == list(range(group_size))

        # Perspectives are time-aligned: they share the same clip frame indices.
        assert len({tuple(m.frame_indices) for m in metadata}) == 1


# --- precomputed latents -------------------------------------------------------------------


def write_tar(path, members):
    with tarfile.open(path, "w") as tar:
        for name, payload in members:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))


def test_latents_member_name_is_compound():
    assert split_member_name("rec0.latents.safetensors") == ("rec0", ".latents.safetensors")
    assert split_member_name("rec0.physics.jsonl") == ("rec0", ".physics.jsonl")
    # RoLeSynth's single-suffix spelling is the same member
    assert split_member_name("game_0001_s0.physics") == ("game_0001_s0", ".physics.jsonl")
    assert split_member_name("game_0001_s0.jsonl") == ("game_0001_s0", ".jsonl")
    # a gzipped member is the member it decompresses to (`open_member` decompresses it)
    assert split_member_name("game_0001_s0.physics.gz") == ("game_0001_s0", ".physics.jsonl")
    assert split_member_name("rec0.physics.jsonl.gz") == ("rec0", ".physics.jsonl")


def write_latents_manifest(latents_dir, temporal_downsampling=1):
    latents_dir.mkdir(exist_ok=True)
    (latents_dir / "manifest.json").write_text(
        json.dumps({"temporal_downsampling": temporal_downsampling})
    )


def test_latents_modality_is_validated(tmp_path):
    (tmp_path / "index.json").write_text(json.dumps({"entries": []}))
    write_latents_manifest(tmp_path / "latents", temporal_downsampling=2)
    with pytest.raises(ValueError, match="latents_dir"):
        UnifiedDataset(
            tmp_path / "index.json", modalities=("latents", "states"), num_frames=8, target_fps=20
        )
    with pytest.raises(ValueError, match="whole groups"):
        UnifiedDataset(
            tmp_path / "index.json", modalities=("latents", "video"), num_frames=9, target_fps=20,
            latents_dir=tmp_path / "latents",
        )  # fmt: skip


def test_latents_windows_match_video_windows(tmp_path):
    """Two perspectives of a match, grouped: the latent shard drives the walk, the physics
    comes out of the video shard by name, and every window slices the stored latents at the
    video modality's native frame indices (replay cut included)."""
    import safetensors.torch

    n_frames = 200
    entries = []
    video_members, latent_members = [], []
    stored = {}
    for i, key in enumerate(("recA", "recB")):
        entries.append(
            {
                "key": key,
                "shard": "dataset_00.tar",
                "frames": n_frames,
                "duration": n_frames / 20,
                "has_physics": True,
                "gi_metadata": {
                    "player_id": (40, 30)[i],
                    "team": 1,
                    "arena": "stadium",
                    "match_id": "m0",
                },
            }
        )
        lines = make_replay_lines(n_frames, replay=range(50, 70))
        stored[key] = (
            torch.arange(n_frames, dtype=torch.float32)[:, None, None, None].expand(
                n_frames, 2, 3, 4
            )
            + i
        )
        video_members += [
            (f"{key}.mp4", b"fake"),
            (f"{key}.physics.jsonl", "\n".join(lines).encode()),
        ]
        latent_members.append(
            (f"{key}.latents.safetensors", safetensors.torch.save({"z": stored[key].contiguous()}))
        )
    write_tar(tmp_path / "dataset_00.tar", video_members)
    write_latents_manifest(tmp_path / "latents")
    write_tar(tmp_path / "latents" / "dataset_00.tar", latent_members)
    (tmp_path / "index.json").write_text(json.dumps({"entries": entries}))

    kwargs = dict(num_frames=40, target_fps=20, n_players=2, omit_replays=True, seed=0, shuffle=False,
                  exclude_physical_states=["cars.player_id", "cars.is_local"])  # fmt: skip
    latents_ds = UnifiedDataset(
        tmp_path / "index.json", modalities=("latents", "states"), latents_dir=tmp_path / "latents", **kwargs
    )  # fmt: skip
    samples = list(latents_ds)
    assert len(samples) == 2 * ((n_frames - 20) // 40)
    for sample in samples:
        key, indices = sample["metadata"].key, sample["metadata"].frame_indices
        assert not any(50 <= i < 70 for i in indices)  # the replay frames are cut
        assert torch.equal(sample["latents"], stored[key][indices])
        assert sample["latents"].shape == (40, 2, 3, 4)
    assert [s["metadata"].perspective for s in samples[:2]] == [0, 1]

    batch, _ = collate_unified(samples[:2])
    assert batch.latents.shape == (2, 40, 2, 3, 4) and batch.video is None
    assert batch.physical_states.shape[:2] == (2, 40)


def test_latents_ride_along_with_video(tmp_path, monkeypatch):
    """The codec's frozen-encoder recipe: a window carries the video frames and the store's
    latents for the groups they cover, its start snapped to the group size."""
    import safetensors.torch

    n_frames, td = 200, 2
    entry = {
        "key": "rec0",
        "shard": "dataset_00.tar",
        "frames": n_frames,
        "duration": n_frames / 20,
        "gi_metadata": {"player_id": 40, "team": 1, "arena": "stadium", "match_id": "m0"},
    }
    (tmp_path / "index.json").write_text(json.dumps({"entries": [entry]}))
    write_tar(tmp_path / "dataset_00.tar", [("rec0.mp4", b"fake")])
    stored = torch.arange(n_frames // td, dtype=torch.float32)[:, None, None, None].expand(
        n_frames // td, 2, 3, 4
    )
    write_latents_manifest(tmp_path / "latents", temporal_downsampling=td)
    write_tar(
        tmp_path / "latents" / "dataset_00.tar",
        [("rec0.latents.safetensors", safetensors.torch.save({"z": stored.contiguous()}))],
    )

    dataset = UnifiedDataset(
        tmp_path / "index.json", modalities=("video", "latents"), num_frames=40, target_fps=20,
        latents_dir=tmp_path / "latents", seed=0, shuffle=True,
    )  # fmt: skip
    monkeypatch.setattr(unified_dataset_module, "VideoDecoder", FakeDecoder)
    samples = list(dataset)
    assert samples
    for sample in samples:
        indices = sample["metadata"].frame_indices
        assert indices[0] % td == 0 and indices == list(range(indices[0], indices[0] + 40))
        assert sample["video"].shape == (40, 3, 4, 4)
        assert torch.equal(sample["latents"], stored[indices[0] // td : indices[0] // td + 20])

    batch, _ = collate_unified(samples[:2])
    assert batch.video.shape == (2, 40, 3, 4, 4) and batch.latents.shape == (2, 20, 2, 3, 4)


def test_replay_cut_keeps_whole_latent_groups(tmp_path, monkeypatch):
    """With the cut on, a window is kept only if every latent frame group it covers survived
    whole: the encoder fused fixed pairs of native frames and cannot be re-cut."""
    import safetensors.torch

    n_frames, td = 400, 2
    entry = {
        "key": "rec0",
        "shard": "dataset_00.tar",
        "frames": n_frames,
        "duration": n_frames / 20,
        "has_physics": True,
        "gi_metadata": {"player_id": 40, "team": 1, "arena": "stadium", "match_id": "m0"},
    }
    (tmp_path / "index.json").write_text(json.dumps({"entries": [entry]}))
    # A replay of odd length flips the parity of every native index after it.
    lines = make_replay_lines(n_frames, replay=range(101, 132))
    write_tar(
        tmp_path / "dataset_00.tar",
        [("rec0.mp4", b"fake"), ("rec0.physics.jsonl", "\n".join(lines).encode())],
    )
    stored = torch.arange(n_frames // td, dtype=torch.float32)[:, None, None, None].expand(
        n_frames // td, 2, 3, 4
    )
    write_latents_manifest(tmp_path / "latents", temporal_downsampling=td)
    write_tar(
        tmp_path / "latents" / "dataset_00.tar",
        [("rec0.latents.safetensors", safetensors.torch.save({"z": stored.contiguous()}))],
    )

    dataset = UnifiedDataset(
        tmp_path / "index.json", modalities=("video", "latents", "states"), num_frames=40,
        target_fps=20, latents_dir=tmp_path / "latents", omit_replays=True, seed=0,
        exclude_physical_states=["cars.player_id"],
    )  # fmt: skip
    monkeypatch.setattr(unified_dataset_module, "VideoDecoder", FakeDecoder)
    samples = list(dataset)
    assert samples
    for sample in samples:
        indices = sample["metadata"].frame_indices
        assert not any(101 <= i < 132 for i in indices)  # the replay frames are cut
        groups = [indices[i : i + td] for i in range(0, len(indices), td)]
        assert all(g[0] % td == 0 and g[1] == g[0] + 1 for g in groups)
        assert torch.equal(sample["latents"], stored[[g[0] // td for g in groups]])
        assert sample["video"].shape[0] == 2 * sample["latents"].shape[0]


def test_worker_logging_replaces_the_forked_handlers():
    from data.unified_dataset import _worker_logging

    root = logging.getLogger()
    saved = list(root.handlers)
    marker = logging.NullHandler()
    root.addHandler(marker)
    try:
        _worker_logging(0)
        assert marker not in root.handlers
        assert len(root.handlers) == 1
        (handler,) = root.handlers
        assert isinstance(handler, logging.StreamHandler)
        assert handler.stream.fileno() == 2
    finally:
        for handler in list(root.handlers):
            root.removeHandler(handler)
        for handler in saved:
            root.addHandler(handler)


# --- empty datasets fail loudly instead of hanging ------------------------------------------


def _index(tmp_path, entries):
    (tmp_path / "dataset_00.tar").write_bytes(b"")
    (tmp_path / "index.json").write_text(json.dumps({"entries": entries}))
    return tmp_path / "index.json"


def _entry(key, frames, fps):
    return {
        "key": key, "shard": "dataset_00.tar", "frames": frames, "duration": frames / fps,
        "has_physics": True,
        "gi_metadata": {"player_id": 40, "team": 1, "arena": "stadium", "match_id": key},
    }  # fmt: skip


def test_every_recording_at_an_unstridable_fps_is_an_error(tmp_path):
    index = _index(tmp_path, [_entry("a", 500, 25.0), _entry("b", 500, 25.0)])
    with pytest.raises(ValueError, match=r"2/2 recordings .* \[25.0\] .* dataset is empty"):
        UnifiedDataset(index, modalities=("video", "states"), num_frames=80, target_fps=20)


def test_some_recordings_at_an_unstridable_fps_warn(tmp_path, caplog):
    index = _index(tmp_path, [_entry("a", 500, 25.0), _entry("b", 600, 60.0)])
    with caplog.at_level(logging.WARNING):
        UnifiedDataset(index, modalities=("video", "states"), num_frames=80, target_fps=20)
    assert "1/2 recordings" in caplog.text and "[25.0]" in caplog.text


def _run_walk(dataset, walks):
    """__iter__ over a fake shard walk: `walks` yields, per call, the unit lists of one pass."""
    passes = iter(walks)
    dataset._process_shard_sequentially = lambda shard: next(passes)()
    return dataset.__iter__()


def test_infinite_loader_over_an_empty_dataset_raises_instead_of_spinning(tmp_path, monkeypatch):
    dataset, _ = make_dataset(
        tmp_path,
        monkeypatch,
        modalities=("states",),
        infinite=True,
        exclude_physical_states=("cars.is_local",),
    )

    def empty_pass():
        yield []  # a recording flushed with no window and no stretch that could hold one

    with pytest.raises(RuntimeError, match="produced no window"):
        next(_run_walk(dataset, itertools.repeat(empty_pass)))


def test_infinite_loader_keeps_going_after_an_unlucky_pass(tmp_path, monkeypatch):
    """A pass that saw a stretch long enough for a window but drew offsets that missed it is
    not proof of emptiness: the loader takes another pass, as before."""
    dataset, _ = make_dataset(
        tmp_path,
        monkeypatch,
        modalities=("states",),
        infinite=True,
        exclude_physical_states=("cars.is_local",),
    )

    def unlucky_pass():
        dataset.n_long_stretches += 1
        yield []

    def good_pass():
        yield [{"ready": 1}]

    walks = itertools.chain([unlucky_pass], itertools.repeat(good_pass))
    assert next(_run_walk(dataset, walks)) == {"ready": 1}


def test_finite_loader_over_an_empty_dataset_just_ends(tmp_path, monkeypatch):
    dataset, _ = make_dataset(
        tmp_path, monkeypatch, modalities=("states",), exclude_physical_states=("cars.is_local",)
    )

    def empty_pass():
        yield []

    assert list(_run_walk(dataset, [empty_pass])) == []
