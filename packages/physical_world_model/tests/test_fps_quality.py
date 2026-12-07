"""The cross-rate alignment of App F.2 (physical_world_model.fps_quality), on CPU."""

import json

import numpy as np
import pytest

from physical_world_model import fps_quality as fq


def seconds(j, fps):
    """Frame j's wall clock up to a constant: rlsynth writes the last tick of each block."""
    return (np.asarray(j) + 1) / fps


@pytest.mark.parametrize("fps", [20, 40, 60])
def test_matched_frame_is_the_last_tick_of_the_block(fps):
    j = np.arange(50)
    k = fq.matched_frame(j, 10, fps)
    assert np.array_equal(k, fps // 10 * (j + 1) - 1)  # NOT s * j
    assert np.allclose(seconds(j, 10), seconds(k, fps))
    assert np.array_equal(fq.matched_frame(k, fps, 10), j)
    with pytest.raises(AssertionError):  # a frame with no slower counterpart
        fq.matched_frame(np.array([0]), fps, 10)


@pytest.mark.parametrize("fps", [10, 20, 40, 60])
def test_decimation_lands_on_the_10fps_instants(fps):
    j0, n_seconds = 123, 30
    g0 = fq.matched_frame(j0, 10, fps)
    offsets = fq.decimation_offsets(g0, fq.frames_for(n_seconds, fps), fps)
    assert np.array_equal(offsets, np.arange(0, n_seconds * fps, fps // 10))
    assert np.allclose(seconds(g0 + offsets, fps), seconds(j0 + np.arange(300), 10))
    with pytest.raises(AssertionError):
        fq.decimation_offsets(6, 60, 60)  # frame 6 at 60 fps is not on the 10 fps grid


def test_horizons_in_seconds():
    assert fq.frames_for(4, 60) == 240 and fq.frames_for(4 / 3, 60) == 80
    with pytest.raises(AssertionError):
        fq.frames_for(1.33, 60)
    assert fq.horizon_window(1.0) == slice(0, 10)
    assert fq.horizon_window(30.0, 60) == slice(1740, 1800)


def _index(path, fps, matches):
    entries = [
        {
            "key": f"{m}_s{p}",
            "shard": f"{src}__part0_0000.tar",
            "frames": 300 * fps,
            "duration": 300.0,
            "gi_metadata": {"match_id": m, "player_id": 1000 + p},
        }
        for src, m in matches
        for p in (3, 1, 0, 2)
    ]
    path.write_text(json.dumps({"entries": entries}))
    return path


def test_clip_list_is_deterministic_and_leaves_room(tmp_path):
    matches = [(f"all_normal-s{k}", f"synthetic-game_000{g}") for k in (1, 1001) for g in (1, 2)]
    index = _index(tmp_path / "test_index.json", 10, matches)
    a = fq.build_clip_list(index, 3, 30.0, 12.0, seed=5)
    assert a == fq.build_clip_list(index, 3, 30.0, 12.0, seed=5)
    assert len({(c.source, c.match_id) for c in a}) == 3  # distinct matches
    assert all(120 <= c.j0 < 3000 - 300 for c in a)
    grouped = fq.index_matches(index)
    assert [m["gi_metadata"]["player_id"] for m in grouped[matches[0]]["members"]] == [
        1000, 1001, 1002, 1003,
    ]  # fmt: skip
    with pytest.raises(AssertionError):
        fq.build_clip_list(_index(tmp_path / "fast.json", 60, matches), 3, 30.0, 12.0)


def test_drift_space_and_paired_contrast():
    lo, hi = np.array([0.0, -10.0, 5.0]), np.array([1.0, 10.0, 5.0])
    space = fq.drift_space_from_minmax(lo, hi, np.array([True, False, False]))
    assert np.array_equal(space[2], [True, True, False])  # the constant column is dropped
    gen, gt = np.array([[1.0, 10.0, 7.0]]), np.array([[0.0, 0.0, 5.0]])
    assert fq.l2_drift(gen, gt, space)[0] == pytest.approx((1.0 + 1.0) / 2)
    a = {f"c{i}": 1.0 + 0.01 * i for i in range(20)}
    b = {f"c{i}": 0.5 + 0.01 * i for i in range(20)} | {"only_b": 9.0}
    out = fq.paired_contrast(a, b, n_boot=200)
    assert out["n"] == 20 and out["mean"] == pytest.approx(0.5) and out["significant"]
