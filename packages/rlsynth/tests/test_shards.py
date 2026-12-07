"""The states-only data path: generate -> pack -> mix, on a few seconds of play."""

from __future__ import annotations

import gzip
import json
import tarfile
from pathlib import Path

import pytest

from rlsynth.shards import mix, mixed, pack
from rlsynth.sim.run import generate_many
from rlsynth.world_profile import variants


def _generate(out: Path, profile: str, seed0: int, n: int = 2) -> Path:
    states = out / "states"
    generate_many(
        str(states),
        world=variants.load("ground_truth"),
        game_profile=profile,
        n=n,
        duration_s=6.0,
        seed0=seed0,
        end_on_overtime=False,
    )
    (out / "generation.json").write_text(json.dumps({"game_profiles": profile, "seed0": seed0}))
    return states


def _members(shards: Path) -> dict[str, list[str]]:
    out = {}
    for tar in sorted(shards.glob("*.tar")):
        with tarfile.open(tar) as t:
            out[tar.name] = t.getnames()
    return out


@pytest.mark.parametrize("workers", [1, 2])
def test_pack_keeps_matches_whole(tmp_path, workers):
    states = _generate(tmp_path / "run", "all_normal", seed0=1, n=3)
    shards = tmp_path / "run" / "shards"
    assert (
        pack.main(["--states", str(states), "--out", str(shards), "--workers", str(workers)]) == 0
    )
    index = json.loads((shards / "index.json").read_text())
    entries = index["entries"]
    assert index["total_samples"] == len(entries) == 3 * 4
    members = _members(shards)
    by_match: dict[str, list[dict]] = {}
    for e in entries:
        by_match.setdefault(e["gi_metadata"]["match_id"], []).append(e)
        # fps is re-derived by every loader as frames / duration
        assert e["frames"] / e["duration"] == 20
        assert {f"{e['key']}.jsonl", f"{e['key']}.physics.gz"} <= set(members[e["shard"]])
    for es in by_match.values():
        assert len(es) == 4
        assert len({e["shard"] for e in es}) == 1, "a match was split across shards"
        assert len({e["gi_metadata"]["player_id"] for e in es}) == 4
    # Each perspective marks its own car local, and only its own.
    e = entries[0]
    with (
        tarfile.open(shards / e["shard"]) as t,
        gzip.open(t.extractfile(f"{e['key']}.physics.gz")) as f,
    ):
        first = json.loads(f.readline())
    local = [c["player_id"] for c in first["cars"] if c["is_local"]]
    assert local == [e["gi_metadata"]["player_id"]]


def test_mix_and_mixed_index(tmp_path):
    root = tmp_path / "sweep"
    for name, profile, seed0 in [
        ("a", "all_normal", 1),
        ("b", "all_normal", 1001),
        ("c", "zoo2_lobby", 1),
    ]:
        states = _generate(root / name, profile, seed0)
        assert pack.main(["--states", str(states), "--out", str(root / name / "shards")]) == 0
    (root / "not_a_run").mkdir()  # e.g. the mix job's own log dir

    out = tmp_path / "mixes"
    assert (
        mix.main(
            [
                "--root",
                str(root),
                "--out",
                str(out / "normal"),
                "--profile",
                "all_normal:2",
                "--test-frac",
                "0.0",
            ]
        )
        == 0
    )
    normal = json.loads((out / "normal" / "index.json").read_text())["entries"]
    assert {e["gi_metadata"]["mix_source"] for e in normal} == {"all_normal-s1", "all_normal-s1001"}
    assert all((out / "normal" / e["shard"]).resolve().exists() for e in normal)
    with pytest.raises(ValueError, match="only 1 generated"):
        mix.main(
            ["--root", str(root), "--out", str(out / "zoo"), "--force", "--profile", "zoo2_lobby:2"]
        )

    assert (
        mix.main(
            [
                "--root",
                str(root),
                "--out",
                str(out / "zoo"),
                "--force",
                "--profile",
                "zoo2_lobby:1",
                "--test-frac",
                "0.0",
            ]
        )
        == 0
    )
    assert (
        mixed.main(
            [
                "--a",
                str(out / "normal" / "index.json"),
                "--b",
                str(out / "zoo" / "index.json"),
                "--out",
                str(out / "half"),
            ]
        )
        == 0
    )
    half = json.loads((out / "half" / "index.json").read_text())
    realised = half["mix_realised_frames"]
    # The total is held at the smaller parent's volume, split evenly, in whole matches.
    zoo_frames = (
        sum(e["frames"] for e in json.loads((out / "zoo" / "index.json").read_text())["entries"])
        // 4
    )
    assert realised["a"] + realised["b"] <= zoo_frames + max(e["frames"] for e in normal)
    assert all((out / "half" / e["shard"]).exists() for e in half["entries"])


def test_pack_reads_gzipped_states_identically(tmp_path):
    """States gzipped in place by scripts/compress_trajectories.py (as v7 gzips its own) pack
    into byte-identical shards and index: every states reader goes through `open_state`."""
    import importlib.util
    import shutil

    spec = importlib.util.spec_from_file_location(
        "compress_trajectories",
        Path(__file__).resolve().parents[3] / "scripts/compress_trajectories.py",
    )
    compress = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compress)

    states = _generate(tmp_path / "run", "all_normal", seed0=11, n=2)
    gz_states = tmp_path / "gz" / "states"  # list_loose looks in `states/` dirs
    shutil.copytree(states, gz_states)
    plain = {p.name: p.read_bytes() for p in states.iterdir()}
    listed = compress.list_loose([str(gz_states)])
    assert len(listed) == len(plain) == 2 * 5
    assert {compress.compress_loose(p)["status"] for p in listed} == {"compressed"}
    assert {p.name: gzip.decompress(p.read_bytes()) for p in gz_states.iterdir()} == {
        f"{n}.gz": b for n, b in plain.items()
    }
    assert compress.compress_loose(listed[0])["status"] == "done"
    out = {}
    for name, src in (("plain", states), ("gz", gz_states)):
        assert pack.main(["--states", str(src), "--out", str(tmp_path / name)]) == 0
        out[name] = {p.name: p.read_bytes() for p in (tmp_path / name).iterdir() if p.is_file()}
    assert out["gz"] == out["plain"]
    assert any(n.endswith(".tar") for n in out["gz"])
