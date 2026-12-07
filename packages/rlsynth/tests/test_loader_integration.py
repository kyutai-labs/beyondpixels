"""RoLeSynth shards through the transition model's own loader (needs the repo's uv env).

The engine is stdlib-only; this one test reaches across into `data.unified_dataset`, so it is
skipped when torch / the data package are not importable.
"""

from __future__ import annotations

import gzip
import tarfile
from pathlib import Path

import pytest

pytest.importorskip("torch")
unified = pytest.importorskip("data.unified_dataset")

from rlsynth.shards import pack  # noqa: E402
from rlsynth.sim.run import generate_many  # noqa: E402
from rlsynth.world_profile import variants  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
ABILITY_KEYS = REPO / "packages/training/config/actions/rocket_league_v3_abilities.yaml"


def test_unified_loader_reads_packed_matches(tmp_path):
    import yaml

    states = tmp_path / "states"
    generate_many(
        str(states),
        world=variants.load("ground_truth"),
        game_profile="zoo2_lobby",
        n=2,
        duration_s=8.0,
        seed0=3,
        end_on_overtime=False,
    )
    assert (
        pack.main(["--states", str(states), "--out", str(tmp_path / "shards"), "--workers", "2"])
        == 0
    )

    keys = yaml.safe_load(ABILITY_KEYS.read_text())["valid_keys"]
    loader = unified.create_unified_dataloader(
        index_path=tmp_path / "shards" / "index.json",
        modalities=["states", "actions"],
        num_frames=40,
        target_fps=20,
        action_target_fps=20,
        valid_keys=keys,
        n_players=4,
        exclude_physical_states=["cars.is_local"],
        omit_replays=True,  # a no-op on synthetic data: nothing is replay-marked
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )
    batches = list(loader)
    # 8 s at 20 fps = 160 frames -> 4 windows of 40 per match, 2 matches
    assert len(batches) == 8
    batch, meta = batches[0]
    # One match-level state stream, every perspective's actions beside it
    assert batch.physical_states.shape[:2] == (1, 40)
    assert not batch.physical_states.isnan().any()
    assert batch.actions.key_presses.shape[0] == 4 and batch.actions.key_presses.shape[-1] == 21
    assert batch.actions.key_presses.sum() > 0
    assert {m.key for m in meta} == {"synthetic-zoo2_lobby_game_0003"}  # the match id


def test_gzipped_physics_loads_bit_identical(tmp_path):
    """v7 packs `<key>.physics.gz`; the loader must turn it into exactly the tensors the plain
    `<key>.physics` member gives, states and actions alike."""
    import torch
    import yaml

    states = tmp_path / "states"
    generate_many(
        str(states),
        world=variants.load("ground_truth"),
        game_profile="all_normal",
        n=2,
        duration_s=6.0,
        seed0=5,
    )
    keys = yaml.safe_load(ABILITY_KEYS.read_text())["valid_keys"]
    loaded = {}
    for name, extra in (("plain", ["--plain"]), ("gz", [])):
        out = tmp_path / name
        assert pack.main(["--states", str(states), "--out", str(out), *extra]) == 0
        members = set()
        for t in out.glob("*.tar"):
            with tarfile.open(t) as tar:
                members |= set(tar.getnames())
        assert any(m.endswith(".physics" if name == "plain" else ".physics.gz") for m in members)
        loader = unified.create_unified_dataloader(
            index_path=out / "index.json",
            modalities=["states", "actions"],
            num_frames=40,
            target_fps=20,
            valid_keys=keys,
            n_players=4,
            exclude_physical_states=["cars.is_local"],
            batch_size=1,
            shuffle=False,
            num_workers=0,
        )
        loaded[name] = [(b.physical_states, b.actions.key_presses) for b, _ in loader]
    assert len(loaded["gz"]) == len(loaded["plain"]) == 6
    for (s_gz, k_gz), (s_pl, k_pl) in zip(loaded["gz"], loaded["plain"], strict=True):
        assert torch.equal(s_gz, s_pl) and torch.equal(k_gz, k_pl)


def test_compress_trajectories_in_place_loads_identical(tmp_path):
    """scripts/compress_trajectories.py rewrites a plain (v6) shard in place: `.physics` becomes
    `.physics.gz`, every other member keeps its bytes and its place, the loader returns the
    same tensors, and a second pass is a no-op."""
    import importlib.util

    import torch
    import yaml

    spec = importlib.util.spec_from_file_location(
        "compress_trajectories", REPO / "scripts/compress_trajectories.py"
    )
    compress = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compress)

    states = tmp_path / "states"
    generate_many(
        str(states),
        world=variants.load("ground_truth"),
        game_profile="all_normal",
        n=2,
        duration_s=6.0,
        seed0=7,
    )
    out = tmp_path / "shards"
    assert pack.main(["--states", str(states), "--out", str(out), "--plain"]) == 0
    keys = yaml.safe_load(ABILITY_KEYS.read_text())["valid_keys"]

    def load():
        loader = unified.create_unified_dataloader(
            index_path=out / "index.json",
            modalities=["states", "actions"],
            num_frames=40,
            target_fps=20,
            valid_keys=keys,
            n_players=4,
            exclude_physical_states=["cars.is_local"],
            batch_size=1,
            shuffle=False,
            num_workers=0,
        )
        return [(b.physical_states, b.actions.key_presses) for b, _ in loader]

    def members(t):
        with tarfile.open(t) as tar:
            return [(m.name, tar.extractfile(m).read()) for m in tar.getmembers()]

    before = load()
    [shard] = out.glob("*.tar")
    plain = members(shard)
    assert compress.compress_one(str(shard))["status"] == "compressed"
    packed = members(shard)
    assert [n for n, _ in packed] == [n + ".gz" if n.endswith(".physics") else n for n, _ in plain]
    for (n, a), (_, b) in zip(plain, packed, strict=True):
        assert (gzip.decompress(b) if n.endswith(".physics") else b) == a
    assert not list(out.glob(".*compress-tmp"))
    after = load()
    assert len(after) == len(before) == 6
    for (s_a, k_a), (s_b, k_b) in zip(after, before, strict=True):
        assert torch.equal(s_a, s_b) and torch.equal(k_a, k_b)
    assert compress.compress_one(str(shard))["status"] == "done"
