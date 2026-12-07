"""training.hub: the released checkpoints resolve through the repos' manifests, offline.

The Hub is replaced by a fake: each fake repo is a directory holding manifest.json and the
release layout (huggingface.co/kyutai/{SCWM,DSWM,VWM}), which `_download` / `_snapshot` serve.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pytest

from training import checkpoints, hub

PWM_CONFIG = "physical_world_model_config.yaml"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(root: Path, path: str, data: bytes) -> str:
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(data)
    return _sha(data)


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    """Two fake repos with a manifest each; returns {repo: its directory}."""
    repos = {"kyutai/SCWM": tmp_path / "SCWM", "kyutai/DSWM": tmp_path / "DSWM"}
    scwm, dswm = repos.values()

    def model(name, path, code_key, config=None):
        """A `models` entry as the release writes it: the folder, its weights' sha256 and
        every file's."""
        files = {
            "checkpoint.pth": {
                "sha256": _write(scwm_or[path], f"{path}/checkpoint.pth", path.encode())
            }
        }
        if config:
            files[config] = {"sha256": _write(scwm_or[path], f"{path}/{config}", b"model: {}\n")}
        return name, {
            "path": path,
            "code_key": code_key,
            "sha256": files["checkpoint.pth"]["sha256"],
            "files": files,
        }

    def file(path, data):
        return path, {"path": path, "sha256": _write(scwm, path, data), "group": "x"}

    scwm_or = defaultdict(lambda: scwm, {"rocket_league/dswm-1B": dswm})
    manifests = {
        "kyutai/SCWM": {
            "repo": "kyutai/SCWM",
            "models": dict(
                [
                    model(
                        "scwm_rl_transition",
                        "rocket_league/transition-310M",
                        "transition_tf_delta",
                        PWM_CONFIG,
                    ),
                    model("codec_rl", "codecs/rocket_league/codec", "codec"),
                    model("scwm_vz_transition", "vizdoom/transition-310M", "vizdoom/transition"),
                    model(
                        "scwm_vz_ladder_w256",
                        "vizdoom/ladder/transition-w256-20M",
                        "vizdoom/transition_ladder_w256",
                    ),
                ]
            ),
            "files": dict(
                [
                    file("ball_tracker.pt", b"tracker"),
                    file("stats/physical_state_stats_v7.safetensors", b"stats"),
                    file("rocket_league/rl_policies/w256_s0.pt", b"p0"),
                    file("rocket_league/rl_policies/w256_s1.pt", b"p1"),
                ]
            ),
        },
        "kyutai/DSWM": {
            "repo": "kyutai/DSWM",
            "models": dict([model("dswm_rl", "rocket_league/dswm-1B", "dswm_rel_rope")]),
            "files": {},
        },
    }
    for repo, root in repos.items():
        (root / "manifest.json").write_text(json.dumps(manifests[repo]))

    calls = {"snapshot": [], "sha": 0}

    def download(repo, filename):
        return repos[repo] / filename

    def snapshot(repo, path):
        calls["snapshot"].append((repo, path))
        return repos[repo]

    real_sha = hub.sha256

    def counting_sha(path, chunk=1 << 24):
        calls["sha"] += 1
        return real_sha(path, chunk)

    monkeypatch.setattr(hub, "_download", download)
    monkeypatch.setattr(hub, "_snapshot", snapshot)
    monkeypatch.setattr(hub, "sha256", counting_sha)
    monkeypatch.setattr(hub, "_marker_dir", lambda: tmp_path / "markers")
    monkeypatch.setenv("PAPER_HF_REPOS", ",".join(repos))
    monkeypatch.delenv("CKPT_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    hub.manifest.cache_clear()
    yield {"repos": repos, "calls": calls}
    hub.manifest.cache_clear()


def test_resolves_a_folder_from_its_repo(fake_hub):
    path = hub.resolve("transition_tf_delta")
    assert path == fake_hub["repos"]["kyutai/SCWM"] / "rocket_league/transition-310M"
    assert fake_hub["calls"]["snapshot"] == [("kyutai/SCWM", "rocket_league/transition-310M")]
    assert hub.resolve("dswm_rel_rope").parent.parent.name == "DSWM"
    # the manifest's own name for a model is a key too
    assert hub.resolve("scwm_rl_transition") == path


def test_sha256_is_checked_once(fake_hub):
    hub.resolve("transition_tf_delta")
    hub.resolve("transition_tf_delta")
    assert fake_hub["calls"]["sha"] == 2  # the weights and the config, once each


def test_a_corrupt_download_fails(fake_hub):
    root = fake_hub["repos"]["kyutai/SCWM"]
    (root / "rocket_league/transition-310M/checkpoint.pth").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="sha256"):
        hub.resolve("transition_tf_delta")


def test_a_file_changed_after_its_check_is_checked_again(fake_hub, tmp_path):
    hub.resolve("codec")
    marker = next((tmp_path / "markers").glob("*[0-9a-f]"))
    marker.write_text("/somewhere/else")
    hub.resolve("codec")
    assert fake_hub["calls"]["sha"] == 2


def test_folders_of_standalone_files(fake_hub):
    folder = hub.resolve("rl_policies/reach")  # = rocket_league/rl_policies
    assert folder == hub.resolve("rocket_league/rl_policies")
    assert sorted(p.name for p in folder.iterdir()) == ["w256_s0.pt", "w256_s1.pt"]
    assert fake_hub["calls"]["sha"] == 2
    assert hub.resolve_ref("hf:rl_policies/reach/w256_s1.pt").read_bytes() == b"p1"


def test_references_pick_the_longest_key(fake_hub):
    root = fake_hub["repos"]["kyutai/SCWM"]
    assert hub.resolve_ref("hf:vizdoom/transition_ladder_w256") == (
        root / "vizdoom/ladder/transition-w256-20M"
    )
    assert hub.resolve_ref("hf:vizdoom/transition/checkpoint.pth") == (
        root / "vizdoom/transition-310M/checkpoint.pth"
    )
    assert hub.resolve_ref("hf:ball_tracker.pt") == root / "ball_tracker.pt"


def test_unknown_key_lists_the_release(fake_hub):
    with pytest.raises(LookupError, match="transition_tf_delta"):
        hub.resolve("transition_tf_abs")


def test_resolve_checkpoint_and_find_config(fake_hub):
    ckpt = checkpoints.resolve_checkpoint("hf:transition_tf_delta")
    assert ckpt.name == "checkpoint.pth" and ckpt.parent.name == "transition-310M"
    assert checkpoints.find_config(ckpt, PWM_CONFIG).parent == ckpt.parent
    assert checkpoints.checkpoint_step(ckpt) is None
    assert checkpoints.checkpoint_name(ckpt) == "transition-310M"


def test_saved_config_paths_resolve_to_the_release(fake_hub):
    # A sanitised config says ${oc.env:CKPT_ROOT,checkpoints}/codec: with CKPT_ROOT unset and
    # no ./checkpoints, that is the released codec.
    root = fake_hub["repos"]["kyutai/SCWM"]
    assert hub.release_ref("checkpoints/codec") == "hf:codec"
    assert checkpoints.resolve_checkpoint("checkpoints/codec") == (
        root / "codecs/rocket_league/codec/checkpoint.pth"
    )


def test_stats_by_name(fake_hub):
    root = fake_hub["repos"]["kyutai/SCWM"]
    missing = "data/role_multi_physics_merged/physical_state_stats_v7.safetensors"
    assert hub.resolve_path(missing) == root / "stats/physical_state_stats_v7.safetensors"
    # Unknown names and existing files are left alone.
    assert hub.resolve_path("data/other.safetensors") == Path("data/other.safetensors")
    Path("mine.safetensors").write_bytes(b"x")
    assert hub.resolve_path("mine.safetensors") == Path("mine.safetensors")


def test_local_paths_are_not_release_references(fake_hub, tmp_path):
    (tmp_path / "runs/x").mkdir(parents=True)
    assert hub.release_ref(tmp_path / "runs/x") is None
    assert hub.release_ref("runs/missing") is None
    assert hub.release_ref("https://wandb.ai/e/p/runs/abc") is None


def test_ckpt_root_comes_first(fake_hub, tmp_path, monkeypatch):
    local = tmp_path / "release"
    _write(local, "transition_tf_delta/checkpoint.pth", b"local")
    monkeypatch.setenv("CKPT_ROOT", str(local))
    hub.manifest.cache_clear()
    assert hub.resolve("transition_tf_delta") == local / "transition_tf_delta"
    assert checkpoints.resolve_checkpoint("hf:transition_tf_delta") == (
        local / "transition_tf_delta/checkpoint.pth"
    )
    assert fake_hub["calls"]["snapshot"] == []
    # A key missing from CKPT_ROOT still comes from the Hub, also as a $CKPT_ROOT/<key> path.
    root = fake_hub["repos"]["kyutai/SCWM"]
    assert checkpoints.resolve_checkpoint(f"{local}/codec") == (
        root / "codecs/rocket_league/codec/checkpoint.pth"
    )


def test_a_key_in_two_repos_fails(fake_hub):
    dswm = fake_hub["repos"]["kyutai/DSWM"]
    (dswm / "manifest.json").write_text(
        json.dumps({"models": {"codec_rl": {"path": "x", "code_key": "codec", "sha256": "0"}}})
    )
    with pytest.raises(ValueError, match="codec"):
        hub.manifest()


def test_private_repo_error_names_hf_token(monkeypatch):
    import huggingface_hub

    def denied(*args, **kwargs):
        raise PermissionError("401 Unauthorized")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", denied)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        hub._download("kyutai/SCWM", "manifest.json")


def test_paper_sweeps_reference_the_release(monkeypatch):
    import importlib
    import sys

    pytest.importorskip("launcheon")
    monkeypatch.delenv("CKPT_ROOT", raising=False)
    monkeypatch.delenv("PAPER_CKPTS", raising=False)
    sweeps = Path(__file__).resolve().parents[3] / "sweeps" / "paper"
    monkeypatch.syspath_prepend(str(sweeps))
    sys.modules.pop("_paper", None)
    paper = importlib.import_module("_paper")
    assert paper.checkpoint("transition_tf_delta") == "hf:transition_tf_delta"
    assert paper.checkpoint("vwm") == "hf:vwm_seed91011"
    assert paper.CODEC == "hf:codec"
    sys.modules.pop("_paper", None)
