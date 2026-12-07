import urllib.request

import pytest
import torch

from codec import dino_loss


def test_dinov3_loads_from_the_hub_cache_without_the_network(tmp_path, monkeypatch):
    """With the repo in the hub cache, model load never asks github.com (a 504 there used to
    kill every rank of an eval at start-up)."""
    repo = tmp_path / "facebookresearch_dinov3_main"
    repo.mkdir()
    (repo / "hubconf.py").write_text(
        "import torch\n\ndef dinov3_vitb16(pretrained=True, **kwargs):\n"
        "    return torch.nn.Linear(2, 2, bias=pretrained)\n"
    )
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))

    def offline(*args, **kwargs):
        raise AssertionError("network access at model load")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    monkeypatch.setattr(torch.hub, "urlopen", offline, raising=False)
    model = dino_loss.load_dinov3("dinov3_vitb16", pretrained=False)
    assert isinstance(model, torch.nn.Linear) and model.bias is None


def test_dinov3_falls_back_to_github_without_a_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    calls = []
    monkeypatch.setattr(torch.hub, "load", lambda **kwargs: calls.append(kwargs))
    dino_loss.load_dinov3("dinov3_vitb16", pretrained=False)
    assert calls[0]["source"] == "github"
    assert calls[0]["repo_or_dir"] == "facebookresearch/dinov3"


@pytest.fixture(autouse=True)
def _restore_sys_path(monkeypatch):
    """source="local" puts the repo on sys.path while loading its hubconf."""
    import sys

    monkeypatch.setattr(sys, "path", list(sys.path))
