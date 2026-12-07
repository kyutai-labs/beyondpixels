from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from data import unified_dataset
from data.unified_dataset import ClipListDataset
from neural_renderer import metrics
from neural_renderer.metrics import FVD_CLIP_FRAMES, I3D_RESOLUTION, fvd_clips, update_slices
from training.distributed_utils import DistributedSettings
from training.validation.frechet import SlicedFrechetMetric


def test_fvd_clips_cuts_windows_and_scales():
    video = torch.rand(2, 2 * FVD_CLIP_FRAMES + 5, 3, 36, 64)
    clips = fvd_clips(video)
    assert clips.shape == (4, 3, FVD_CLIP_FRAMES, *I3D_RESOLUTION)
    assert clips.min() >= -1 and clips.max() <= 1
    # The second window of the first video is the first video's frames 16..31, in order.
    first = fvd_clips(video[:1, FVD_CLIP_FRAMES : 2 * FVD_CLIP_FRAMES])
    torch.testing.assert_close(clips[1], first[0])


def test_update_slices_files_each_window_of_each_clip():
    """Per-frame features (b * t, F) batch-major: window i of the curve holds frames
    [i * L, (i + 1) * L) of every clip, and the pooled statistics are all the frames."""
    b, t, window, dim = 3, 12, 4, 2
    frame = torch.arange(t, dtype=torch.float32)
    real = torch.stack([frame, torch.zeros(t)], -1).expand(b, t, dim).flatten(0, 1)
    gen = real + 100
    metric = SlicedFrechetMetric(dim, num_slices=t // window)
    update_slices(metric, real, gen, b, window)
    for i, gaussian in enumerate(metric.target):
        assert int(gaussian.n) == b * window
        expected = sum(range(i * window, (i + 1) * window)) * b
        assert gaussian.sum_x[0].item() == expected
        assert metric.pred[i].sum_x[0].item() == expected + 100 * b * window


class _Windows:
    """Stands in for a UnifiedDataset: a window is just its (key, start)."""

    def load_window(self, key: str, start: int) -> dict:
        return {"metadata": SimpleNamespace(key=key, frame_indices=[start])}


def _rank_pass(monkeypatch, clips, rank: int, world_size: int, num_workers: int):
    """(clips of each batch, the noise it was rolled out with) for one rank's metrics pass."""
    settings = DistributedSettings(device=0, rank=rank, world_size=world_size)
    monkeypatch.setattr(unified_dataset, "get_distributed_settings", lambda: settings)
    monkeypatch.setattr(metrics, "get_distributed_settings", lambda: settings)
    loader = DataLoader(
        ClipListDataset(_Windows(), clips, batch_size=3),
        batch_size=3,
        num_workers=num_workers,
        collate_fn=lambda items: (None, [item["metadata"] for item in items]),
    )
    recorded = metrics.RecordedClips(loader, seed=1)
    out = [
        (tuple((m.key, m.frame_indices[0]) for m in metadata), torch.randn(4).tolist())
        for _, metadata in recorded
    ]
    return out, recorded


def test_clip_list_batches_and_noise_do_not_depend_on_the_world_size(monkeypatch):
    """240 clips: global batch b is clips[3b : 3b + 3] and samples under batch_seed(1, b),
    on 8 ranks as on 16 - so the metrics of a pass are the same at either world size."""
    clips = [(f"rec{i // 7}", 80 * i) for i in range(240)]
    passes = {}
    for world_size, num_workers in ((8, 0), (16, 2)):
        batches = {}
        for rank in range(world_size):
            out, _ = _rank_pass(monkeypatch, clips, rank, world_size, num_workers)
            assert len(out) == 80 // world_size
            batches.update(out)
        passes[world_size] = batches
    assert passes[8] == passes[16]
    expected = {tuple(clips[3 * b : 3 * b + 3]): metrics.batch_seed(1, b) for b in range(80)}
    assert set(passes[8]) == set(expected)
    for batch, noise in passes[8].items():
        torch.manual_seed(expected[batch])
        assert noise == torch.randn(4).tolist()


def test_recorded_clips_gather_back_into_list_order(monkeypatch):
    clips = [(f"rec{i}", i) for i in range(48)]
    per_rank = [_rank_pass(monkeypatch, clips, r, 8, 0)[1].local for r in range(8)]
    monkeypatch.setattr(metrics.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(metrics.dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(
        metrics.dist, "all_gather_object", lambda out, local: out.__setitem__(slice(None), per_rank)
    )
    recorded = metrics.RecordedClips([], seed=0)
    assert recorded.gathered() == [list(c) for c in clips]


def test_check_protocol_requires_per_batch_seeding():
    cfg = OmegaConf.create({"metrics": {"seeding": "per_rank"}, "dataset": {}})
    with pytest.raises(AssertionError, match="seeding"):
        metrics.check_protocol(cfg, OmegaConf.create({}))


def test_check_protocol_lets_a_model_append_arena_tokens():
    cfg = metrics.eval_config("test")
    model = OmegaConf.create(
        {"dataset": {k: cfg.dataset.get(k) for k in ("test_webdataset_index", "omit_replays")}}
    )
    model.dataset.maps = [*cfg.dataset.maps, "rlsynth", "unknown"]
    metrics.check_protocol(cfg, model)  # extra tokens after the protocol's arenas are fine
    model.dataset.maps = ["cs_p", *[m for m in cfg.dataset.maps if m != "cs_p"]]
    with pytest.raises(AssertionError, match="dataset.maps"):
        metrics.check_protocol(cfg, model)  # reordered arenas would mislabel test clips
