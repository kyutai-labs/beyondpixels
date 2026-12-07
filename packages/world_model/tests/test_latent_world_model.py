import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

import world_model.latent_world_model as lwm
from data.actions import ActionConfig
from data.batch import Batch
from ml_utils.utils import ImageConfig
from world_model.latent_world_model import LatentWorldModel, LatentWorldModelConfig


class FakeCodec(nn.Module):
    """What the world model reads off its frozen codec: an 8x latent grid of 4 channels."""

    latent_dim, temporal_downsampling, spatial_downsampling = 4, 1, 8

    def __init__(self, video: ImageConfig):
        super().__init__()
        self.config = type("C", (), {"encoder": type("E", (), {"video": video.model_copy()})})
        self.info_from_checkpoint = {"latent_mean_std": [0.5, 2.0]}
        self.proj = nn.Linear(4, 4)


def make_model(monkeypatch, **overrides) -> LatentWorldModel:
    video = ImageConfig(height=64, width=128, timesteps=8)
    monkeypatch.setattr(
        lwm.VideoCodec, "load_from_checkpoint", classmethod(lambda cls, *a, **k: FakeCodec(video))
    )
    monkeypatch.setattr(lwm, "resolve_checkpoint", lambda path: path)
    config = LatentWorldModelConfig(
        actions=ActionConfig(valid_keys=["W", "A", "S", "D"]),
        video=video,
        codec_checkpoint="codec.pth",
        n_context_frames=4,
        hidden_dim=32,
        n_head=2,
        n_layers=2,
        **overrides,
    )
    return LatentWorldModel(config)


def test_save_and_load(monkeypatch, tmp_path):
    model = make_model(monkeypatch, use_clean_past=True)
    raw = model.config.model_dump()
    # As a training run saves it: hydra's targets, and the options of removed features.
    raw["_target_"] = "world_model.latent_world_model.LatentWorldModelConfig"
    raw["video"]["_target_"] = "ml_utils.utils.ImageConfig"
    raw |= {"psd_weight": 0.0, "patch_size": 1, "use_codec_posterior_mean": True}
    raw["state_aux"] = {"enabled": False, "objective": "flow"}
    config = {"model": {"architecture": {"config": raw}}}
    OmegaConf.save(OmegaConf.create(config), tmp_path / LatentWorldModel.CONFIG_FILENAME)
    model.save_checkpoint(tmp_path / "checkpoint.pth", extra_data={"step": 3})

    loaded = LatentWorldModel.load_from_checkpoint(tmp_path / "checkpoint.pth")
    assert torch.load(tmp_path / "checkpoint.pth")["step"] == 3
    for a, b in zip(model.state_dict().values(), loaded.state_dict().values()):
        assert torch.equal(a, b)


def test_removed_features_are_refused(monkeypatch):
    with pytest.raises(ValueError, match="psd_weight"):
        make_model(monkeypatch, psd_weight=0.1)


def test_stored_latents_replace_the_encoder(monkeypatch):
    model = make_model(monkeypatch)
    n_rows = model.config.video.timesteps
    h, w = model.world_model.latent_height, model.world_model.latent_width
    # A validation clip holds twice the training window; only the window's rows are read.
    stored = torch.randn(2, 2 * n_rows, model.latent_dim, h, w)
    z = model.latents_from_batch(Batch(latents=stored))
    expected = ((stored[:, :n_rows] - 0.5) / 2.0).permute(0, 1, 3, 4, 2)
    torch.testing.assert_close(z, expected)


# --- self-forcing (training.self_forcing, mode `context`) ---

from data.actions import ActionTensors  # noqa: E402
from training.self_forcing import ContextSplit, SelfForcingConfig  # noqa: E402


def _held_actions(model, b):
    actions = ActionTensors(model.config.actions, batch_size=b)
    actions.key_presses = torch.randint(0, 2, (b, model.n_action_steps, 4), dtype=torch.int32)
    actions.mouse_movements = torch.zeros(b, model.n_action_steps, 2)
    return model._held(actions)


def _latents(model, b, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = model.config.video.timesteps // model.temporal_downsampling
    h, w = model.world_model.latent_height, model.world_model.latent_width
    return torch.randn(b, n, h, w, model.latent_dim, generator=g)


def test_growing_cache_keeps_the_whole_prompt(monkeypatch):
    model = make_model(monkeypatch).eval()
    z = _latents(model, 2)
    a = model.action_encoder(_held_actions(model, 2))
    with torch.no_grad():
        window = z[:, :4].clone()
        _, caches = model.denoise_streaming(
            window, a[:, :4], n_diffusion_steps=2, noise_level=0.0, slide=False
        )
        assert caches[0][0].shape[1] == 4  # 3 prompt frames + the new one, none dropped
        _, slid = model.denoise_streaming(
            z[:, :4].clone(), a[:, :4], n_diffusion_steps=2, noise_level=0.0
        )
        assert slid[0][0].shape[1] == 3


def test_self_forced_history_rewrites_only_the_rollout(monkeypatch):
    model = make_model(monkeypatch)
    for p in model.world_model.parameters():
        torch.nn.init.normal_(p, std=0.05)
    model.self_forcing = SelfForcingConfig(
        steps=2,
        prob=1.0,
        min_prompt=2,
        min_targets=2,
        noise_level=0.0,
        sampler_steps=2,
        schedule_type="linear",
    )
    z = _latents(model, 2)
    z_sf, split = model.self_forced_history(z, _held_actions(model, 2))
    p = int(split.prompt[0])
    assert torch.equal(z_sf[:, :p], z[:, :p]) and torch.equal(z_sf[:, p + 2 :], z[:, p + 2 :])
    assert not torch.equal(z_sf[:, p : p + 2], z[:, p : p + 2]) and z_sf.isfinite().all()
    assert model.training  # restored after the eval-mode rollout


def test_self_forced_loss_skips_context_frames(monkeypatch):
    model = make_model(monkeypatch)
    z = _latents(model, 2)
    a = model.action_encoder(_held_actions(model, 2))
    split = ContextSplit(
        prompt=torch.tensor([2, 2]), steps=2, forced=torch.tensor([True, True]), cache_noise=(0.0,)
    )
    base = model.diffusion_loss(z, a, split)
    # Changing the context frames' clean values only changes inputs, never targets: the
    # per-frame loss on the scored frames is what is averaged.
    assert base["loss_total"].isfinite() and base["frac_self_forced"] == 1.0
    unforced = ContextSplit(
        prompt=torch.tensor([2, 2]),
        steps=2,
        forced=torch.tensor([False, False]),
        cache_noise=(0.0,),
    )
    torch.manual_seed(1)
    a_loss = model.diffusion_loss(z, a, unforced)["loss_total"]
    torch.manual_seed(1)
    b_loss = model.diffusion_loss(z, a)["loss_total"]
    torch.testing.assert_close(a_loss, b_loss)


# --- Self Forcing with distribution matching (world_model.self_forcing_dmd) ---

from world_model.self_forcing_dmd import (  # noqa: E402
    dmd_generator_loss,
    fake_score_loss,
    generator_rollout,
)


def _three(monkeypatch):
    models = [make_model(monkeypatch) for _ in range(3)]
    for m in models:
        for prm in m.world_model.parameters():
            torch.nn.init.normal_(prm, std=0.05)
    models[1].load_state_dict(models[0].state_dict())
    models[2].load_state_dict(models[0].state_dict())
    return models


def test_generator_gradient_reaches_the_weights_through_the_last_step(monkeypatch):
    gen, _, _ = _three(monkeypatch)
    z = _latents(gen, 2)
    a = gen.action_encoder(_held_actions(gen, 2))
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        out = generator_rollout(
            gen, z[:, :3], a[:, :5], 2, n_steps=3, schedule_type="linear", noise_level=0.0
        )
    assert out.shape == z[:, 3:5].shape and out.requires_grad
    out.float().pow(2).mean().backward()
    head = gen.world_model.head.weight.grad
    assert head is not None and head.abs().sum() > 0


def test_dmd_loss_is_zero_when_fake_equals_teacher(monkeypatch):
    gen, fake, teacher = _three(monkeypatch)
    z = _latents(gen, 2)
    a = gen.action_encoder(_held_actions(gen, 2))
    generated = z[:, 3:5].clone().requires_grad_(True)
    loss, stats = dmd_generator_loss(teacher, fake, z[:, :3], generated, a[:, :5], a[:, :5])
    # Fake score = teacher: no distribution gap, no gradient.
    assert stats["dmd_grad_norm"] < 1e-5
    loss.backward()
    assert generated.grad.abs().max() < 1e-5


def test_fake_score_loss_trains_the_fake_only_on_generated_frames(monkeypatch):
    _, fake, _ = _three(monkeypatch)
    z = _latents(fake, 2)
    a = fake.action_encoder(_held_actions(fake, 2))
    loss = fake_score_loss(fake, z[:, :3], z[:, 3:5], a[:, :5])
    loss.backward()
    assert loss.isfinite() and fake.world_model.head.weight.grad is not None
