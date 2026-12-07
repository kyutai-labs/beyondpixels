import pytest
import torch
from torch import nn

from codec import video_codec
from codec.rae_codec import RAEEncoderOutputs
from codec.video_codec import (
    CodecLoss,
    CodecLossWeights,
    VideoCodec,
    VideoCodecConfig,
    _migrate_legacy_raev2_config,
)
from data.batch import Batch


def test_saved_codec_configs_validate():
    """The configs the paper's codecs were saved with still load: today's schema with the
    retired audio flag, and the pre-cleanup RAEv2 layout."""
    video = {"height": 288, "width": 512, "channels": 3, "timesteps": 20, "fps": 10}
    saved = {
        "encoder": {
            "latent_dim": 32,
            "rae_model": "dinov3_vitl16",
            "aggregation_layers": [11, 13, 15, 17, 19, 21, 23],
            "bottleneck": {"stride": 2, "noise_tau": 0.0},
            "compile_dino": True,
            "is_audio_model": False,
            "video": video,
        },
        "decoder": {
            "latent_dim": 32,
            "bottleneck": {"stride": 2},
            "patch_size": 16,
            "video": video,
        },
    }
    config = VideoCodecConfig.model_validate(saved)
    assert config.encoder.bottleneck.stride == config.decoder.bottleneck.stride == 2

    legacy = {
        "encoder": {
            "latent_dim": 32,
            "dino_model": "dinov3_vitl16",
            "bottleneck_noise_tau": 0.8,
            "bottleneck_stride": 2,
            "video": video,
        },
        "decoder": {"latent_dim": 32, "video": video},
    }
    config = VideoCodecConfig.model_validate(_migrate_legacy_raev2_config(legacy))
    assert config.encoder.rae_model == "dinov3_vitl16"
    assert config.encoder.bottleneck.noise_tau == 0.8
    assert config.decoder.patch_size == 16

    saved["encoder"]["is_audio_model"] = True
    with pytest.raises(ValueError, match="no audio codec"):
        VideoCodecConfig.model_validate(saved)


class TinyEncoder(nn.Module):
    """Stands in for the DINOv3 encoder: a strided conv to the latent grid, one feature map."""

    def __init__(self, config, require_dino_weights: bool = True):
        super().__init__()
        self.config = config
        s = 32 * config.bottleneck.stride // 2  # the RAE's 16 x stride
        self.proj = nn.Conv2d(3, config.latent_dim, kernel_size=s, stride=s)

    def get_downsampling_factors(self) -> tuple[int, int]:
        return 1, self.proj.stride[0]

    def forward(self, video: torch.Tensor) -> RAEEncoderOutputs:
        b = video.shape[0]
        z = self.proj(video.flatten(0, 1)).unflatten(0, (b, -1))
        return RAEEncoderOutputs(z=z, dino_features=None)


def tiny_codec(monkeypatch) -> VideoCodec:
    monkeypatch.setattr(video_codec, "RAEEncoder", TinyEncoder)
    torch.manual_seed(0)
    video = {"height": 64, "width": 64, "timesteps": 4, "fps": 20}
    config = VideoCodecConfig.model_validate(
        {
            "encoder": {"latent_dim": 4, "rae_model": "dinov3_vitb16", "video": video},
            "decoder": {
                "latent_dim": 4,
                "patch_size": 16,
                "vit_width": 32,
                "vit_depth": 2,
                "vit_num_heads": 2,
                "video": video,
            },
        }
    )
    codec = VideoCodec(config)
    for p in codec.parameters():
        torch.nn.init.normal_(p, std=0.1)
    return codec


def _tiny_vit_decoder():
    from codec.vit_layers import StridedConvBottleneckConfig, ViTDecoderConfig, ViTVideoDecoder
    from ml_utils.utils import ImageConfig

    torch.manual_seed(0)
    config = ViTDecoderConfig(
        video=ImageConfig(height=32, width=32, timesteps=6, fps=20),
        latent_dim=4,
        patch_size=16,
        bottleneck=StridedConvBottleneckConfig(stride=2),
        vit_width=32,
        vit_depth=2,
        vit_num_heads=2,
        layerscale_init=1.0,
    )
    decoder = ViTVideoDecoder(config).eval()
    for p in decoder.parameters():  # zero-init heads would hide any cache bug
        torch.nn.init.normal_(p, std=0.1)
    return decoder


def test_vit_decoder_streaming_matches_joint_decode():
    """Frame-by-frame decode through the temporal kv-cache is the causal joint decode: the
    cache stores unrotated keys, positions count from the cache start."""
    decoder = _tiny_vit_decoder()
    z = torch.randn(2, 6, 4, 1, 1)  # /32 latent of a 32x32 frame; stride-2 lift -> 2x2 ViT grid
    with torch.no_grad():
        joint = decoder(z)
        prompt, caches = decoder.forward_streaming(z[:, :2], None, return_kv=True)
        frames = [prompt]
        for t in range(2, 6):
            frame, new = decoder.forward_streaming(z[:, t : t + 1], caches, return_kv=True)
            frames.append(frame)
            caches = [
                None if c is None else (torch.cat([c[0], n[0]], 1), torch.cat([c[1], n[1]], 1))
                for c, n in zip(caches, new)
            ]
    streamed = torch.cat(frames, dim=1)
    assert streamed.shape == joint.shape == (2, 6, 3, 32, 32)
    assert torch.allclose(streamed, joint, atol=1e-5), (streamed - joint).abs().max()


def test_vit_decoder_windowed_cache_matches_windowed_joint_decode():
    """A cache holding exactly the frames of a joint decode reproduces its last frame: the
    window semantics only diverge once cached frames carry a past the window can't see."""
    decoder = _tiny_vit_decoder()
    z = torch.randn(1, 5, 4, 1, 1)
    with torch.no_grad():
        joint_last = decoder(z[:, 1:])[:, -1]  # window of 4 frames decoded jointly
        _, caches = decoder.forward_streaming(z[:, 1:4], None, return_kv=True)
        frame, _ = decoder.forward_streaming(z[:, 4:5], caches, return_kv=True)
    assert torch.allclose(frame[:, 0], joint_last, atol=1e-5)


def test_auto_weight_matches_autograd(monkeypatch):
    """The closed-form adaptive weights (last-layer gradients from the gradient at the decoded
    video, then backward_total) give the factor and parameter gradients that autograd.grad per
    term at the decoder's output head gives."""
    codec = tiny_codec(monkeypatch)
    weights = CodecLossWeights(
        loss_mse=0.0,
        loss_mae=1.0,
        loss_lpips_perceptual=1.0,
        lpips_perceptual_frame_frac=1.0,
        auto_weight=True,
    )
    loss = CodecLoss(weights)
    loss.bind_decoder(codec.decoder)
    batch = Batch(video=torch.randint(0, 256, (2, 4, 3, 64, 64), dtype=torch.uint8))

    outputs = codec(batch.clone())
    losses = loss(outputs)
    loss.backward_total(losses, outputs)
    grads = [p.grad.clone() for p in codec.decoder.parameters()]
    factor = losses["loss_lpips_perceptual_auto_w"]

    codec.zero_grad()
    reference = CodecLoss(weights)  # unbound: plain autograd, no adaptive weights
    outputs = codec(batch.clone())
    terms = reference(outputs)
    last = codec.decoder.last_layer_weight
    g_mae, g_lpips = (
        torch.autograd.grad(terms[k], last, retain_graph=True)[0]
        for k in ("loss_mae", "loss_lpips_perceptual")
    )
    expected = (g_mae.norm() / (g_lpips.norm() + 1e-6)).clamp(0, weights.max_auto_weight)
    (terms["loss_mae"] + expected.detach() * terms["loss_lpips_perceptual"]).backward()

    assert factor > 0
    torch.testing.assert_close(factor, expected, rtol=1e-4, atol=0)
    for ga, p in zip(grads, codec.decoder.parameters()):
        torch.testing.assert_close(ga, p.grad, rtol=1e-4, atol=1e-6)


def test_precomputed_latents_skip_the_encoder(monkeypatch):
    """A batch carrying the frozen encoder's latents decodes to exactly what encoding the video
    would have produced, so the decoder-only recipe trains on the same z."""
    codec = tiny_codec(monkeypatch).eval()
    batch = Batch(video=torch.randint(0, 256, (2, 4, 3, 64, 64), dtype=torch.uint8))
    with torch.no_grad():
        encoded = codec(batch.clone())
        precomputed = batch.clone()
        precomputed.latents = encoded.z
        from_latents = codec(precomputed)
    torch.testing.assert_close(from_latents.z, encoded.z)
    torch.testing.assert_close(from_latents.output_video, encoded.output_video)


def test_save_and_load(monkeypatch, tmp_path):
    from omegaconf import OmegaConf

    codec = tiny_codec(monkeypatch)
    config = {"model": {"architecture": {"config": codec.config.model_dump()}}}
    OmegaConf.save(OmegaConf.create(config), tmp_path / VideoCodec.CONFIG_FILENAME)
    codec.save_checkpoint(tmp_path / "checkpoint.pth", extra_data={"latent_mean_std": [0.5, 2.0]})
    loaded = VideoCodec.load_from_checkpoint(tmp_path / "checkpoint.pth")
    assert loaded.info_from_checkpoint == {"latent_mean_std": [0.5, 2.0]}
    for a, b in zip(codec.state_dict().values(), loaded.state_dict().values()):
        assert torch.equal(a, b)
