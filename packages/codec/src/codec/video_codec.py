"""The frozen video codec every video model shares: a DINOv3 encoder with a strided-conv
bottleneck (codec.rae_codec) and a ViT decoder (codec.vit_layers), and the loss that trains
the decoder."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from einops import rearrange
from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import Tensor, nn

from codec.dino_loss import DinoModel, DinoPerceptualLoss
from codec.rae_codec import RAEEncoder, RAEEncoderConfig, RAEEncoderOutputs
from codec.vit_layers import ViTDecoderConfig, ViTVideoDecoder
from data.batch import Batch
from training.checkpoints import find_config, load_state, resolve_checkpoint, save_checkpoint

logger = logging.getLogger(__name__)


class VideoCodecConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    encoder: RAEEncoderConfig
    decoder: ViTDecoderConfig

    @model_validator(mode="before")
    @classmethod
    def _drop_retired_keys(cls, data: Any) -> Any:
        # Saved codec configs predate the removal of the audio codec, and say it was off.
        if isinstance(data, dict):
            data = dict(data)
            for part in ("encoder", "decoder"):
                if isinstance(data.get(part), dict):
                    data[part] = dict(data[part])
                    assert not data[part].pop("is_audio_model", False), "no audio codec any more"
        return data


@dataclass  # dataclass doesn't cause graph breaks when torch.compile()'ing, unlike Pydantic
class VideoCodecOutputs:
    input_video: Tensor
    output_video: Tensor
    z: Tensor
    dino_features: tuple[Tensor, ...] | None = None
    # The tokens the decoder's output head reads (CodecLoss's exact auto-weight).
    decoder_tokens: Tensor | None = None


class VideoCodec(nn.Module):
    CONFIG_FILENAME = "codec_config.yaml"

    def __init__(self, config: VideoCodecConfig, require_dino_weights: bool = True) -> None:
        super().__init__()
        self.config = config
        self.encoder = RAEEncoder(config.encoder, require_dino_weights=require_dino_weights)
        self.decoder = ViTVideoDecoder(config.decoder)

        self.temporal_downsampling, self.spatial_downsampling = (
            self.encoder.get_downsampling_factors()
        )
        if config.decoder.patch_size_t != self.temporal_downsampling:
            raise ValueError(
                f"Codec encoder/decoder temporal mismatch: encoder downsamples by "
                f"{self.temporal_downsampling}x in time, decoder expands by "
                f"{config.decoder.patch_size_t}x (decoder.patch_size_t). Set them equal."
            )
        self.latent_dim = config.encoder.latent_dim

        # Non-weights data from a checkpoint, if loaded from one
        self.info_from_checkpoint: dict | None = None

    def preprocess_batch(self, batch: Batch) -> None:
        """Preprocess a batch in-place.

        Watch out: the batch should be on the GPU, because resizing on CPU is so slow that it can
        bottleneck world model training.
        """
        video = batch.video / 255.0

        batch_size, n_frames, _, image_h, image_w = video.shape
        target_h, target_w = self.config.encoder.video.height, self.config.encoder.video.width

        # Pad with black to match the target aspect ratio, either on the right or bottom
        if image_w * target_h < target_w * image_h:
            right_pad = round(target_w / target_h * image_h) - image_w
            video = torch.nn.functional.pad(video, (0, right_pad))
        elif image_w * target_h > target_w * image_h:
            bottom_pad = round(target_h / target_w * image_w) - image_h
            video = torch.nn.functional.pad(video, (0, 0, 0, bottom_pad))

        if video.shape[-2:] != (target_h, target_w):
            video = torch.nn.functional.interpolate(
                rearrange(video, "b t c h w -> (b t) c h w"),
                size=(target_h, target_w),
                mode="bilinear",
                antialias=True,
            )
            video = rearrange(video, "(b t) c h w -> b t c h w", b=batch_size, t=n_frames)

        batch.video = video

    def normalize_video(self, x: Tensor, trim_video: bool = True) -> Tensor:
        if trim_video:
            x = x[:, : self.config.encoder.video.timesteps]
        return (x - 0.5) / 0.5  # [-1, 1] range

    def forward(self, batch: Batch, trim_video: bool = True) -> VideoCodecOutputs:
        self.preprocess_batch(batch)

        if batch.latents is None:
            input_video, encoder_output = self.encode(batch.video, trim_video=trim_video)
        else:
            # Frozen encoder: its latents were precomputed once (see
            # scripts/precompute_renderer_latents.py) and the loader hands them back with the
            # video they were encoded from, so the step trains the decoder alone.
            input_video = self.normalize_video(batch.video, trim_video=trim_video)
            encoder_output = RAEEncoderOutputs(z=batch.latents.to(input_video.dtype))
        output_video, decoder_tokens = self.decoder(encoder_output.z, return_tokens=True)
        return VideoCodecOutputs(
            input_video=input_video,
            output_video=output_video,
            z=encoder_output.z,
            dino_features=encoder_output.dino_features,
            decoder_tokens=decoder_tokens,
        )

    def encode(self, video: Tensor, trim_video: bool = True) -> tuple[Tensor, RAEEncoderOutputs]:
        """Video in [0, 1] to (the [-1, 1] video, the encoder's outputs)."""
        input_video = self.normalize_video(video, trim_video=trim_video)
        return input_video, self.encoder(input_video)

    def decode(self, z: Tensor) -> Tensor:
        """Latents (b, t, c, h, w) to video in [-1, 1]."""
        return self.decoder(z)

    def decode_streaming(
        self,
        z: Tensor,
        kv_caches: list[tuple[Tensor, Tensor] | None] | None = None,
        return_kv: bool = False,
    ) -> tuple[Tensor, list[tuple[Tensor, Tensor] | None] | None]:
        """Decode with the decoder's temporal kv-cache (ViTVideoDecoder.forward_streaming); the
        renderer's frame-by-frame serving path."""
        return self.decoder.forward_streaming(z, kv_caches, return_kv)

    def save_checkpoint(self, checkpoint_path: str | Path, extra_data: dict | None = None) -> None:
        """Save the weights. The config is saved separately, by the TrainingTracker."""
        save_checkpoint(self, checkpoint_path, self.CONFIG_FILENAME, extra_data)

    def load_frozen_encoder(self, checkpoint_path: str | Path) -> None:
        """Restore the encoder from a trained codec's checkpoint and freeze it.

        The recipe that trains a decoder on precomputed latents
        (scripts/precompute_renderer_latents.py) must hold exactly the encoder they came from,
        both for the latent-consistency targets and so this run's own checkpoints stay
        loadable codecs."""
        checkpoint = torch.load(checkpoint_path, map_location=next(self.parameters()).device)
        state_dict = _migrate_legacy_raev2_state_dict(checkpoint["state_dict"])
        prefix = "encoder."
        self.encoder.load_state_dict(
            {k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)}
        )
        self.encoder.requires_grad_(False)

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str | torch.device = "cpu",
    ) -> VideoCodec:
        # `device` defaults to "cpu" rather than None: torch.load(..., map_location=None)
        # restores tensors to the device they were saved from (typically cuda:0), which
        # causes every DDP rank to materialise the codec on cuda:0 and silently leaks
        # several GiB onto rank 0's GPU. Callers that want GPU loading pass device explicitly.
        checkpoint_path = resolve_checkpoint(checkpoint_path)
        config_raw = OmegaConf.load(find_config(checkpoint_path, cls.CONFIG_FILENAME))
        raw_dict = OmegaConf.to_container(config_raw.model.architecture.config, resolve=True)
        assert isinstance(raw_dict, dict), "expected dict at architecture.config"
        raw_dict.pop("_target_", None)  # hydra's instantiation target
        config = VideoCodecConfig.model_validate(_migrate_legacy_raev2_config(raw_dict))

        # A training checkpoint holds the DINO weights; a released one does not (load_state then
        # keeps the pretrained ones the encoder was built with).
        model = VideoCodec(config, require_dino_weights=False)
        model.to(device)

        checkpoint = torch.load(checkpoint_path, map_location=device)
        load_state(model, _migrate_legacy_raev2_state_dict(checkpoint.pop("state_dict")))
        model.info_from_checkpoint = checkpoint
        return model


class CodecLossWeights(BaseModel):
    model_config = ConfigDict(extra="forbid")

    loss_mse: float = Field(..., ge=0)
    loss_mae: float = Field(..., ge=0)

    loss_lpips_perceptual: float = Field(default=0.0, ge=0)
    lpips_perceptual_frame_frac: float = Field(default=0.25, gt=0, le=1.0)
    # DINO features of the decoded frames against the encoder's own, on a fraction of frames.
    loss_dino_latent_consistency: float = Field(default=0.0, ge=0)
    dino_latent_consistency_frame_frac: float = Field(default=0.25, gt=0, le=1.0)

    # Scale the perceptual terms by VQ-GAN-style adaptive weights against loss_mae.
    auto_weight: bool = False
    max_auto_weight: float = Field(default=1e4, gt=0)


_AUTO_WEIGHT_LOSSES: tuple[str, ...] = ("loss_lpips_perceptual", "loss_dino_latent_consistency")
# Every term is a function of the decoded video (and of nothing else in the graph).
_VIDEO_LOSSES: tuple[str, ...] = ("loss_mse", "loss_mae", *_AUTO_WEIGHT_LOSSES)


class CodecLoss(nn.Module):
    def __init__(self, weights: CodecLossWeights):
        super().__init__()
        self.weights = weights

        self.lpips_perceptual_loss = None
        if self.weights.loss_lpips_perceptual > 0:
            import lpips

            self.lpips_perceptual_loss = lpips.LPIPS(net="vgg", verbose=False).eval()
            for p in self.lpips_perceptual_loss.parameters():
                p.requires_grad = False

        self.backward_metrics: dict = {}
        # Bound post-init by the trainer: the decoder whose output head the adaptive weights
        # balance, and the encoder's DINO for the latent-consistency loss.
        self._decoder: ViTVideoDecoder | None = None
        self._video_grad: Tensor | None = None
        self.dino_latent_consistency_loss: DinoPerceptualLoss | None = None

    def bind_decoder(self, decoder: ViTVideoDecoder) -> None:
        self._decoder = decoder

    def bind_encoder_dino(self, dino: DinoModel) -> None:
        if self.weights.loss_dino_latent_consistency > 0:
            self.dino_latent_consistency_loss = DinoPerceptualLoss(
                dino_model=dino.dino_model_name,
                preloaded_dino_module=dino.dino_model,
                layer_indices=dino.layers if isinstance(dino.layers, tuple) else None,
                last_layer_only=isinstance(dino.layers, int),
                compile=False,
                normalize=True,
            ).to(next(dino.parameters()).device)

    def _hook_clone(self, tensor: Tensor, loss_name: str) -> Tensor:
        if not tensor.requires_grad:
            return tensor
        clone = tensor.clone()
        clone.register_hook(
            lambda grad: self.backward_metrics.update(
                {loss_name: grad.data.norm(p=2, dim=-1).mean()}
            )
        )
        return clone

    def forward(self, model_outputs: VideoCodecOutputs) -> dict[str, Tensor]:
        self.backward_metrics.clear()  # Clear metrics from previous backward hooks

        # those are in range [-1, 1]
        predicted = model_outputs.output_video.float()
        predicted = self._hook_clone(predicted, "loss_total_video")
        target = model_outputs.input_video.float()
        t_total = target.shape[1]

        loss: dict[str, Tensor] = {}
        if self.weights.loss_mse > 0:
            loss["loss_mse"] = F.mse_loss(self._hook_clone(predicted, "loss_mse"), target)
        if self.weights.loss_mae > 0:
            loss["loss_mae"] = F.l1_loss(self._hook_clone(predicted, "loss_mae"), target)

        if self.lpips_perceptual_loss is not None:
            # LPIPS expects (N, 3, H, W) in [-1, 1] (the codec's native range).
            t_lpips_k = max(1, round(t_total * self.weights.lpips_perceptual_frame_frac))
            t_lpips = torch.randperm(t_total, device=predicted.device)[:t_lpips_k].sort().values
            predicted_lpips = self._hook_clone(predicted, "loss_lpips_perceptual")
            pred_2d = rearrange(predicted_lpips[:, t_lpips], "b t c h w -> (b t) c h w")
            tgt_2d = rearrange(target[:, t_lpips], "b t c h w -> (b t) c h w")
            loss["loss_lpips_perceptual"] = self.lpips_perceptual_loss(pred_2d, tgt_2d).mean()

        if self.dino_latent_consistency_loss is not None:
            t_lc_k = max(1, round(t_total * self.weights.dino_latent_consistency_frame_frac))
            t_lc = torch.randperm(t_total, device=predicted.device)[:t_lc_k].sort().values
            pred_lc = (self._hook_clone(predicted, "loss_dino_latent_consistency") + 1) / 2
            # Without an encoder pass to take them from (precomputed latents), the target
            # features are encoded here - on the sampled frames only, not on all of them.
            real_lc = (
                None
                if model_outputs.dino_features is None
                else tuple(f[:, t_lc].detach() for f in model_outputs.dino_features)
            )
            loss["loss_dino_latent_consistency"], _ = self.dino_latent_consistency_loss(
                pred_lc[:, t_lc],
                (target[:, t_lc] * 0.5 + 0.5) if real_lc is None else None,
                target_features=real_lc,
            )

        self._apply_auto_weights(loss, model_outputs)

        loss["loss_total"] = sum(
            [getattr(self.weights, k) * v for k, v in loss.items() if hasattr(self.weights, k)]
        )
        return loss

    def _apply_auto_weights(self, loss: dict[str, Tensor], outputs: VideoCodecOutputs) -> None:
        """Scale the auto-weighted terms by VQ-GAN-style adaptive weights: the ratio of
        loss_mae's to the term's gradient norm at the decoder's last layer.

        The last-layer gradients come in closed form from one gradient per term at the decoded
        video, from the decoder's output-head tokens, and those gradients are combined into the
        total's gradient at the video for :meth:`backward_total` - one pass through the
        decoder, none of the second passes through the perceptual networks that
        ``autograd.grad`` per term would cost.
        """
        self._video_grad = None
        if (
            self._decoder is None
            or outputs.decoder_tokens is None
            or not torch.is_grad_enabled()
            or not loss.get("loss_mae", torch.zeros(())).requires_grad
        ):
            return
        auto = [
            k
            for k in _AUTO_WEIGHT_LOSSES
            if self.weights.auto_weight and k in loss and loss[k].requires_grad
        ]
        if not auto:
            return

        video = outputs.output_video
        terms = [k for k in _VIDEO_LOSSES if k in loss and loss[k].requires_grad]
        grads = {k: torch.autograd.grad(loss[k], video, retain_graph=True)[0] for k in terms}
        coeffs = {k: getattr(self.weights, k) for k in terms}
        with torch.no_grad():
            tokens = outputs.decoder_tokens
            norm = lambda g: self._decoder.last_layer_weight_grad(video, g, tokens).norm()
            anchor = norm(grads["loss_mae"])
            for name in auto:
                factor = (anchor / (norm(grads[name]) + 1e-6)).clamp(
                    0.0, self.weights.max_auto_weight
                )
                loss[name] = factor * loss[name]
                loss[f"{name}_auto_w"] = factor
                coeffs[name] = coeffs[name] * factor
            self._video_grad = sum(coeffs[k] * grads[k].float() for k in terms).to(video.dtype)
            self.backward_metrics["loss_total_video"] = (
                self._video_grad.float().norm(p=2, dim=-1).mean()
            )
        # The per-term graphs through the perceptual networks are spent: drop them now rather
        # than holding their activations through the decoder's backward.
        for k in terms:
            loss[k] = loss[k].detach()

    def backward_total(
        self, loss: dict[str, Tensor], outputs: VideoCodecOutputs, scale: float = 1.0
    ) -> None:
        """``(scale * loss["loss_total"]).backward()``, through the decoder-output gradient when
        the auto-weights computed it."""
        if self._video_grad is None:
            (scale * loss["loss_total"]).backward()
        else:
            outputs.output_video.backward(scale * self._video_grad)
        self._video_grad = None


def _migrate_legacy_raev2_config(config_dict: dict) -> dict:
    """Rewrite a codec config saved before the RAEv2 config cleanup to today's schema.

    Detected by ``bottleneck_noise_tau`` on the encoder (only those configs have it). Renames
    ``dino_model`` -> ``rae_model``, packs the flat ``bottleneck_noise_tau`` /
    ``bottleneck_stride`` fields into ``bottleneck`` and mirrors the stride on the decoder.
    """
    encoder = config_dict.get("encoder", {})
    if "bottleneck_noise_tau" not in encoder:
        return config_dict  # not a legacy RAEv2 config

    if "dino_model" in encoder and "rae_model" not in encoder:
        encoder["rae_model"] = encoder.pop("dino_model")
    noise_tau = encoder.pop("bottleneck_noise_tau", 0.0)
    stride = encoder.pop("bottleneck_stride", 2)
    encoder["bottleneck"] = {"stride": stride, "noise_tau": noise_tau}
    decoder = config_dict.setdefault("decoder", {})
    decoder.setdefault("bottleneck", {"stride": stride, "noise_tau": 0.0})
    # Those decoders unembed at the DINOv3-L/16 grid, not ViTDecoderConfig's default of 32.
    decoder.setdefault("patch_size", 16)
    return config_dict


# State-dict prefixes from before the RAEv2 cleanup -> today's module paths.
_RAEV2_KEY_RENAMES: tuple[tuple[str, str], ...] = (
    # Encoder: FrozenDinoEncoder wrapper folded into DinoModel; RAEBottleneck folded into the
    # encoder's rae_projection Conv2d.
    ("encoder.dino_encoder.dino_model.", "encoder.rae_dino.dino_model."),
    ("encoder.bottleneck.proj.", "encoder.rae_projection."),
    # Decoder: RAEInverseBottleneck wrapper folded into the decoder's from_latent ConvTranspose.
    ("decoder.from_latent.proj.", "decoder.from_latent."),
)


def _migrate_legacy_raev2_state_dict(state_dict: dict) -> dict:
    """Rename the state-dict keys of a codec saved before the RAEv2 cleanup, detected by its
    ``encoder.dino_encoder.*`` keys (today's encoder calls that submodule ``rae_dino``)."""
    if not any(k.startswith("encoder.dino_encoder.") for k in state_dict):
        return state_dict

    renamed: dict = {}
    for k, v in state_dict.items():
        new_k = k
        for old_prefix, new_prefix in _RAEV2_KEY_RENAMES:
            if k.startswith(old_prefix):
                new_k = new_prefix + k[len(old_prefix) :]
                break
        renamed[new_k] = v
    return renamed


def visualize_side_by_side(model_outputs: VideoCodecOutputs) -> dict:
    """Visualize model outputs side by side with the original."""
    pred_video = model_outputs.output_video * 0.5 + 0.5
    gt_video = model_outputs.input_video * 0.5 + 0.5
    viz_video = torch.cat([gt_video, pred_video], dim=-1)
    viz_video = (255 * viz_video).to(torch.uint8)
    return {"viz_video": viz_video, "pred_video": pred_video}
