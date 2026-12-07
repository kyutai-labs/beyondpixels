from __future__ import annotations

from dataclasses import dataclass

import torch
from einops import rearrange
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor, nn

from codec.dino_loss import DINO_DIM, DinoModel
from codec.vit_layers import StridedConvBottleneckConfig
from ml_utils.utils import ImageConfig, init_weights


class RAEEncoderConfig(BaseModel):
    """Frozen DINOv3 encoder + a strided-conv bottleneck."""

    model_config = ConfigDict(extra="forbid")

    latent_dim: int
    rae_model: str  # the DINOv3 variant, e.g. dinov3_vitl16
    video: ImageConfig

    # None = the last layer only. A list = multi-layer sum,
    # ``mean(features at indices) + features[-1]``; the paper's codec uses 11, 13, ..., 23.
    aggregation_layers: list[int] | None = None

    bottleneck: StridedConvBottleneckConfig = Field(default_factory=StridedConvBottleneckConfig)

    compile_dino: bool = True


@dataclass
class RAEEncoderOutputs:
    z: Tensor
    dino_features: tuple[Tensor, ...] | None = None


class RAEEncoder(nn.Module):
    """Frozen DINOv3 backbone -> aggregation -> bottleneck -> latent."""

    def __init__(self, config: RAEEncoderConfig, require_dino_weights: bool = True) -> None:
        """
        require_dino_weights: Can be set to False at inference when we'll load from a pretrained
            checkpoint. That way the deployment environment doesn't need a separate path to valid
            DINO weights.
        """
        super().__init__()
        self.config = config
        dino_dim = DINO_DIM[config.rae_model]

        if config.bottleneck.temporal_stride > 1:
            self.rae_projection = nn.Conv3d(
                dino_dim,
                config.latent_dim,
                kernel_size=(
                    config.bottleneck.temporal_stride,
                    config.bottleneck.stride,
                    config.bottleneck.stride,
                ),
                stride=(
                    config.bottleneck.temporal_stride,
                    config.bottleneck.stride,
                    config.bottleneck.stride,
                ),
                bias=True,
            )
        else:
            self.rae_projection = nn.Conv2d(
                dino_dim,
                config.latent_dim,
                kernel_size=config.bottleneck.stride,
                stride=config.bottleneck.stride,
                bias=True,
            )

        self.apply(init_weights)

        layer_indices = tuple(config.aggregation_layers) if config.aggregation_layers else None
        self.rae_dino = DinoModel(
            config.rae_model,
            last_layer_only=(layer_indices is None),
            layer_indices=layer_indices,
            compile=config.compile_dino,
            require_pretrained=require_dino_weights,
        )

    def get_downsampling_factors(self) -> tuple[int, int]:
        return self.config.bottleneck.temporal_stride, 16 * self.config.bottleneck.stride

    def forward(self, video: Tensor) -> RAEEncoderOutputs:
        # VideoCodec normalizes to [-1, 1]; DinoModel expects [0, 1].
        video = (video + 1) / 2

        with torch.no_grad():
            features = self.rae_dino.dino_forward(video)  # list of (B, T, dino_dim, H, W)

        if self.config.aggregation_layers:
            stacked = torch.stack(features, dim=0)
            agg = stacked.mean(dim=0) + features[-1]
        else:
            agg = features[-1]

        if isinstance(self.rae_projection, nn.Conv3d):
            x = rearrange(agg, "b t c h w -> b c t h w")
            z = self.rae_projection(x)
            z = rearrange(z, "b c t h w -> b t c h w")
        else:
            b, t = agg.shape[:2]
            x = rearrange(agg, "b t c h w -> (b t) c h w")
            z = self.rae_projection(x)
            z = rearrange(z, "(b t) c h w -> b t c h w", b=b, t=t)

        # Noise regulariser (train mode, sigma per frame ~ U(0, noise_tau)).
        if self.training and self.config.bottleneck.noise_tau > 0:
            sigma = (
                torch.rand(z.shape[0], z.shape[1], 1, 1, 1, device=z.device, dtype=z.dtype)
                * self.config.bottleneck.noise_tau
            )
            z = z + sigma * torch.randn_like(z)

        return RAEEncoderOutputs(z=z, dino_features=tuple(features))
