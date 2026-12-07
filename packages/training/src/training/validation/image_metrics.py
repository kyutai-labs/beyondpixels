import logging
from typing import Literal

import torch
import torchvision.transforms as T
from einops import rearrange
from torch import Tensor, nn
from torchmetrics.functional.image import structural_similarity_index_measure

from codec.dino_loss import DINO_DIM, IMAGENET_MEAN, IMAGENET_STD, PATCH_SIZE, load_dinov3
from training.validation.distributed_metric import DistributedMetric

logger = logging.getLogger(__name__)


class PSNRMetric(DistributedMetric):
    """Per-frame PSNR accumulated and averaged across distributed ranks."""

    def update(self, pred: Tensor, target: Tensor) -> None:
        """pred, target: (b, t, c, h, w) in [0, 1]"""
        mse = torch.nn.functional.mse_loss(pred, target, reduction="none").mean(dim=(2, 3, 4))
        super().update(-10 * torch.log10(mse))  # (b, t)


class DistributedLPIPS(DistributedMetric):
    """Per-frame LPIPS accumulated and averaged across distributed ranks."""

    def __init__(self, device: str | int | torch.device = "cpu"):
        super().__init__(device=device)
        # Only used using evals where it's installed separately, so only import locally
        import lpips as lpips_lib

        self.lpips_fn = lpips_lib.LPIPS(net="alex").to(device)
        self.lpips_fn.requires_grad_(False)

    @torch.no_grad()
    def update(self, gen: Tensor, real: Tensor) -> None:
        """gen, real: [B, T, C, H, W] in [0, 1]"""
        B = gen.shape[0]
        # Do it per-video to not OOM on big inputs
        for b in range(B):
            scores = self.lpips_fn(gen[b] * 2 - 1, real[b] * 2 - 1)
            super().update(scores)


class DistributedSSIM(DistributedMetric):
    """Per-frame SSIM accumulated and averaged across distributed ranks."""

    @torch.no_grad()
    def update(self, gen: Tensor, real: Tensor) -> None:
        """gen, real: [B, T, C, H, W] in [0, 1]

        Processes per-video to stay within CUDA 32-bit index limits at high
        resolution (B*T frames concatenated overflows 2^31 elements via
        torchmetrics' 5-channel cat).
        """
        B, T = gen.shape[:2]
        for b in range(B):
            # structural_similarity_index_measure returns the mean over T frames
            ssim_mean = structural_similarity_index_measure(gen[b], real[b], data_range=1.0)
            self._sum += ssim_mean.detach().double() * T
            self._n += T


class DistributedTemporalConsistency(DistributedMetric):
    """Temporal consistency metric accumulated and averaged across distributed ranks.

    Measures how faithfully the codec preserves frame-to-frame motion by comparing
    temporal derivatives between generated and real — penalises added flicker.
    """

    @torch.no_grad()
    def update(self, gen: Tensor, real: Tensor) -> None:
        """gen, real: [B, T, C, H, W] in [0, 1]"""
        gen_tdiff = (gen[:, 1:] - gen[:, :-1]).abs().mean(dim=(2, 3, 4))  # [B, T-1]
        ref_tdiff = (real[:, 1:] - real[:, :-1]).abs().mean(dim=(2, 3, 4))
        super().update((gen_tdiff - ref_tdiff).abs())


class DinoForMetrics(nn.Module):
    """The last-layer DINOv3 features the generation metrics (FDD, DINO drift) compare."""

    def __init__(self, model_size: Literal["large", "base"] = "base"):
        super().__init__()
        model_name = {"base": "dinov3_vitb16", "large": "dinov3_vitl16"}[model_size]
        self.dino_dim = DINO_DIM[model_name]
        logger.info(f"Loading DINOv3 model, variant {model_name}")
        self.dino_model = load_dinov3(model_name)

        self.image_normalization = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        self.patch_size = PATCH_SIZE

        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def dino_forward(self, x: Tensor, max_chunk_size: int | None = None) -> Tensor:
        """Compute DINO features. If max_chunk_size is set, processes frames in chunks to avoid OOM."""
        b, t, _, h, w = x.shape
        x = rearrange(x, "b t c h w -> (b t) c h w")  # x must be in [0, 1]
        x = self.image_normalization(x)
        new_height = self.patch_size * (h // self.patch_size)
        new_width = self.patch_size * (w // self.patch_size)
        x = torch.nn.functional.interpolate(
            x,
            (new_height, new_width),
            mode="bilinear",
            antialias=True,
        )

        n = x.shape[0]
        if max_chunk_size is not None and n > max_chunk_size:
            features = []
            for i in range(0, n, max_chunk_size):
                feat = self.dino_model.get_intermediate_layers(
                    x[i : i + max_chunk_size], n=1, norm=True, reshape=True
                )[0]
                features.append(feat)
            last_dino_feature = torch.cat(features, dim=0)
        else:
            last_dino_feature = self.dino_model.get_intermediate_layers(
                x,
                n=1,
                norm=True,
                reshape=True,
            )[0]

        last_dino_feature = rearrange(last_dino_feature, "(b t) c h w -> b t c h w", b=b, t=t)
        return last_dino_feature

    def compile_dino(self):
        self.dino_model.get_intermediate_layers = torch.compile(
            self.dino_model.get_intermediate_layers
        )


def dino_cos_distance(pred_features: Tensor, target_features: Tensor) -> Tensor:
    """Per-frame cosine distance between DINO patch features.

    Both inputs are (b, t, c, h, w), the layout `DinoForMetrics.dino_forward` returns. The cosine
    runs over the feature dim (dim=2), giving one distance per patch, which is then averaged over
    the patch grid to give (b, t). In [0, 2], but in practice a value >1 means worse than chance.
    """
    similarities = torch.nn.functional.cosine_similarity(pred_features, target_features, dim=2)
    return (1 - similarities).mean(dim=(-1, -2))
