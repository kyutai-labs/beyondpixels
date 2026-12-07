import logging
import os
from pathlib import Path
from typing import Literal

import torch
from einops import rearrange
from torch import Tensor, nn

logger = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PATCH_SIZE = 16
DINO_DIM = {
    "dinov3_vitl16": 1024,
    "dinov3_vitb16": 768,
}

# Meta's DINOv3 weights (https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/),
# read from DINOV3_WEIGHTS_DIR (default: the torch hub checkpoints dir).
_DINO_DIR = Path(os.environ.get("DINOV3_WEIGHTS_DIR", Path(torch.hub.get_dir()) / "checkpoints"))
DINO_WEIGHTS = {
    "dinov3_vitl16": str(_DINO_DIR / "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"),
    "dinov3_vitb16": str(_DINO_DIR / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"),
}


DEFAULT_DINO_LAYERS = {
    "dinov3_vitl16": (2, 6, 10, 14, 18, 22),
    "dinov3_vitb16": (2, 5, 8, 11),
}


def dinov3_weights(dino_model: str) -> str:
    """The path of Meta's DINOv3 weights for `dino_model`, which must exist: the released
    checkpoints leave the frozen backbone out, so every codec and video model needs them."""
    path = Path(DINO_WEIGHTS[dino_model])
    if not path.is_file():
        where = (
            f"DINOV3_WEIGHTS_DIR={os.environ['DINOV3_WEIGHTS_DIR']}"
            if os.environ.get("DINOV3_WEIGHTS_DIR")
            else f"DINOV3_WEIGHTS_DIR is unset, so the default {_DINO_DIR} was read"
        )
        raise FileNotFoundError(
            f"Meta's DINOv3 weights {path.name} are not there ({where}). Download them from "
            "https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/ (DINOv3 "
            "licence) and export DINOV3_WEIGHTS_DIR=<the directory holding them>."
        )
    return str(path)


def load_dinov3(dino_model: str, pretrained: bool = True) -> nn.Module:
    """A DINOv3 backbone from the hub, with the pretrained weights in DINO_WEIGHTS or without
    (when a checkpoint restores them)."""
    logging.getLogger("dinov3").setLevel(logging.WARNING)  # suppress noisy dinov3 logging
    # source="github" asks github.com for the default branch on every load, cache or not, so a
    # GitHub outage kills every rank of a job at model load: read the hub cache's copy when it
    # is there, and only fall back to fetching it.
    cached = Path(torch.hub.get_dir()) / "facebookresearch_dinov3_main"
    local = (cached / "hubconf.py").is_file()
    hub_kwargs = {
        "repo_or_dir": str(cached) if local else "facebookresearch/dinov3",
        "model": dino_model,
        "source": "local" if local else "github",
        "verbose": False,  # Get rid of "Using cache found in ..." message
    }
    if pretrained:
        return torch.hub.load(**hub_kwargs, weights=dinov3_weights(dino_model))
    return torch.hub.load(**hub_kwargs, pretrained=False)


class DinoModel(nn.Module):
    def __init__(
        self,
        dino_model: Literal["dinov3_vitl16", "dinov3_vitb16"] = "dinov3_vitb16",
        preloaded_dino_module: torch.nn.Module | None = None,
        last_layer_only: bool = True,
        layer_indices: tuple[int, ...] | None = None,
        compile: bool = True,
        require_pretrained: bool = True,
    ):
        assert dino_model in DINO_WEIGHTS, f"Dino model {dino_model} not supported"
        if last_layer_only and layer_indices is not None:
            raise ValueError(
                "DinoModel: pass either last_layer_only=True OR layer_indices=(...), not both."
            )
        super().__init__()
        self.dino_model_name = dino_model
        if layer_indices is not None:
            self.layers = layer_indices
        elif last_layer_only:
            self.layers = 1
        else:
            self.layers = DEFAULT_DINO_LAYERS[dino_model]

        self.dino_dim = DINO_DIM[dino_model]
        if preloaded_dino_module:
            self.dino_model = preloaded_dino_module
        else:
            logger.info(f"Loading DINOv3 model, variant {dino_model}, {compile=}")
            # Without the weights file (e.g. at inference) the backbone comes from the checkpoint.
            weights_path = DINO_WEIGHTS[dino_model]
            #: whether the backbone holds Meta's pretrained weights (checked by load_state when a
            #: released checkpoint leaves them out)
            self.pretrained = Path(weights_path).exists()
            if self.pretrained:
                self.dino_model = load_dinov3(dino_model)
            elif require_pretrained:
                dinov3_weights(dino_model)  # raises: where to get them, DINOV3_WEIGHTS_DIR
            else:
                logger.info(
                    "DINOv3 pretrained weights for %s not on disk; building with "
                    "pretrained=False (the frozen backbone weights are restored from the "
                    "model checkpoint).",
                    dino_model,
                )
                self.dino_model = load_dinov3(dino_model, pretrained=False)
            if compile:
                self.dino_model.get_intermediate_layers = torch.compile(
                    self.dino_model.get_intermediate_layers
                )

        self.register_buffer(
            "mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float)[None, :, None, None],
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor(IMAGENET_STD, dtype=torch.float)[None, :, None, None],
            persistent=False,
        )
        self.patch_size = PATCH_SIZE

        self.requires_grad_(False)
        self.eval()

    def image_normalization(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def dino_forward(self, x: Tensor) -> list[Tensor]:
        b, t, _, h, w = x.shape
        x = rearrange(x, "b t c h w -> (b t) c h w")  # x must be in [0, 1]
        x = self.image_normalization(x)
        new_height = self.patch_size * (h // self.patch_size)
        new_width = self.patch_size * (w // self.patch_size)
        x = torch.nn.functional.interpolate(
            x, (new_height, new_width), mode="bilinear", antialias=True
        )

        dino_features = self.dino_model.get_intermediate_layers(
            x, n=self.layers, norm=True, reshape=True
        )  # type: ignore
        dino_features = [
            rearrange(feature, "(b t) c h w -> b t c h w", b=b, t=t) for feature in dino_features
        ]
        return dino_features


class DinoPerceptualLoss(DinoModel):
    """Pass ``preloaded_dino_module=other.dino_model`` to share an already-loaded backbone
    (e.g. the encoder's frozen DINO); ``normalize=True`` for the latent-consistency variant.
    """

    def __init__(
        self,
        dino_model: Literal["dinov3_vitl16", "dinov3_vitb16"] = "dinov3_vitb16",
        preloaded_dino_module: torch.nn.Module | None = None,
        last_layer_only: bool = False,
        layer_indices: tuple[int, ...] | None = None,
        compile: bool = True,
        normalize: bool = False,
    ) -> None:
        super().__init__(
            dino_model=dino_model,
            preloaded_dino_module=preloaded_dino_module,
            last_layer_only=last_layer_only,
            layer_indices=layer_indices,
            compile=compile,
        )
        self.normalize = normalize

    def forward(
        self,
        pred_image: Tensor,
        target_image: Tensor | None = None,
        *,
        target_features: tuple[Tensor, ...] | None = None,
    ) -> tuple[Tensor, Tensor]:
        pred_features = self.dino_forward(pred_image)
        if target_features is None:
            assert target_image is not None
            with torch.no_grad():
                target_features = tuple(self.dino_forward(target_image))

        layer_terms: list[Tensor] = []
        for p, t in zip(pred_features, target_features):
            if self.normalize:
                p = nn.functional.normalize(p, dim=2, eps=1e-6)
                t = nn.functional.normalize(t, dim=2, eps=1e-6)
            layer_terms.append(nn.functional.mse_loss(p, t))
        return torch.stack(layer_terms).mean(), target_features[-1]
