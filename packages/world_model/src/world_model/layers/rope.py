import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class RoPE(nn.Module):
    """Temporal rotary embedding: positions are frame indices in seconds (index / fps), with
    log-spaced periods up to `max_period_sec`. Inspired by the LTX-Video (diffusers) and Moshi
    RoPEs."""

    def __init__(self, dim: int, fps: int = 10, max_period_sec: float = 64.0) -> None:
        super().__init__()
        self.dim = dim  # attention head dimension
        self.fps = fps
        ds = torch.arange(dim // 2, dtype=torch.float32)
        self.register_buffer(
            "w", torch.exp(ds * (-math.log(max_period_sec) * 2 / dim)), persistent=False
        )  # (dim // 2)

    def forward(self, n_frames: int, device: torch.device) -> tuple[Tensor, Tensor]:
        # Always computed in fp32
        seconds = torch.arange(n_frames, dtype=torch.float32, device=device) / self.fps
        freqs = self.w * seconds[:, None]  # (T, dim // 2)
        return freqs.cos().repeat_interleave(2, dim=-1), freqs.sin().repeat_interleave(2, dim=-1)


class SpatialRoPE2D(nn.Module):
    """Axial 2D rotary position embedding for the spatial (height x width) attention.

    Positions are unnormalized token indices. This is useful because if we fine-tune a multi-player
    WM on top of a single player, we can just do a split-screen and it will work more or less out of
    the box, since the positions for player 1 are still valid.
    """

    def __init__(self, dim: int, max_period: float = 100.0) -> None:
        super().__init__()
        assert dim % 4 == 0, f"2D RoPE needs head_dim divisible by 4, got {dim}"
        assert max_period >= 2, (
            f"max_period is in tokens and must be >= 2 (Nyquist), got {max_period}"
        )
        self.dim = dim
        self.max_period = max_period
        self.n_freqs = (dim // 2) // 2  # frequencies per spatial axis (x2 for repeat_interleave)

        # Log-spaced band: coarse end has a period of max_period,
        # the fine end has a period of 2 tokens
        inv_freq_min = 2 * math.pi / max_period
        inv_freq_max = math.pi
        k = torch.arange(self.n_freqs, dtype=torch.float32)
        inv_freq = inv_freq_min * (inv_freq_max / inv_freq_min) ** (k / max(self.n_freqs - 1, 1))
        self.register_buffer("inv_freq", inv_freq, persistent=False)  # (n_freqs,)

    def _axis_cos_sin(self, size: int, device: torch.device) -> tuple[Tensor, Tensor]:
        coords = torch.arange(size, dtype=torch.float32, device=device)
        freqs = coords[:, None] * self.inv_freq[None, :]  # (size, n_freqs)
        cos = freqs.cos().repeat_interleave(2, dim=-1)  # (size, dim // 2)
        sin = freqs.sin().repeat_interleave(2, dim=-1)
        return cos, sin

    def forward(self, height: int, width: int, device: torch.device) -> tuple[Tensor, Tensor]:
        cos_y, sin_y = self._axis_cos_sin(height, device)  # (height, dim // 2)
        cos_x, sin_x = self._axis_cos_sin(width, device)  # (width, dim // 2)

        # Broadcast the two axes onto the (h, w) grid and flatten as (h w) with y slowest.
        cos_y, sin_y = (t[:, None, :].expand(height, width, -1) for t in (cos_y, sin_y))
        cos_x, sin_x = (t[None, :, :].expand(height, width, -1) for t in (cos_x, sin_x))
        cos = torch.cat([cos_y, cos_x], dim=-1).reshape(height * width, self.dim)
        sin = torch.cat([sin_y, sin_x], dim=-1).reshape(height * width, self.dim)
        return cos, sin


ARENA_EXTENT = (4096.0, 5120.0, 2044.0)  # half-extent in x and y, ceiling height in z


class PositionRoPE3D(nn.Module):
    """Axial rotary embedding over continuous 3D world positions.

    Rotates each state token's cross-attention key by phases proportional to its entity's
    location; the latent queries stay unrotated, so the attention logits read absolute
    positions. Coordinates are scaled by the arena extents to roughly [-1, 1] and hit a
    log-spaced frequency band from a period of `max_period` (no phase wrap anywhere in the
    arena) down to `min_period` (about a car length).
    """

    def __init__(
        self,
        dim: int,
        max_period: float = 4.0,
        min_period: float = 0.05,
        extent: tuple[float, float, float] = ARENA_EXTENT,
    ):
        super().__init__()
        self.dim = dim
        self.n_freqs = dim // 2 // 3
        assert self.n_freqs > 0, f"head dim {dim} is too small for 3 rotation axes"
        k = torch.arange(self.n_freqs, dtype=torch.float32)
        inv_freq = (2 * math.pi / max_period) * (
            (max_period / min_period) ** (k / max(self.n_freqs - 1, 1))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        # Rocket League's arena by default; another game passes its schema's rope_extent.
        self.register_buffer("extent", torch.tensor(extent), persistent=False)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # positions: (..., 3) world coordinates -> (cos, sin), each (..., dim)
        phases = ((positions.float() / self.extent).unsqueeze(-1) * self.inv_freq).flatten(-2)
        # Pairs beyond the 3 * n_freqs axial ones keep a zero phase: identity rotation.
        phases = F.pad(phases, (0, self.dim // 2 - phases.shape[-1]))
        cos = phases.cos().repeat_interleave(2, dim=-1)
        sin = phases.sin().repeat_interleave(2, dim=-1)
        return cos, sin
