"""Adapted from: https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/embeddings.py"""

import math

import torch
from einops import rearrange
from torch import Tensor, nn


def get_timestep_embedding(timesteps: Tensor, embedding_dim: int) -> Tensor:
    """Sinusoidal timestep embeddings as in DDPM: (N,) timesteps, possibly fractional, to
    (N, embedding_dim), sines then cosines, periods up to 10_000."""
    assert len(timesteps.shape) == 1, "Timesteps should be a 1d-array"
    half_dim = embedding_dim // 2
    exponent = -math.log(10_000) * torch.arange(
        start=0, end=half_dim, dtype=torch.float32, device=timesteps.device
    )
    exponent = exponent / half_dim
    emb = timesteps[:, None].float() * torch.exp(exponent)[None, :]
    return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)


class DiffusionTimeEmbedding(nn.Module):
    def __init__(self, dim: int, n_freq: int = 128):
        super().__init__()
        self.n_freq = n_freq

        self.mlp = nn.Sequential(
            nn.Linear(2 * self.n_freq, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, timesteps: Tensor) -> Tensor:
        batch_size, n_frames = timesteps.shape[:2]
        timesteps = 1000 * rearrange(timesteps, "b t 1 1 1 -> (b t)")
        t_emb = get_timestep_embedding(timesteps, embedding_dim=2 * self.n_freq)
        dtype = self.mlp[0].weight.dtype
        t_emb = self.mlp(t_emb.to(dtype))  # type: ignore
        t_emb = rearrange(t_emb, "(b t) c -> b t 1 1 c", b=batch_size, t=n_frames)
        return t_emb
