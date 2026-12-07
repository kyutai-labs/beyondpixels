from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from einops import rearrange
from torch import Tensor, nn

from ml_utils.attention import SelfAttentionConfig
from ml_utils.utils import init_weights
from world_model.layers.rope import RoPE, SpatialRoPE2D
from world_model.layers.timestep_encoder import DiffusionTimeEmbedding
from world_model.layers.transformer import AdaSTBlock

if TYPE_CHECKING:
    # Imported for typing only; importing at runtime would be circular
    # (latent_world_model imports DiffusionTransformer from here).
    from world_model.latent_world_model import LatentWorldModelConfig


class DiffusionTransformer(nn.Module):
    def __init__(
        self,
        config: LatentWorldModelConfig,
        latent_dim: int,
        temporal_downsampling: int,
        spatial_downsampling: int,
    ):
        super().__init__()
        self.config = config

        self.latent_height = config.video.height // spatial_downsampling
        self.latent_width = config.video.width // spatial_downsampling
        hidden_dim = config.hidden_dim

        self.latent_tokens_proj = nn.Linear(latent_dim, hidden_dim)
        # Past-conditioning (config.use_clean_past) projects the previous frames' clean latents.
        self.past_proj = None
        if config.use_clean_past:
            self.past_proj = nn.Linear(latent_dim, hidden_dim)

        head_dim = hidden_dim // config.n_head
        self.spatial_rope = SpatialRoPE2D(dim=head_dim)
        self.rope = RoPE(dim=head_dim)
        self.diffusion_time_embedding = DiffusionTimeEmbedding(dim=hidden_dim)

        def has_time_attention(i: int, n_layers: int):
            return (i % config.time_attention_every == 0) or (i == (n_layers - 1))

        self.transformer = nn.ModuleList(
            [
                AdaSTBlock(
                    SelfAttentionConfig(
                        embed_dim=hidden_dim,
                        num_heads=config.n_head,
                        num_kv_heads=config.n_kv_head,
                        gating=config.attention_gating,
                    ),
                    cond_dim=hidden_dim,
                    causal=config.causal,
                    time_attention=has_time_attention(i, config.n_layers),
                    context_window_length=config.attention_context,
                )
                for i in range(config.n_layers)
            ]
        )
        self.head = nn.Linear(hidden_dim, latent_dim)

        self.apply(init_weights)

    def forward(
        self,
        z_t: Tensor,
        a: Tensor,
        tau: Tensor,
        return_kv: bool = False,
        # kv_caches is a list of length n_layers, each containing a tuple of (k, v)
        kv_caches=None,
        # Clean latents of the previous frames; optional, requires config.use_clean_past.
        clean_past: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, list]:
        _, _, h, w, _ = z_t.shape

        z_t = self.latent_tokens_proj(z_t)
        if clean_past is not None:
            assert self.past_proj is not None, (
                "clean_past was passed but past-conditioning is disabled (config.use_clean_past=False)."
            )
            z_t = z_t + self.past_proj(clean_past)

        a = rearrange(a, "b t c -> b t 1 1 c").repeat(1, 1, h, w, 1)
        tau_emb = self.diffusion_time_embedding(tau).repeat(1, 1, h, w, 1)  # (b, t, h, w, c)

        sequence = z_t  # (b t h w c)
        cond = a + tau_emb  # (b t h w c)

        rope_len = sequence.shape[1]
        if kv_caches is not None:
            rope_len += kv_caches[0][0].shape[1]
        temporal_rotary_emb = self.rope(rope_len, sequence.device)
        spatial_rotary_emb = self.spatial_rope(h, w, sequence.device)

        new_kv_caches = []
        for i, layer in enumerate(self.transformer):
            if self.training and self.config.activation_checkpointing:
                assert not return_kv, "Activation checkpointing with return_kv is not supported."
                sequence, _ = torch.utils.checkpoint.checkpoint(
                    layer,
                    sequence,
                    cond,
                    temporal_rotary_emb,
                    spatial_rotary_emb,
                    use_reentrant=False,
                )
            else:
                kv_cache_i = kv_caches[i] if kv_caches is not None else None
                sequence, to_cache = layer(
                    sequence,
                    cond,
                    temporal_rotary_emb=temporal_rotary_emb,
                    spatial_rotary_emb=spatial_rotary_emb,
                    return_kv=return_kv,
                    kv_cache=kv_cache_i,
                )
                if return_kv:
                    new_kv_caches.append(to_cache)

        pred_v = self.head(sequence)
        if return_kv:
            return pred_v, new_kv_caches
        return pred_v
