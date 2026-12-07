from einops import rearrange
from torch import Tensor, nn

from ml_utils.attention import AdaptiveLayerNorm, SelfAttention, SelfAttentionConfig
from ml_utils.utils import FeedForward


class AdaSTBlock(nn.Module):
    """Spatial then (optionally) temporal self-attention and an MLP, every sublayer behind an
    AdaLN on the conditioning (actions + diffusion time)."""

    def __init__(
        self,
        config: SelfAttentionConfig,
        cond_dim: int,
        causal: bool,
        time_attention: bool = True,
        context_window_length: int | None = None,
    ):
        super().__init__()
        self.space_attn_ln = AdaptiveLayerNorm(config.embed_dim, cond_dim)
        self.space_attn = SelfAttention(config, causal=False)

        self.time_attn_ln, self.time_attn = None, None
        if time_attention:
            self.time_attn_ln = AdaptiveLayerNorm(config.embed_dim, cond_dim)
            self.time_attn = SelfAttention(
                config, causal=causal, context_window_length=context_window_length
            )

        self.mlp_ln = AdaptiveLayerNorm(config.embed_dim, cond_dim)
        self.mlp = FeedForward(config.embed_dim)

    def forward(
        self,
        x: Tensor,
        cond: Tensor,
        temporal_rotary_emb: Tensor | None = None,
        spatial_rotary_emb: Tensor | None = None,
        return_kv: bool = False,
        kv_cache=None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        b, t, h, w, _ = x.shape
        x = rearrange(x, "b t h w c -> (b t) (h w) c")
        cond_space = rearrange(cond, "b t h w c -> (b t) (h w) c")
        x = x + self.space_attn(self.space_attn_ln(x, cond_space), rotary_emb=spatial_rotary_emb)

        to_cache = None
        if self.time_attn is not None:
            x = rearrange(x, "(b t) (h w) c -> (b h w) t c", b=b, t=t, h=h, w=w)
            cond_time = rearrange(cond, "b t h w c -> (b h w) t c")
            y = self.time_attn(
                self.time_attn_ln(x, cond_time),
                rotary_emb=temporal_rotary_emb,
                return_kv=return_kv,
                kv_cache=kv_cache,
            )
            if return_kv:
                y, to_cache = y
            x = x + y
            x = rearrange(x, "(b h w) t c -> b t h w c", b=b, h=h, w=w)
        else:
            x = rearrange(x, "(b t) (h w) c -> b t h w c", b=b, t=t, h=h, w=w)

        x = x + self.mlp(self.mlp_ln(x, cond))
        return x, to_cache
