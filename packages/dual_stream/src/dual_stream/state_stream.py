"""The physical state as a second flow-matching stream alongside the video latents.

`StateStreamBlock` is the video block's own structure transposed onto the 6 per-entity tokens:
one block-causal self-attention (causal in time, full within a frame) where the video has a
separate spatial and temporal attention, cross-attention onto the other stream, then an MLP --
every branch AdaLN-Zero gated on that stream's own diffusion time, so the whole stream is an
exact identity at init.

The self-attention runs over the flattened (t, e) sequence under `windowed_block_causal_mask`,
the physical world model's own recipe (`MaskedSelfAttention`), rather than the video stream's
factored spatial/temporal split. That means the state stream's kv-cache holds `e` tokens per
frame instead of one, so its window (in `DualCaches`) is the frame window scaled by `n_entities`.

What the noise is added to, and the head that maps tokens back to a state vector, live in
`physical_world_model.state_flow`: the world model's auxiliary state loss uses both without
wanting a stream.
"""

from __future__ import annotations

import torch
from einops import rearrange
from torch import nn

from ml_utils.attention import CrossAttention, SelfAttentionConfig
from physical_world_model.model import AdaLNZero, MaskedSelfAttention, windowed_block_causal_mask
from world_model.layers.transformer import FeedForward


class StateStreamBlock(nn.Module):
    """One layer of the state stream: block-causal self-attn, cross-stream, MLP.

    Every branch is AdaLN-Zero gated on `cond` (the state stream's own diffusion time), so the
    layer is an exact identity at initialization.
    """

    def __init__(
        self,
        dim: int,
        video_dim: int,
        n_head: int,
        n_kv_head: int | None,
        attention_context: int | None,
        gating: bool = False,
    ):
        super().__init__()
        self.attention_context = attention_context
        self.attn_ln = AdaLNZero(dim, dim)
        self.attn = MaskedSelfAttention(dim, n_head, n_kv_head or n_head)
        attn_config = SelfAttentionConfig(
            embed_dim=dim, num_heads=n_head, num_kv_heads=n_kv_head, gating=gating
        )
        self.video_ln = AdaLNZero(dim, dim)
        self.video_attn = CrossAttention(attn_config, context_dim=video_dim)
        self.mlp_ln = AdaLNZero(dim, dim)
        self.mlp = FeedForward(dim)

    def forward(
        self,
        s: torch.Tensor,
        cond: torch.Tensor,
        video: torch.Tensor,
        temporal_rotary_emb: tuple[torch.Tensor, torch.Tensor],
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        # s: (b, t, e, c); cond: (b, t, 1, c); video: (b, t, n_latent_tokens, c_video).
        # With kv_cache, s must be a single frame and temporal_rotary_emb must cover all
        # positions (cache + current), matching MaskedSelfAttention's contract; the cache then
        # holds `e` tokens per cached frame, not one, unlike the video stream's temporal cache.
        b, t, e, _ = s.shape
        cos, sin = temporal_rotary_emb
        rotary_emb = (cos.repeat_interleave(e, dim=0), sin.repeat_interleave(e, dim=0))

        attn_mask = None
        if kv_cache is None and t > 1:
            context = (t - 1) if self.attention_context is None else (self.attention_context - 1)
            attn_mask = windowed_block_causal_mask(t, e, context, s.device)

        normed, gate = self.attn_ln(s, cond)
        y = self.attn(
            rearrange(normed, "b t e c -> b (t e) c"),
            rotary_emb=rotary_emb,
            attn_mask=attn_mask,
            return_kv=return_kv,
            kv_cache=kv_cache,
        )
        to_cache = None
        if return_kv:
            y, to_cache = y
            # Mirrors SelfAttention's own windowing of the kv it hands back: without this a
            # priming call over more frames than the window would cache all of them.
            if self.attention_context is not None and t > self.attention_context:
                window = self.attention_context * e
                to_cache = (to_cache[0][:, -window:], to_cache[1][:, -window:])
        s = s + gate * rearrange(y, "b (t e) c -> b t e c", t=t)

        normed, gate = self.video_ln(s, cond)
        y = self.video_attn(
            rearrange(normed, "b t e c -> (b t) e c"),
            rearrange(video, "b t s c -> (b t) s c"),
        )
        s = s + gate * rearrange(y, "(b t) e c -> b t e c", b=b)

        normed, gate = self.mlp_ln(s, cond)
        return s + gate * self.mlp(normed), to_cache
