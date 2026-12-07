"""Video neural renderer: clips of codec latents from per-frame physical states.

Spatial DiT extended over time the way the video world model is: spatial self-attention
every layer, causal temporal self-attention every `time_attention_every` layers, and a
diffusion-forcing objective (iid noise level per frame).

Conditioning is split by what it is. The diffusion time tau is genuinely global, so it
rides AdaLN-Zero as usual. The physical state is *spatial* -- its job is to place cars and
the ball at particular screen positions -- so a per-frame affine on normalized activations
is the wrong lever for it: it cannot say *where*, and it competes with a temporal attention
that injects spatially localized content straight into the residual stream. Instead the
state becomes a short set of per-entity tokens the latents cross-attend to, so each spatial
token can look up the entity that concerns it.

State conditioning lives on that one pathway only, never in AdaLN. That keeps the
conditional/unconditional split unambiguous, which is what makes classifier-free guidance
on the state mean what it says: a learned null token set replaces the state under dropout
during training, and `cfg_scale` trades off against it at sampling time.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from einops import rearrange
from pydantic import BaseModel, ConfigDict
from torch import nn

from codec.video_codec import VideoCodec
from data.batch import Batch
from data.physical_states import PhysicalStateSpec
from ml_utils.attention import CrossAttention, SelfAttention, SelfAttentionConfig
from ml_utils.utils import init_weights
from physical_world_model.model import AdaLNZero, StateNormalizer, split_entities
from training.checkpoints import (
    find_config,
    load_architecture_config,
    load_weights,
    resolve_checkpoint,
    save_checkpoint,
)
from world_model.layers.rope import PositionRoPE3D, RoPE, SpatialRoPE2D
from world_model.layers.timestep_encoder import DiffusionTimeEmbedding
from world_model.layers.transformer import FeedForward
from world_model.utils import build_inference_schedule

logger = logging.getLogger(__name__)

KVCache = tuple[torch.Tensor, torch.Tensor]


class VideoNeuralRendererConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    codec_checkpoint: str | None = None
    stats_path: str | None = None
    exclude_physical_states: tuple[str, ...] = ("cars.player_id", "cars.is_local")
    n_players: int = 4
    # data.physical_states schema of the conditioning states (vizdoom_v1: ego in player slot 0).
    state_schema: str = "rocket_league"
    # (height, width) to run the codec at; None = the size it was trained at (RL: 288 x 512).
    video_size: tuple[int, int] | None = None
    hidden_dim: int = 768
    n_head: int = 12
    n_kv_head: int | None = None
    n_layers: int = 12
    n_sampling_steps: int = 10
    schedule_type: str = "linear"
    fps: int = 20
    # Condition on states at a lower rate than the video: the last state of each group of
    # fps / states_fps video frames stands for the whole group (what a physical world model
    # running at states_fps would feed). None reads every frame's own state.
    states_fps: int | None = None
    time_attention_every: int = 4
    # Arena names in a fixed order: a clip's map_id indexes this list, and a learned per-map
    # embedding joins the state token set as one more cross-attention entity. Empty disables
    # map conditioning.
    maps: tuple[str, ...] = ()
    # How many frames each frame's temporal attention may see, itself included -- the single
    # temporal-context knob. None means the whole causal past, which makes rollouts longer
    # than the training clips extrapolate: the query-key offsets they ask the temporal RoPE
    # about were never trained, and the softmax normalizes over more keys than it ever did.
    # A window bounds both to the trained range. The rollout kv-cache derives from the same
    # knob -- it keeps attention_context - 1 past frames, so a generated frame (the window's
    # nth) attends exactly as in training.
    attention_context: int | None = None
    # State cross-attention every Nth layer. Cheap in compute (the context is ~6 tokens)
    # but not in parameters: ~4 * hidden_dim^2 per layer it runs on.
    state_attention_every: int = 1
    # Ball and car locations reach the model only as rotary phases on their state-token keys.
    state_position_rope: bool = False
    # Narrow that to the ego car: its location is the camera pose, so it alone becomes a rotary
    # phase (and leaves its own token's content), while every other entity keeps its location
    # inside the token the latents read as key and value.
    state_position_rope_ego_only: bool = False
    # Under the ego-only phase, the ball's location becomes a rotary phase too and leaves its
    # token's content; the other cars still keep theirs. (The full phase already treats the
    # ball like every car.)
    state_position_rope_ball: bool = False
    # Probability of replacing a sample's whole state token set with the learned null set,
    # which is what gives `cfg_scale` an unconditional branch to guide against.
    dropout_state_prob: float = 0.1
    # Guidance strength on the physical state at sampling time; 1.0 disables guidance and
    # skips the second forward pass.
    cfg_scale: float = 1.0
    # Noise level at which a finished frame is written into the kv-cache: an extra forward pass
    # re-noises it to tau = 1 - noise_level first. Caching generated frames as if they were clean
    # is what lets rollout error compound silently, so the rollout tells the model how much to
    # trust its own past. None skips the extra pass and caches the frame as the final diffusion
    # step saw it instead (input at tau = timesteps[-2]), one fewer forward per frame.
    noise_level: float | None = 0.2
    # Retired: the saved configs carry them, at the one value every paper run used.
    use_clean_past: Literal[False] = False
    activation_checkpointing: Literal[False] = False


class StateTokenizer(nn.Module):
    """Per-frame physical states as a short set of per-entity tokens for cross-attention.

    One token for the game group, one for the ball, one per car slot, and -- when `maps` is
    configured -- one for the arena, taken from a learned per-map embedding. The cars share an
    encoder -- the slots are canonically ordered by (team, player_id), so identity comes
    from a learned per-entity embedding instead of from separate weights -- and the ego car
    carries an extra marker, since it is the one the camera follows.
    """

    def __init__(self, config: VideoNeuralRendererConfig, spec: PhysicalStateSpec):
        super().__init__()
        h = config.hidden_dim
        groups = spec.entity_index_groups()
        player_prefix = f"{spec.schema.player_group}."
        if config.state_position_rope:
            if spec.schema.is_rocket_league:
                location = {i for i, name in enumerate(spec.field_names) if ".location." in name}
                n_positioned = 1 + config.n_players
            else:
                location = {c for cols in spec.position_index_groups() for c in cols}
                n_positioned = len(spec.schema.position_entity_keys())
            assert len(location) == 3 * n_positioned, (
                "state_position_rope needs the ball and car location fields in the spec; "
                "do not list them in exclude_physical_states"
            )
            rows = [[c for c in cols if c in location] or [0, 0, 0] for _, cols in groups]
            has = [any(c in location for c in cols) for _, cols in groups]
            if config.maps:
                rows.append([0, 0, 0])
                has.append(False)
            car_cols = next(cols for name, cols in groups if name.startswith(player_prefix))
            self.car_location_index = [j for j, c in enumerate(car_cols) if c in location]
            self.register_buffer(
                "position_columns", torch.tensor(rows, dtype=torch.long), persistent=False
            )
            self.register_buffer(
                "has_position", torch.tensor(has, dtype=torch.float32), persistent=False
            )
            phased = (
                (lambda name: name == "ball")
                if config.state_position_rope_ego_only and config.state_position_rope_ball
                else (lambda name: not config.state_position_rope_ego_only)
            )
            groups = [
                (name, [c for c in cols if c not in location] if phased(name) else cols)
                for name, cols in groups
            ]
        self.ego_only_position = config.state_position_rope and config.state_position_rope_ego_only
        if config.state_position_rope_ego_only and not config.state_position_rope:
            raise ValueError("state_position_rope_ego_only needs state_position_rope")
        if config.state_position_rope_ball and not config.state_position_rope_ego_only:
            raise ValueError("state_position_rope_ball only narrows state_position_rope_ego_only")
        env, cars = split_entities(groups, config.n_players, spec.schema.player_group)

        self.n_env = len(env)
        self.n_entities = self.n_env + len(cars) + (1 if config.maps else 0)

        # One encoder per env group (their widths differ), one shared across the car slots.
        self.env_widths = [len(cols) for _, cols in env]
        self.register_buffer(
            "env_columns",
            torch.tensor([i for _, cols in env for i in cols], dtype=torch.long),
            persistent=False,
        )
        self.env_encoders = nn.ModuleList(nn.Linear(width, h) for width in self.env_widths)
        self.register_buffer("car_columns", torch.tensor(cars, dtype=torch.long), persistent=False)
        self.car_encoder = nn.Linear(len(cars[0]), h)
        if self.ego_only_position:
            car_location_mask = torch.zeros(len(cars[0]), dtype=torch.bool)
            car_location_mask[self.car_location_index] = True
            self.register_buffer("car_location_mask", car_location_mask, persistent=False)
            also_phased = torch.zeros(self.n_entities)
            if config.state_position_rope_ball:
                also_phased[[name for name, _ in env].index("ball")] = 1.0
            self.register_buffer("also_phased", also_phased, persistent=False)
        self.map_embedding = nn.Embedding(len(config.maps), h) if config.maps else None

        self.entity_embedding = nn.Embedding(self.n_entities, h)
        self.ego_embedding = nn.Embedding(2, h)
        self.null_embedding = nn.Embedding(self.n_entities, h)
        self.register_buffer(
            "entity_ids", torch.arange(self.n_entities, dtype=torch.long), persistent=False
        )

    def forward(
        self,
        features: torch.Tensor,
        slot: torch.Tensor,
        drop_state: torch.Tensor | None = None,
        map_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # features: (b, t, spec.dim) normalized states; slot: (b,); drop_state: (b,) bool;
        # map_id: (b,) long, required iff `maps` is configured
        b = features.shape[0]
        env_features = features.index_select(-1, self.env_columns).split(self.env_widths, dim=-1)
        tokens = [
            encoder(group)[..., None, :] for encoder, group in zip(self.env_encoders, env_features)
        ]
        car_features = features.index_select(-1, self.car_columns.reshape(-1))
        car_features = car_features.unflatten(-1, self.car_columns.shape)
        if self.ego_only_position:
            # The ego's location is a rotary phase instead, so it must not also be content.
            is_ego_car = F.one_hot(slot, self.car_columns.shape[0]).bool()
            car_features = car_features.masked_fill(
                is_ego_car[:, None, :, None] & self.car_location_mask, 0.0
            )
        tokens.append(self.car_encoder(car_features))
        if self.map_embedding is not None:
            assert map_id is not None, "`maps` is configured but no map_id was passed"
            map_token = self.map_embedding(map_id)[:, None, None]
            tokens.append(map_token.expand(-1, features.shape[1], -1, -1))
        out = torch.cat(tokens, dim=-2) + self.entity_embedding(self.entity_ids)

        # Mark which car token is the ego car, whose camera this clip is rendered from.
        is_ego = torch.zeros(b, self.n_entities, dtype=torch.long, device=features.device)
        is_ego.scatter_(1, (slot + self.n_env)[:, None], 1)
        out = out + self.ego_embedding(is_ego)[:, None]

        if drop_state is not None:
            null = self.null_embedding(self.entity_ids)
            out = torch.where(drop_state[:, None, None, None], null, out)
        return out

    def positions(
        self,
        state: torch.Tensor,
        drop_state: torch.Tensor | None = None,
        slot: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Raw (b, t, n_entities, 3) entity locations from the unnormalized state: zeros --
        an identity rotation -- for entities that have none (game, map), for null-conditioned
        samples, which must stay position-free for guidance to hold, and, under
        `state_position_rope_ego_only`, for every entity but the ego car (and the ball, under
        `state_position_rope_ball`)."""
        pos = torch.nan_to_num(state).index_select(-1, self.position_columns.reshape(-1))
        pos = pos.unflatten(-1, self.position_columns.shape) * self.has_position[:, None]
        if self.ego_only_position:
            assert slot is not None, "the ego-only phase needs the ego slot"
            ego = F.one_hot(slot + self.n_env, self.n_entities).to(pos.dtype)
            pos = pos * (ego + self.also_phased)[:, None, :, None]
        if drop_state is not None:
            pos = torch.where(drop_state[:, None, None, None], torch.zeros_like(pos), pos)
        return pos


class VideoDiTBlock(nn.Module):
    """One video layer: spatial self-attention, causal temporal self-attention (when
    `time_attention`), cross-attention onto the frame's state tokens (when `state_attention`),
    MLP, each AdaLN-Zero gated on the diffusion-time conditioning. The dual-stream model's video
    stream runs the same block, with `gating` and state tokens `state_dim` wide."""

    def __init__(
        self,
        config: VideoNeuralRendererConfig,
        time_attention: bool,
        state_attention: bool,
        gating: bool = False,
        state_dim: int | None = None,
    ):
        super().__init__()
        dim = config.hidden_dim
        attn_config = SelfAttentionConfig(
            embed_dim=dim,
            num_heads=config.n_head,
            num_kv_heads=config.n_kv_head,
            gating=gating,
        )
        self.spatial_ln = AdaLNZero(dim, dim)
        self.spatial_attn = SelfAttention(attn_config, causal=False)
        self.time_ln, self.time_attn = None, None
        if time_attention:
            self.time_ln = AdaLNZero(dim, dim)
            self.time_attn = SelfAttention(
                attn_config, causal=True, context_window_length=config.attention_context
            )
        self.state_ln, self.state_attn = None, None
        if state_attention:
            self.state_ln = AdaLNZero(dim, dim)
            self.state_attn = CrossAttention(attn_config, context_dim=state_dim)
        self.mlp_ln = AdaLNZero(dim, dim)
        self.mlp = FeedForward(dim)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        state_tokens: torch.Tensor,
        spatial_rotary_emb: tuple[torch.Tensor, torch.Tensor],
        temporal_rotary_emb: tuple[torch.Tensor, torch.Tensor],
        state_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        kv_cache: KVCache | None = None,
        return_kv: bool = False,
    ) -> tuple[torch.Tensor, KVCache | None]:
        # x: (b, t, s, c); cond: (b, t, 1, c) broadcasts over the s tokens;
        # state_tokens: (b, t, n_entities, c_state), cross-attended within each frame,
        # their keys rotated by state_rotary_emb (b, t, n_entities, head_dim) when set.
        # With kv_cache, x must be a single frame and temporal_rotary_emb must
        # cover all positions (cache + current), matching SelfAttention's contract.
        b = x.shape[0]
        normed, gate = self.spatial_ln(x, cond)
        y = self.spatial_attn(
            rearrange(normed, "b t s c -> (b t) s c"), rotary_emb=spatial_rotary_emb
        )
        x = x + gate * rearrange(y, "(b t) s c -> b t s c", b=b)
        to_cache = None
        if self.time_attn is not None:
            normed, gate = self.time_ln(x, cond)
            y = self.time_attn(
                rearrange(normed, "b t s c -> (b s) t c"),
                rotary_emb=temporal_rotary_emb,
                kv_cache=kv_cache,
                return_kv=return_kv,
            )
            if return_kv:
                y, to_cache = y
            x = x + gate * rearrange(y, "(b s) t c -> b t s c", b=b)
        if self.state_attn is not None:
            normed, gate = self.state_ln(x, cond)
            context_rotary_emb = None
            if state_rotary_emb is not None:
                context_rotary_emb = tuple(
                    rearrange(f, "b t e c -> (b t) 1 e c") for f in state_rotary_emb
                )
            y = self.state_attn(
                rearrange(normed, "b t s c -> (b t) s c"),
                rearrange(state_tokens, "b t e c -> (b t) e c"),
                context_rotary_emb=context_rotary_emb,
            )
            x = x + gate * rearrange(y, "(b t) s c -> b t s c", b=b)
        normed, gate = self.mlp_ln(x, cond)
        return x + gate * self.mlp(normed), to_cache


class VideoRendererBackbone(nn.Module):
    def __init__(
        self,
        config: VideoNeuralRendererConfig,
        latent_dim: int,
        latent_height: int,
        latent_width: int,
        temporal_downsampling: int = 1,
    ):
        super().__init__()
        self.config = config
        self.latent_dim = latent_dim
        self.latent_height = latent_height
        self.latent_width = latent_width
        self.n_tokens = latent_height * latent_width
        # A temporally downsampling codec gives one latent frame per `temporal_downsampling`
        # video frames. States stay at the video rate everywhere in this class: a latent
        # frame cross-attends to the entity tokens of every video frame it covers.
        self.temporal_downsampling = temporal_downsampling
        self.states_hold = 1
        if config.states_fps is not None:
            self.states_hold, remainder = divmod(config.fps, config.states_fps)
            assert remainder == 0 and temporal_downsampling % self.states_hold == 0, (
                f"states at {config.states_fps} fps do not tile {config.fps} fps video in "
                f"latent frames of {temporal_downsampling}"
            )
        assert config.fps % temporal_downsampling == 0, (
            f"{config.fps} fps does not divide into latent frames of {temporal_downsampling}"
        )

        self.spec = PhysicalStateSpec(
            tuple(config.exclude_physical_states), schema=config.state_schema
        )
        self.normalizer = StateNormalizer(self.spec.dim)
        if config.stats_path is not None:
            self.normalizer.load_stats(
                config.stats_path, self.spec.field_names, self.spec.flag_indices()
            )
        else:
            logger.warning("No stats_path: neutral normalization (identity)")

        h = config.hidden_dim
        self.tau_embedding = DiffusionTimeEmbedding(h)
        self.slot_embedding = nn.Embedding(config.n_players, h)
        self.latent_proj = nn.Linear(latent_dim, h)
        self.spatial_rope = SpatialRoPE2D(h // config.n_head)
        self.temporal_rope = RoPE(h // config.n_head, fps=config.fps // temporal_downsampling)
        # Which video frame of its latent frame a state token speaks for.
        self.subframe_embedding = (
            nn.Embedding(temporal_downsampling, h) if temporal_downsampling > 1 else None
        )
        self.state_tokenizer = StateTokenizer(config, self.spec)
        self.state_rope = (
            PositionRoPE3D(h // config.n_head, extent=self.spec.schema.rope_extent)
            if config.state_position_rope
            else None
        )
        self.blocks = nn.ModuleList(
            VideoDiTBlock(
                config,
                time_attention=has_time_attention(config, i),
                state_attention=i % config.state_attention_every == 0,
            )
            for i in range(config.n_layers)
        )
        self.final_norm = nn.LayerNorm(h, elementwise_affine=False)
        self.final_modulation = nn.Linear(h, 2 * h)
        self.head = nn.Linear(h, latent_dim)

        zero_init_gates(self)

    def _pre_embed(self, state: torch.Tensor) -> torch.Tensor:
        return self.normalizer.normalize_abs(torch.nan_to_num(state))

    def n_latent_frames(self, state: torch.Tensor) -> int:
        """Latent frames a video-rate state stream covers."""
        t, td = state.shape[1], self.temporal_downsampling
        assert t % td == 0, f"{t} state frames do not fill whole groups of {td}"
        return t // td

    def _state_window(self, state: torch.Tensor, start: int, n: int = 1) -> torch.Tensor:
        """The video-rate states of `n` latent frames from latent index `start`."""
        td = self.temporal_downsampling
        return state[:, start * td : (start + n) * td]

    def _fold_subframes(self, x: torch.Tensor) -> torch.Tensor:
        """Per-entity rows at the video rate, (b, t * td, n, ...), to one set per latent
        frame, (b, t, td * n, ...)."""
        if self.temporal_downsampling == 1:
            return x
        return rearrange(x, "b (t k) n ... -> b t (k n) ...", k=self.temporal_downsampling)

    def _embed(
        self,
        z_t: torch.Tensor,
        state: torch.Tensor,
        slot: torch.Tensor,
        tau: torch.Tensor,
        drop_state: torch.Tensor | None = None,
        map_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        b, t = z_t.shape[:2]
        assert state.shape[1] == t * self.temporal_downsampling, (
            f"{state.shape[1]} state frames for {t} latent frames at temporal downsampling "
            f"{self.temporal_downsampling}"
        )
        state = hold_states(state, self.states_hold)
        tau_emb = self.tau_embedding(tau[:, :, None, None, None]).reshape(b, t, 1, -1)
        state_tokens = self.state_tokenizer(self._pre_embed(state), slot, drop_state, map_id)
        if self.subframe_embedding is not None:
            sub = torch.arange(state.shape[1], device=state.device) % self.temporal_downsampling
            state_tokens = state_tokens + self.subframe_embedding(sub)[None, :, None]
        state_tokens = self._fold_subframes(state_tokens)
        state_rotary = None
        if self.state_rope is not None:
            positions = self.state_tokenizer.positions(state, drop_state, slot)
            state_rotary = self.state_rope(self._fold_subframes(positions))
        x = self.latent_proj(z_t) + self.slot_embedding(slot)[:, None, None]
        return x, tau_emb, state_tokens, state_rotary

    def forward(
        self,
        z_t: torch.Tensor,
        state: torch.Tensor,
        slot: torch.Tensor,
        tau: torch.Tensor,
        drop_state: torch.Tensor | None = None,
        map_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # z_t: (b, t, s, c_latent); state: (b, t, D); slot: (b,); tau: (b, t)
        x, cond, state_tokens, state_rotary = self._embed(z_t, state, slot, tau, drop_state, map_id)
        spatial_rotary_emb = self.spatial_rope(self.latent_height, self.latent_width, z_t.device)
        temporal_rotary_emb = self.temporal_rope(z_t.shape[1], z_t.device)
        for block in self.blocks:
            x, _ = block(
                x, cond, state_tokens, spatial_rotary_emb, temporal_rotary_emb, state_rotary
            )
        return modulated_head(self, x, cond)

    def forward_streaming(
        self,
        z_t: torch.Tensor,
        state: torch.Tensor,
        slot: torch.Tensor,
        tau: torch.Tensor,
        kv_caches: list[KVCache | None] | None = None,
        return_kv: bool = False,
        drop_state: torch.Tensor | None = None,
        map_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[KVCache | None] | None]:
        """Uncompiled forward with temporal kv-cache plumbing for streaming inference.

        With kv_caches set, z_t must be the single frame that follows them. Returned caches
        hold only this call's frames; the caller appends them with `append_caches`.

        Temporal positions are taken from the cache length rather than from an absolute frame
        index: RoPE only ever sees query-key differences, and once the cache is windowed the
        absolute index no longer says how many keys are actually there.
        """
        x, cond, state_tokens, state_rotary = self._embed(z_t, state, slot, tau, drop_state, map_id)
        spatial_rotary_emb = self.spatial_rope(self.latent_height, self.latent_width, z_t.device)
        cached = 0 if kv_caches is None else cache_length(kv_caches)
        temporal_rotary_emb = self.temporal_rope(cached + z_t.shape[1], z_t.device)
        new_caches: list[KVCache | None] = []
        for i, block in enumerate(self.blocks):
            x, to_cache = block(
                x,
                cond,
                state_tokens,
                spatial_rotary_emb,
                temporal_rotary_emb,
                state_rotary,
                kv_cache=kv_caches[i] if kv_caches is not None else None,
                return_kv=return_kv,
            )
            new_caches.append(to_cache)
        return modulated_head(self, x, cond), new_caches if return_kv else None

    def flow_matching_loss(
        self,
        z_1: torch.Tensor,
        state: torch.Tensor,
        slot: torch.Tensor,
        map_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z_0 = torch.randn_like(z_1)
        # Diffusion forcing: an independent noise level per (sample, frame).
        tau = torch.rand(z_1.shape[:2], device=z_1.device)
        z_t = tau[:, :, None, None] * z_1 + (1 - tau[:, :, None, None]) * z_0
        # Whole-sample state dropout: the granularity guidance uses at sampling time.
        drop_state = torch.rand(z_1.shape[0], device=z_1.device) < self.config.dropout_state_prob
        pred_v = self(z_t, state, slot, tau, drop_state=drop_state, map_id=map_id)
        return F.mse_loss(pred_v.float(), (z_1 - z_0).float())

    def _guided_inputs(
        self,
        state: torch.Tensor,
        slot: torch.Tensor,
        cfg_scale: float,
        map_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Stack a state-conditioned and a null-conditioned copy along the batch dimension.

        Guidance then costs one doubled forward per step instead of two separate ones, and
        the kv-caches of both branches stay in lockstep for free.
        """
        if cfg_scale == 1.0:
            return state, slot, map_id, None
        b = state.shape[0]
        drop_state = torch.zeros(2 * b, dtype=torch.bool, device=state.device)
        drop_state[b:] = True
        map_id = map_id if map_id is None else map_id.repeat(2)
        return state.repeat(2, 1, 1), slot.repeat(2), map_id, drop_state

    @torch.no_grad()
    def stream_latents(
        self,
        state: torch.Tensor,
        slot: torch.Tensor,
        z_context: torch.Tensor,
        n_steps: int,
        schedule_type: str,
        cfg_scale: float = 1.0,
        noise_level: float | None = 0.2,
        map_id: torch.Tensor | None = None,
    ) -> Iterator[torch.Tensor]:
        """Autoregressive frame-by-frame denoising with a sliding temporal kv-cache.

        Yields one clean latent frame (b, 1, s, c) at a time, so callers can decode each frame
        as it lands (the real-time serving pattern) or just collect them.

        Mirrors the latent world model's `denoise_streaming`. state covers context + generated
        frames (b, t_total, D); z_context holds the clean context latents (b, t_ctx, s, c). The
        cache is a FIFO of attention_context - 1 frames -- each generated frame runs the full
        diffusion schedule attending to exactly the window it trained with, itself included --
        then slides forward by one.

        The prompt is cached at tau=1 because it really is clean video. A *generated* frame is
        re-noised to tau = 1 - noise_level before being cached, so the keys and values the next
        frame attends to come from that noised latent at that tau -- a pair the model saw during
        training, unlike tau=1, which `torch.rand` never samples. noise_level=None instead reuses
        the last diffusion step's forward, caching the frame at tau=timesteps[-2].

        Under guidance both branches share one latent trajectory but keep their own caches, so
        the context pass is doubled too: the cached activations of the context frames depend on
        the state through cross-attention.
        """
        b, t_total = state.shape[0], self.n_latent_frames(state)
        t_ctx = z_context.shape[1]
        window = self.config.attention_context
        window = None if window is None else window - 1
        device = state.device
        timesteps = build_inference_schedule(n_steps, device, schedule_type)
        state, slot, map_id, drop_state = self._guided_inputs(state, slot, cfg_scale, map_id)
        guided = drop_state is not None
        n = state.shape[0]

        def branches(z: torch.Tensor) -> torch.Tensor:
            return z.repeat(2, 1, 1, 1) if guided else z

        _, caches = self.forward_streaming(
            branches(z_context),
            self._state_window(state, 0, t_ctx),
            slot,
            torch.ones(n, t_ctx, device=device),
            return_kv=True,
            drop_state=drop_state,
            map_id=map_id,
        )
        assert caches is not None
        # The prompt is usually longer than the rollout window; start the cache at capacity.
        caches = trim_caches(caches, window)

        for i in range(t_ctx, t_total):
            state_i = self._state_window(state, i)
            z_i = torch.randn(b, 1, self.n_tokens, self.latent_dim, device=device)
            new_caches = None
            last = len(timesteps) - 2
            for step, (t0, t1) in enumerate(itertools.pairwise(timesteps)):
                return_kv = noise_level is None and step == last
                pred_v, step_caches = self.forward_streaming(
                    branches(z_i),
                    state_i,
                    slot,
                    t0.expand(n, 1),
                    kv_caches=caches,
                    return_kv=return_kv,
                    drop_state=drop_state,
                    map_id=map_id,
                )
                if return_kv:
                    new_caches = step_caches
                z_i = z_i + (t1 - t0) * apply_guidance(pred_v, cfg_scale)
            if noise_level is not None:
                tau_cache = 1.0 - noise_level
                z_cache = tau_cache * z_i + (1 - tau_cache) * torch.randn_like(z_i)
                _, new_caches = self.forward_streaming(
                    branches(z_cache),
                    state_i,
                    slot,
                    torch.full((n, 1), tau_cache, device=device),
                    kv_caches=caches,
                    return_kv=True,
                    drop_state=drop_state,
                    map_id=map_id,
                )
            assert new_caches is not None
            caches = append_caches(caches, new_caches, window)
            yield z_i


def hold_states(states: torch.Tensor, hold: int) -> torch.Tensor:
    """Video-rate states (b, t, d) at 1/`hold` the rate: the last state of each group of
    `hold` frames repeated over the group."""
    if hold == 1:
        return states
    return states[:, hold - 1 :: hold].repeat_interleave(hold, dim=1)


def has_time_attention(config, layer: int) -> bool:
    """Temporal attention every `time_attention_every` layers, and always on the last one."""
    return layer % config.time_attention_every == 0 or layer == config.n_layers - 1


def zero_init_gates(backbone: nn.Module) -> None:
    """The generic init, then every AdaLN-Zero projection and the modulated output head at
    zero: every gated branch starts as an identity and the backbone predicts zero velocity."""
    backbone.apply(init_weights)
    for module in backbone.modules():
        if isinstance(module, AdaLNZero):
            nn.init.zeros_(module.projection.weight)
            nn.init.zeros_(module.projection.bias)
    for layer in (backbone.final_modulation, backbone.head):
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)


def modulated_head(backbone: nn.Module, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
    """The backbone's output head on its final, conditioned shift/scale-modulated norm."""
    gamma, beta = backbone.final_modulation(cond).chunk(2, dim=-1)
    return backbone.head((1 + gamma) * backbone.final_norm(x) + beta)


def apply_guidance(pred: torch.Tensor, cfg_scale: float) -> torch.Tensor:
    """Classifier-free guidance on a batch stacked as (conditional, unconditional)."""
    if cfg_scale == 1.0:
        return pred
    v_cond, v_uncond = pred.chunk(2)
    return v_uncond + cfg_scale * (v_cond - v_uncond)


def keep_last(t: torch.Tensor, window: int | None) -> torch.Tensor:
    """Keep the last `window` frames along dim 1. None keeps everything.

    Written as an explicit start index rather than `t[:, -window:]` because a window of 0 -- the
    1-frame arm, which gets no context at all -- makes the negative form keep the whole tensor.
    """
    if window is None:
        return t
    return t[:, max(0, t.shape[1] - window) :]


def trim_caches(caches: list[KVCache | None], window: int | None) -> list[KVCache | None]:
    """Every layer's temporal kv-cache cut to its last `window` frames."""
    return [
        None if c is None else (keep_last(c[0], window), keep_last(c[1], window)) for c in caches
    ]


def append_caches(
    caches: list[KVCache | None], new_caches: list[KVCache | None], window: int | None
) -> list[KVCache | None]:
    """Slide temporal kv-caches by one frame, dropping the oldest to hold `window`.

    A constant-length FIFO, the same shape as the latent world model's cache update in
    `denoise_streaming`: drop the frame that falls out of the front, append the new one.
    `SelfAttention` only trims the kv it hands back from a single call, so without this the
    cache would grow across the whole rollout and keep asking the temporal RoPE about
    query-key offsets that were never trained. Layers without temporal attention cache None.
    """
    return trim_caches(
        [
            None
            if old is None or new is None
            else tuple(torch.cat(p, dim=1) for p in zip(old, new))
            for old, new in zip(caches, new_caches)
        ],
        window,
    )


def cache_length(kv_caches: list[KVCache | None]) -> int:
    """How many frames the temporal caches hold. Layers without temporal attention cache None."""
    for cache in kv_caches:  # a plain loop: `next` on a generator breaks the compiled graph
        if cache is not None:
            return cache[0].shape[1]
    return 0


class FrozenCodecModel(nn.Module):
    """A model of clips in a frozen video codec's normalized latent space: the renderer and the
    dual-stream model. The subclass builds `self.backbone` on `backbone_geometry()`."""

    CONFIG_FILENAME = "video_neural_renderer_config.yaml"

    def __init__(self, codec_checkpoint: str | None, video_size: tuple[int, int] | None = None):
        super().__init__()
        assert codec_checkpoint is not None
        self.codec = VideoCodec.load_from_checkpoint(
            resolve_checkpoint(codec_checkpoint), device="cpu"
        )
        if video_size is not None:
            # Run the (resolution-free, RoPE-only) codec at another frame size than it was
            # trained at, e.g. ViZDoom's 4:3 at 288 x 384 (a 9 x 12 latent grid): the latent
            # grid, the loaders' resize and the codec's own preprocessing all follow this.
            height, width = video_size
            sd = self.codec.spatial_downsampling
            assert height % sd == 0 and width % sd == 0, f"{video_size} is not a multiple of {sd}"
            self.codec.config.encoder.video.height = height
            self.codec.config.encoder.video.width = width
        self.codec.requires_grad_(False)
        self.codec.eval()
        assert self.codec.info_from_checkpoint is not None
        self.latent_mean, self.latent_std = self.codec.info_from_checkpoint["latent_mean_std"]
        self.info_from_checkpoint: dict | None = None

    def backbone_geometry(self) -> dict[str, int]:
        video = self.codec.config.encoder.video
        return {
            "latent_dim": self.codec.latent_dim,
            "latent_height": video.height // self.codec.spatial_downsampling,
            "latent_width": video.width // self.codec.spatial_downsampling,
            "temporal_downsampling": self.codec.temporal_downsampling,
        }

    def train(self, mode: bool = True):
        super().train(mode)
        self.codec.eval()
        return self

    @property
    def device(self) -> torch.device:
        return self.backbone.head.weight.device

    def _decode_latents(self, z: torch.Tensor) -> torch.Tensor:
        """Decode (b, t, s, c) normalized latents to (b, t, 3, H, W) video in [0, 1]."""
        z = rearrange(z, "b t (h w) c -> b t c h w", h=self.backbone.latent_height)
        video = self.codec.decode(z * self.latent_std + self.latent_mean)
        return (video * 0.5 + 0.5).clamp(0, 1)

    def save_checkpoint(self, checkpoint_path: str | Path, extra_data: dict | None = None) -> None:
        save_checkpoint(self, checkpoint_path, self.CONFIG_FILENAME, extra_data)


class VideoNeuralRenderer(FrozenCodecModel):
    def __init__(self, config: VideoNeuralRendererConfig):
        super().__init__(config.codec_checkpoint, config.video_size)
        self.config = config
        self.backbone = VideoRendererBackbone(config, **self.backbone_geometry())

    @torch.no_grad()
    def encode_frames(self, video: torch.Tensor) -> torch.Tensor:
        # The codec encoder uses causal 3D convs: encode the clip jointly, never
        # chunked along time (chunk over the batch dim instead if memory is tight).
        _, encoder_output = self.codec.encode(video.float() / 255.0, trim_video=False)
        return self.normalize_latents(encoder_output.z)

    def normalize_latents(self, z: torch.Tensor) -> torch.Tensor:
        """Raw codec latents (b, t, c, h, w) -- fresh from the encoder or precomputed -- to the
        backbone's normalized token layout (b, t, (h w), c)."""
        z = (z - self.latent_mean) / self.latent_std
        return rearrange(z, "b t c h w -> b t (h w) c")

    def forward(self, batch: Batch) -> dict[str, torch.Tensor]:
        if batch.latents is not None:
            z_1 = self.normalize_latents(batch.latents)
        else:
            z_1 = self.encode_frames(batch.video)
        loss = self.backbone.flow_matching_loss(
            z_1, batch.physical_states, batch.slot, batch.map_id
        )
        return {"loss_total": loss}

    @torch.no_grad()
    def sample_rollout_streaming(
        self,
        context_video: torch.Tensor,
        states: torch.Tensor,
        slot: torch.Tensor,
        decoder_context: int = 16,
        n_steps: int | None = None,
        cfg_scale: float | None = None,
        map_id: torch.Tensor | None = None,
        decoder_kv_cache: bool = False,
    ) -> torch.Tensor:
        """The real-time serving loop: denoise one frame, decode it, repeat.

        Each frame is decoded as it lands. By default that re-decodes the last
        `decoder_context` latents and keeps the newest frame -- the interactive player's
        `decoder_context_frames` pattern -- so every frame costs `decoder_context` decoder
        passes. With `decoder_kv_cache`, the decoder's temporal attention keeps a sliding
        kv-cache of the last `decoder_context - 1` frames instead and decodes each latent
        once: same window length, but a cached frame's keys carry its own past, so the
        receptive field compounds over layers where re-decoding starts afresh at the window.
        The prompt frames are decoded once, jointly.

        Returns (b, t_total, 3, H, W) in [0, 1] at the video rate - a temporally downsampling
        codec decodes each generated latent into `temporal_downsampling` frames - and the
        prompt's own frames come first, as the codec reconstruction of it.
        """
        td = self.backbone.temporal_downsampling
        assert context_video.shape[1] % td == 0, (
            f"a {context_video.shape[1]}-frame prompt does not fill whole latent frames of {td}"
        )
        t_ctx = context_video.shape[1] // td  # latent frames
        t_total = self.backbone.n_latent_frames(states)
        z_context = self.encode_frames(context_video)
        frame_iter = self.backbone.stream_latents(
            states,
            slot,
            z_context,
            n_steps or self.config.n_sampling_steps,
            self.config.schedule_type,
            cfg_scale if cfg_scale is not None else self.config.cfg_scale,
            self.config.noise_level,
            map_id=map_id,
        )

        if decoder_kv_cache:
            decoded, caches = self._decode_latents_streaming(z_context, None)
            window = decoder_context - 1
            caches = trim_caches(caches, window)
            frames = [decoded]
            for _ in range(t_ctx, t_total):
                frame, new_caches = self._decode_latents_streaming(next(frame_iter), caches)
                frames.append(frame)
                caches = append_caches(caches, new_caches, window)
            return torch.cat(frames, dim=1)

        decoded = [self._decode_latents(z_context)]
        z_recent = z_context[:, -decoder_context:]
        for _ in range(t_ctx, t_total):
            z_i = next(frame_iter)
            z_recent = torch.cat([z_recent, z_i], dim=1)[:, -decoder_context:]
            decoded.append(self._decode_latents(z_recent)[:, -td:])
        return torch.cat(decoded, dim=1)

    def _decode_latents_streaming(
        self, z: torch.Tensor, kv_caches: list[KVCache | None] | None
    ) -> tuple[torch.Tensor, list[KVCache | None]]:
        """`_decode_latents` through the decoder's temporal kv-cache; returns the caches of
        the frames just decoded."""
        z = rearrange(z, "b t (h w) c -> b t c h w", h=self.backbone.latent_height)
        video, caches = self.codec.decode_streaming(
            z * self.latent_std + self.latent_mean, kv_caches, return_kv=True
        )
        assert caches is not None
        return (video * 0.5 + 0.5).clamp(0, 1), caches

    @classmethod
    def load_from_checkpoint(
        cls, checkpoint_path: str | Path, device: str | torch.device | None = None
    ) -> VideoNeuralRenderer:
        checkpoint_path = resolve_checkpoint(checkpoint_path)
        config_raw = load_architecture_config(checkpoint_path, cls.CONFIG_FILENAME)
        config_raw.pop("_target_", None)
        # Retired knobs still present in older run configs.
        for retired in (
            "n_frames",
            "n_context_frames",
            "init_backbone_from",
            "state_fourier_freqs",
            "state_score_bins",
            "normalization",
        ):
            config_raw.pop(retired, None)
        config_raw["stats_path"] = None
        model = cls(VideoNeuralRendererConfig.model_validate(config_raw))
        # Checkpoints from the retired-symlog-buffers era (the Figure 3 renderer) carry extra
        # normalizer keys; the renderer never symlogged (all-False masks), so dropping them is
        # exact. The affine center/scale buffers still arrive from the checkpoint.
        return load_weights(
            model.to(device), checkpoint_path, device, drop_prefix="backbone.normalizer.symlog"
        )


def _find_config(checkpoint_path: str | Path) -> Path:
    return find_config(checkpoint_path, VideoNeuralRenderer.CONFIG_FILENAME)
