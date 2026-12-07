"""Diffusion-forced world model over Rocket League physical states (no pixels).

One training sample per MATCH: one canonically-ordered state sequence (cars sorted by
(team, player_id), slots 0-1 team 0) plus every perspective's key presses (P, T, K) in
ascending player_id order; the model routes each perspective's actions to its player's car
slot by player_id rank. 4-player matches only for now.

TOKENS - P car tokens per frame, nothing else: token (t, s) is the sum of three MLP
projections of frame t's normalized state - car slot s's own dims, the ball dims and the
game dims - so every token carries the full frame and the shared head can decode all of it.
Each layer is one self-attention over all tokens, causal in time with a `context_length`
horizon and full within a frame, followed by one MLP; both branches are AdaLN-Zero gated on
the per-token conditioning (tau embedding + that car's encoded action, one frame in the
past: token t is conditioned on a_{t-1}, the action that produced frame t). Rotary embeddings
run on two axes - relative frame distance on most of the head dims, car slot on the rest -
so a pure-noise token still knows which car it is and which past tokens are its own.

DIFFUSION FORCING with rectified flow: per frame tau ~ U(0, 1), z_tau = tau z1 + (1 - tau) z0
with z0 ~ N(0, I), and the head predicts the velocity v = z1 - z0 under a frame-validity-
masked MSE. Every column is plain z-scored, flags included. The car dims of the target are
read from each slot's own token; the game+ball dims are predicted by ALL FOUR tokens and
each prediction is penalized (an ensemble; the rollout averages them).

TEACHER FORCING (`teacher_forced`, a training option): diffusion forcing denoises every
frame against a noisy past the rollout never produces; with the option on, training runs a
dual layout - the T clean frames (tau = 1) followed by the same T frames noised - and the
attention mask lets each noisy frame see only the clean frames strictly before it plus its
own tokens, never its clean twin. That trains exactly the conditional the rollout samples
from (clean cached context, one noised frame), at twice the token count per step. The loss
reads only the noisy half; inference is identical under both options.

Actions are dropped per (sample, frame, car) with probability `action_dropout` during
training (the conditioning contribution becomes zero), which makes both ego-only inference
and classifier-free guidance in-distribution. At inference only the ego car (lowest
player_id, the perspective in row 0) is conditioned unless `conditioned` is passed;
`ego_actions_only` restricts training to that same car, leaving the dropout as the only
source of the null.

INFERENCE - streaming denoise per frame against a sliding KV window of `context_length`
frames: the context is cached at tau = 1, every new frame is integrated from pure noise over
`n_diffusion_steps` velocity steps (optionally guided: cfg_scale != 1 contrasts against the
action-unconditioned velocity), finalized in raw space (clamped to the stats' observed
min/max, flags snapped at 0.5, scores rounded, quaternions renormalized, positions kept out
of the walls), and cached at tau = 1 - inference_noise_level (0 = clean). The KV cache
stores pre-rotary keys and positions are window-relative, so an endless serving session
never sees growing rotary positions.
"""

from __future__ import annotations

import functools
import itertools
import logging
import math
from pathlib import Path
from typing import Literal, NamedTuple

import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict
from torch import nn

from data.batch import Batch
from data.physical_states import (
    N_CARS,
    PhysicalStateSpec,
    StateSchema,
    canonicalize_quaternions,
    get_schema,
)
from ml_utils.attention import QKLayerNorm, apply_rotary_emb
from ml_utils.utils import init_weights
from physical_world_model.physical_state_stats import load_final
from training.checkpoints import (
    find_config,
    load_architecture_config,
    load_weights,
    resolve_checkpoint,
    save_checkpoint,
)
from training.self_forcing import rollout_mode, sample_split, splice
from world_model.layers.timestep_encoder import get_timestep_embedding
from world_model.layers.transformer import FeedForward
from world_model.utils import build_inference_schedule

logger = logging.getLogger(__name__)

MIN_SCALE = 1e-4  # std guard for near-constant dims

# Arena geometry: |y| may exceed the back wall only inside a goal mouth. The per-dim
# min/max clamps span arena+goals, so without this a state can sit inside a wall.
FIELD_Y = 5120.0
GOAL_HALF_WIDTH = 893.0
GOAL_HEIGHT = 642.8

# The families the per-dimension losses and errors are broken down by.
FAMILIES = ("position", "velocity", "orientation", "angular_velocity", "game_clock", "boost")

KVCache = tuple[torch.Tensor, torch.Tensor]


class FrozenContext(NamedTuple):
    """The KV window of one generated frame, prepared once for its whole sampler.

    Every denoise step of a frame attends the same cached window at the same window-relative
    positions, yet the cached path re-rotates all of its PRE-rotary keys and rebuilds the
    rotary table on every trunk call (n_diffusion_steps + 1 times per frame, twice that under
    CFG). This holds the result instead: per layer the window's keys already rotated, in the
    (B, H_kv, S, hd) layout attention consumes, and its values as cached (B, S, H_kv, hd);
    plus the rotary rows of the new frame's tokens. Rotary is elementwise, so the keys and
    every later op are bit-identical to the re-rotating path (test_frozen_context_*).
    """

    layers: list[KVCache]
    rotary: tuple[torch.Tensor, torch.Tensor]


class PhysicalWorldModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_players: int = 4
    action_dim: int = 19
    stats_path: str | None = None
    # data.physical_states schema of the states (rocket_league: the paper's;
    # rocket_league_abilities: the same plus the RoLeSynth ability car fields; vizdoom_v1: one
    # perspective, the ego in player slot 0, ego actions only, no player_id routing).
    state_schema: str = "rocket_league"
    # What the DATALOADER excluded - defines the loaded input layout. cars.player_id must be
    # kept in it (action routing reads it); the model drops it from the modeled dims itself.
    exclude_physical_states: tuple[str, ...] = ("cars.is_local",)
    hidden_dim: int = 1024
    n_head: int = 8
    n_kv_heads: int = 4
    n_layers: int = 10
    fps: int = 20
    clip_length: int = 40  # training window, in frames at `fps`
    # Attention horizon in past frames: the training mask when it is shorter than the clip,
    # and the rollout's sliding KV window.
    context_length: int = 39
    # Per-(sample, frame, car) probability of zeroing a car's action conditioning during
    # training; what makes ego-only inference and classifier-free guidance in-distribution.
    action_dropout: float = 0.1
    # Condition the ego car alone during training too, the way inference does, instead of
    # letting the model read all four action streams. The dropout above still applies.
    ego_actions_only: bool = False
    # Which car `ego_actions_only` conditions in TRAINING. "rank0" is the lowest player_id, which
    # the (team, player_id) slot order always puts in slot 0 or 2 - but an eval conditions the
    # video's ego, which is in slot 1 or 3 in about half the clips. "random" draws one car per
    # match uniformly, so every slot is trained as the conditioned one. Inference is unchanged.
    conditioned_car: Literal["rank0", "random"] = "rank0"
    # Train against CLEAN context instead of the diffusion-forced noisy past: the dual
    # clean/noisy layout in train_trunk.
    teacher_forced: bool = False
    n_diffusion_steps: int = 10
    # Inference sampling schedule, and a SD3-style shift s reparameterizing it as
    # s*tau / (1 + (s-1)*tau): s > 1 spends the steps near tau = 1 (refining an almost
    # clean frame), s < 1 near tau = 0 (deciding where the frame goes). 1 = the base schedule.
    tau_schedule: Literal["linear_quadratic", "linear"] = "linear_quadratic"
    tau_schedule_shift: float = 1.0
    # Training-time tau distribution: logit_normal (sigmoid of a standard normal, SD3)
    # concentrates the flow-matching loss on the mid-tau region where the velocity target
    # is hardest, instead of spending samples near the trivial endpoints.
    tau_sampling: Literal["uniform", "logit_normal"] = "uniform"
    # What the flow's noised variable IS. "abs" noises the normalized frame itself; "delta"
    # noises the delta-normalized step from the previous frame while the teacher-forced
    # clean half stays absolute, so the model reads positions and writes displacements
    # (the game clock then only has to predict its tick). Needs teacher_forced.
    flow_target: Literal["abs", "delta"] = "abs"
    cfg_scale: float = 1.0  # guidance against the action-unconditioned velocity; 1 = off
    # The finished frame is cached at tau = 1 - inference_noise_level; 0 caches it clean.
    inference_noise_level: float = 0.0
    # Retired experiments: the saved configs carry these keys, and only the value every
    # paper run used is accepted.
    prediction: Literal["flow"] = "flow"
    use_clean_past: Literal[False] = False
    flow_parameterization: Literal["v"] = "v"
    symlog_loss: Literal[False] = False
    flag_bce: Literal[0.0] = 0.0
    flag_sampling: Literal[True] = True


class StateNormalizer(nn.Module):
    """Per-dim z-scoring of absolute states and of frame-to-frame deltas, plus the raw-space
    clamp bounds, as persistent buffers.

    Shared with the neural renderer and the state flow space, which exempt flags via
    `flag_indices`; this model normalizes every column and passes none.
    """

    center_abs: torch.Tensor
    scale_abs: torch.Tensor
    min_abs: torch.Tensor
    max_abs: torch.Tensor
    center_delta: torch.Tensor
    scale_delta: torch.Tensor
    min_delta: torch.Tensor
    max_delta: torch.Tensor

    def __init__(self, dim: int):
        super().__init__()
        big = torch.finfo(torch.float32).max
        for prefix in ("abs", "delta"):
            self.register_buffer(f"center_{prefix}", torch.zeros(dim))
            self.register_buffer(f"scale_{prefix}", torch.ones(dim))
            self.register_buffer(f"min_{prefix}", torch.full((dim,), -big))
            self.register_buffer(f"max_{prefix}", torch.full((dim,), big))

    def load_stats(
        self, stats_path: str, field_names: list[str], flag_indices: list[int] = ()
    ) -> None:
        stats, stats_names = load_final(stats_path)
        missing = sorted(set(field_names) - set(stats_names))
        if missing:
            raise ValueError(f"Stats file {stats_path} is missing fields {missing[:5]}")
        index = torch.tensor([stats_names.index(name) for name in field_names])

        for prefix in ("abs", "delta"):
            stat = {
                key: stats[key if prefix == "abs" else f"delta_{key}"][index]
                for key in ("mean", "std", "min", "max")
            }
            center = stat["mean"]
            scale = stat["std"].clamp_min(MIN_SCALE)
            center[list(flag_indices)] = 0.0
            scale[list(flag_indices)] = 1.0
            getattr(self, f"center_{prefix}").copy_(center)
            getattr(self, f"scale_{prefix}").copy_(scale)
            getattr(self, f"min_{prefix}").copy_(stat["min"])
            getattr(self, f"max_{prefix}").copy_(stat["max"])

    def normalize_abs(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.center_abs) / self.scale_abs

    def denormalize_abs(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.scale_abs + self.center_abs

    def clamp_abs(self, x: torch.Tensor) -> torch.Tensor:
        return x.clamp(self.min_abs, self.max_abs)

    def normalize_delta(self, d: torch.Tensor) -> torch.Tensor:
        return (d - self.center_delta) / self.scale_delta

    def denormalize_delta(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.scale_delta + self.center_delta


def family_columns(names: list[str], schema: StateSchema | None = None) -> dict[str, list[int]]:
    """The column indices of each of FAMILIES in a state layout (another schema: its own
    families, in the order it lists them)."""
    if schema is None or schema.is_rocket_league:
        return {
            family: [i for i, n in enumerate(names) if _family_of(n) == family]
            for family in FAMILIES
        }
    families = list(dict.fromkeys(family for _, family in schema.families))
    return {
        family: [i for i, n in enumerate(names) if schema.family_of(n) == family]
        for family in families
    }


def split_entities(
    groups: list[tuple[str, list[int]]], n_players: int, player_group: str = "cars"
) -> tuple[list[tuple[str, list[int]]], list[list[int]]]:
    """PhysicalStateSpec.entity_index_groups split into the environment groups (game, ball),
    each with its own width, and the car slots, which share an encoder or head.
    `player_group` names the per-player group of another state schema (ViZDoom: players)."""
    prefix = f"{player_group}."
    env = [(name, cols) for name, cols in groups if not name.startswith(prefix)]
    cars = [cols for name, cols in groups if name.startswith(prefix)]
    assert len({len(cols) for cols in cars}) == 1, "car slots must have equal width"
    assert len(cars) == n_players, (
        f"{len(cars)} car slots in the state spec but n_players={n_players}; "
        "the ego slot index would point at the wrong token"
    )
    return env, cars


def arena_position_groups(names: list[str], schema: StateSchema | None = None) -> list[list[int]]:
    """The (x, y, z) location columns of the ball and every car the layout carries (another
    schema: of its positioned entities)."""
    entities = (
        ["ball"] + [f"cars.{i}" for i in range(N_CARS)]
        if schema is None or schema.is_rocket_league
        else schema.position_entity_keys()
    )
    return [
        [names.index(f"{entity}.location.{c}") for c in "xyz"]
        for entity in entities
        if f"{entity}.location.x" in names
    ]


@functools.cache
def _columns(cols: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """torch.tensor(cols, device=device), uploaded once per device instead of per frame."""
    return torch.tensor(cols, device=device)


def _put(x: torch.Tensor, cols: list[int], values: torch.Tensor) -> torch.Tensor:
    """x with `values` written into columns `cols`, out of place: the self-forcing unroll
    differentiates through the projection, and an in-place write would invalidate the views
    autograd saved."""
    return x.index_copy(-1, _columns(tuple(cols), x.device), values)


def project_to_arena(
    raw: torch.Tensor,
    normalizer: StateNormalizer,
    flag_mask: torch.Tensor,
    quat_groups: list[list[int]],
    position_groups: list[list[int]],
) -> torch.Tensor:
    """A generated raw state (..., D) pushed onto the manifold real states live on, in fp32:
    clamped to the stats' observed min/max, flags snapped at 0.5, quaternions renormalized,
    and positions kept out of the walls (|y| may pass the back wall only inside a goal mouth,
    so the per-dim clamps alone would allow a state inside a side wall)."""
    frame = normalizer.clamp_abs(raw.float())
    frame = torch.where(flag_mask, (frame > 0.5).float(), frame)
    for group in quat_groups:
        q = frame[..., group]
        frame = _put(frame, group, q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6))
    for x_col, y_col, z_col in position_groups:
        in_goal_mouth = (frame[..., x_col].abs() <= GOAL_HALF_WIDTH) & (
            frame[..., z_col] <= GOAL_HEIGHT
        )
        y_limit = torch.where(in_goal_mouth, torch.inf, FIELD_Y)[..., None]
        frame = _put(frame, [y_col], frame[..., y_col : y_col + 1].clamp(-y_limit, y_limit))
    return frame


def rotary_tables(positions: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleaved-pairs rotary tables (the ml_utils.apply_rotary_emb convention)."""
    max_period = 1000.0
    n_freqs = head_dim // 2
    k = torch.arange(n_freqs, device=positions.device, dtype=torch.float32)
    inv_freq = (2 * math.pi / max_period) * ((max_period / 2.0) ** (k / max(n_freqs - 1, 1)))
    freqs = positions.float()[:, None] * inv_freq
    return freqs.cos().repeat_interleave(2, dim=-1), freqs.sin().repeat_interleave(2, dim=-1)


def frame_slot_rotary(
    frame_positions: torch.Tensor, n_players: int, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """(T*P, head_dim) rotary tables over two axes: the given per-frame position on the
    leading dims, car slot on the trailing head_dim // 4. Same-frame tokens share the time
    phase and differ only on the slot axis; a query binds to its own car's past at slot
    distance 0."""
    slot_dim = 2 * (head_dim // 8)  # a quarter of the head dims, kept even
    slots = torch.arange(n_players, device=frame_positions.device)
    time_cos, time_sin = rotary_tables(frame_positions, head_dim - slot_dim)
    slot_cos, slot_sin = rotary_tables(slots, slot_dim)
    n_frames = frame_positions.shape[0]
    cos = torch.cat([time_cos.repeat_interleave(n_players, 0), slot_cos.repeat(n_frames, 1)], -1)
    sin = torch.cat([time_sin.repeat_interleave(n_players, 0), slot_sin.repeat(n_frames, 1)], -1)
    return cos, sin


def windowed_block_causal_mask(
    n_frames: int, n_players: int, context: int, device: torch.device
) -> torch.Tensor:
    """(T*P, T*P) boolean mask: token (t, p) attends (t', p') iff t - context <= t' <= t."""
    frames = torch.arange(n_frames, device=device).repeat_interleave(n_players)
    distance = frames[:, None] - frames[None, :]
    return (distance >= 0) & (distance <= context)


def teacher_forcing_mask(
    n_frames: int, n_players: int, context: int, device: torch.device
) -> torch.Tensor:
    """(2*T*P, 2*T*P) boolean mask over T clean frames followed by the same T frames noisy.

    The clean half runs the inference context: clean frame t attends clean frames
    [t - context, t]. Noisy frame t attends the clean frames [t - context, t - 1] plus its
    own tokens - never its clean twin (the target) and never another noisy frame; noisy
    frame 0 sees only itself and trains the unconditional marginal."""
    frame = torch.arange(n_frames, device=device).repeat(2).repeat_interleave(n_players)
    noisy = torch.arange(2 * n_frames, device=device).repeat_interleave(n_players) >= n_frames
    distance = frame[:, None] - frame[None, :]
    strict = noisy[:, None].long()  # a noisy query must stay strictly behind its clean keys
    sees_clean = ~noisy[None, :] & (distance >= strict) & (distance <= context)
    sees_self = noisy[:, None] & noisy[None, :] & (distance == 0)
    return sees_clean | sees_self


class MaskedSelfAttention(nn.Module):
    """GQA attention with an explicit boolean mask, QK layer norms, a sigmoid output gate
    and a KV cache; the video world model's SelfAttentionGQA recipe.

    Exists because SelfAttentionGQA cannot express "causal in time, full within a frame" and
    its cached decode assumes one token per frame. The cache stores PRE-rotary keys: every
    call re-applies rotary over the full window at window-relative positions, so cached
    positions stay bounded no matter how long a serving session runs.
    """

    def __init__(self, dim: int, n_head: int, n_kv_heads: int):
        super().__init__()
        assert dim % n_head == 0 and n_head % n_kv_heads == 0
        self.n_head = n_head
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_head
        kv_dim = n_kv_heads * self.head_dim
        self.wqkv = nn.Linear(dim, 2 * dim + 2 * kv_dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.q_ln = QKLayerNorm((n_head, self.head_dim))
        self.k_ln = QKLayerNorm((n_kv_heads, self.head_dim))

    def forward(
        self,
        x: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        attn_mask: torch.Tensor | None = None,
        return_kv: bool = False,
        kv_cache: KVCache | None = None,
        context: KVCache | None = None,
    ):
        """`context` is a FrozenContext layer (rotated keys, values): rotary_emb then covers
        the new tokens only, and the result is bit-identical to passing the same window as
        a pre-rotary kv_cache with the full table."""
        b, t, dim = x.shape
        kv_dim = self.n_kv_heads * self.head_dim
        q, k, v, gate = self.wqkv(x).split([dim, kv_dim, kv_dim, dim], dim=-1)
        q = self.q_ln(q.view(b, t, self.n_head, self.head_dim))
        k = self.k_ln(k.view(b, t, self.n_kv_heads, self.head_dim))
        v = v.view(b, t, self.n_kv_heads, self.head_dim)

        if context is not None:
            assert kv_cache is None and not return_kv and attn_mask is None
            q = apply_rotary_emb(q, rotary_emb).transpose(1, 2)
            # The same layouts the cached path hands SDPA: keys contiguous (B, H, S, hd) (the
            # rotary output transposed back), values a transposed (B, S, H, hd) concatenation.
            k = torch.cat([context[0], apply_rotary_emb(k, rotary_emb).transpose(1, 2)], dim=2)
            v = torch.cat([context[1], v], dim=1).transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, enable_gqa=self.n_head != self.n_kv_heads)
            y = y.transpose(1, 2).reshape(b, t, dim)
            return self.wo(y * torch.sigmoid(gate))

        to_cache = (k, v) if return_kv else None
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=1)
            v = torch.cat([kv_cache[1], v], dim=1)

        # rotary_emb covers the full key length; the queries are its trailing rows.
        cos, sin = rotary_emb
        assert cos.shape[0] == k.shape[1], (cos.shape, k.shape)
        q = apply_rotary_emb(q, (cos[-t:], sin[-t:]))
        k = apply_rotary_emb(k, rotary_emb)

        q, k, v = (y.transpose(1, 2) for y in (q, k, v))
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, enable_gqa=self.n_head != self.n_kv_heads
        )
        y = y.transpose(1, 2).reshape(b, t, dim)
        y = self.wo(y * torch.sigmoid(gate))

        if return_kv:
            return y, to_cache
        return y


class AdaLNZero(nn.Module):
    """Standard DiT AdaLN-Zero: conditioned shift/scale on the pre-norm plus a residual gate.

    The projection is zero-initialized (in PhysicalWorldModel.__init__), so the branch it
    feeds starts as an exact identity: (1 + gamma) * norm(x) + beta with gamma = beta = 0,
    gated by alpha = 0.
    """

    def __init__(self, dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.projection = nn.Linear(cond_dim, 3 * dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gamma, beta, alpha = self.projection(cond).chunk(3, dim=-1)
        return (1 + gamma) * self.norm(x) + beta, alpha


class Layer(nn.Module):
    """One self-attention over the frame tokens plus one MLP, both AdaLN-Zero gated on the
    per-token conditioning (tau + action)."""

    def __init__(self, config: PhysicalWorldModelConfig):
        super().__init__()
        dim = config.hidden_dim
        self.attn_ln = AdaLNZero(dim, dim)
        self.attn = MaskedSelfAttention(dim, config.n_head, config.n_kv_heads)
        self.mlp_ln = AdaLNZero(dim, dim)
        self.mlp = FeedForward(dim)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
        attn_mask: torch.Tensor | None,
        return_kv: bool = False,
        kv_cache: KVCache | None = None,
        context: KVCache | None = None,
    ):
        normed, gate = self.attn_ln(x, cond)
        y = self.attn(
            normed, rotary, attn_mask=attn_mask, return_kv=return_kv, kv_cache=kv_cache,
            context=context,
        )  # fmt: skip
        y, kv = y if return_kv else (y, None)
        x = x + gate * y
        normed, gate = self.mlp_ln(x, cond)
        return x + gate * self.mlp(normed), kv


def mlp(in_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim))


class PhysicalWorldModel(nn.Module):
    CONFIG_FILENAME = "physical_world_model_config.yaml"

    input_indices: torch.Tensor
    pid_cols: torch.Tensor
    flag_mask: torch.Tensor

    def __init__(self, config: PhysicalWorldModelConfig):
        super().__init__()
        self.config = config
        self.schema = get_schema(config.state_schema)
        self.rocket_league = self.schema.is_rocket_league
        assert config.n_players == self.schema.n_players, (
            f"n_players={config.n_players}, the {self.schema.name} schema has "
            f"{self.schema.n_players} player slots"
        )
        assert 1 <= config.context_length < config.clip_length
        if config.teacher_forced:
            assert config.inference_noise_level == 0, "the trained context is clean"
        if config.flow_target == "delta":
            assert config.teacher_forced, (
                "delta flow targets need the absolute clean past of the teacher-forced layout"
            )

        loaded_spec = PhysicalStateSpec(config.exclude_physical_states, schema=self.schema)
        loaded_names = loaded_spec.field_names
        if self.rocket_league and "cars.0.player_id" not in loaded_names:
            raise ValueError(
                "cars.player_id must be present in the loaded states (action routing reads it). "
                "Keep it out of dataset.exclude_physical_states - the train config overrides the "
                "dataset default for exactly this reason - and the model drops it itself."
            )
        self.model_spec = PhysicalStateSpec(
            tuple(config.exclude_physical_states)
            + (("cars.player_id",) if self.rocket_league else ()),
            schema=self.schema,
        )
        model_names = self.model_spec.field_names

        self.register_buffer(
            "input_indices",
            torch.tensor([loaded_names.index(name) for name in model_names]),
            persistent=False,
        )
        # Rocket League routes each perspective's actions to its car by player_id; a
        # single-perspective schema (ViZDoom) has only the ego's, which drive player slot 0.
        self.register_buffer(
            "pid_cols",
            torch.tensor(
                [loaded_names.index(f"cars.{i}.player_id") for i in range(config.n_players)]
                if self.rocket_league
                else [],
                dtype=torch.long,
            ),
            persistent=False,
        )
        flag_mask = torch.zeros(len(model_names), dtype=torch.bool)
        flag_mask[self.model_spec.flag_indices()] = True
        self.register_buffer("flag_mask", flag_mask, persistent=False)
        self.quat_groups = self.model_spec.quaternion_index_groups()
        if self.rocket_league:
            self.unit_groups = self.quat_groups
            self.position_groups = arena_position_groups(model_names)
            self.score_cols = [model_names.index(f"game.score_{c}") for c in ("blue", "orange")]
            self.detail_families = family_columns(model_names)
        else:
            # Renormalised unit vectors (the yaw's cos/sin), no wall clamp, integer counters
            # rounded like the RL scores.
            self.unit_groups = self.model_spec.unit_vector_index_groups()
            self.position_groups = []
            self.score_cols = [
                model_names.index(f) for f in self.schema.integer_fields if f in model_names
            ]
            # Drop empty families (ViZDoom has no game clock), whose losses would log NaN.
            self.detail_families = {
                k: v for k, v in family_columns(model_names, self.schema).items() if len(v)
            }

        self.state_dim = len(model_names)
        # The environment groups (RL: game, ball) come first, each with its own input MLP, then
        # the player slots (RL: cars.0, ...), which share one.
        player_prefix = f"{self.schema.player_group}."
        self.env_groups: list[tuple[str, int]] = []
        for name in model_names:
            if name.startswith(player_prefix):
                break
            group = name.split(".")[0]
            if self.env_groups and self.env_groups[-1][0] == group:
                self.env_groups[-1] = (group, self.env_groups[-1][1] + 1)
            else:
                self.env_groups.append((group, 1))
        self.env_dim = sum(dim for _, dim in self.env_groups)
        car_dims = self.state_dim - self.env_dim
        assert car_dims % config.n_players == 0
        self.player_dim = car_dims // config.n_players
        # The contiguous splits below rely on field_names being ordered env groups, then
        # cars.0, cars.1, ...
        assert all(name.startswith(player_prefix) for name in model_names[self.env_dim :])
        assert model_names[self.env_dim].startswith(f"{player_prefix}0.")
        if self.rocket_league:
            self.game_dim = sum(1 for name in model_names if name.startswith("game."))
            self.ball_dim = sum(1 for name in model_names if name.startswith("ball."))
            assert [g for g, _ in self.env_groups] == ["game", "ball"]

        self.normalizer = StateNormalizer(self.state_dim)
        if config.stats_path is not None:
            self.normalizer.load_stats(config.stats_path, model_names)
        else:
            logger.warning("No stats_path: neutral normalization (identity, unbounded clamps)")

        h = config.hidden_dim
        # RL: game_in, ball_in (the names its checkpoints carry); another schema: <group>_in.
        for group, dim in self.env_groups:
            setattr(self, f"{group}_in", mlp(dim, h))
        self.car_in = mlp(self.player_dim, h)
        self.action_encoder = mlp(config.action_dim, h)
        self.tau_encoder = mlp(2 * 128, h)
        self.layers = nn.ModuleList(Layer(config) for _ in range(config.n_layers))
        # One shared head decodes every token into its own car plus the game and ball dims.
        self.head = nn.Linear(h, self.env_dim + self.player_dim)

        self.apply(init_weights)
        # After the generic init (which would overwrite it): zero the AdaLN-Zero projections,
        # so every gated branch is a no-op at init.
        for module in self.modules():
            if isinstance(module, AdaLNZero):
                nn.init.zeros_(module.projection.weight)
                nn.init.zeros_(module.projection.bias)

        # (B, P) ego mask of the last prepared batch: the eval-time default conditioning.
        self._ego_conditioned: torch.Tensor | None = None
        # No-grad rollouts denoise against a FrozenContext (bit-identical, see its docstring);
        # False restores the re-rotating path, kept so bench_efficiency can price the change.
        self.rollout_frozen_context = True
        # rollout_states(compile_mode=...): the compiled steady-state denoise step per mode,
        # and the fixed-address context buffers its CUDA graphs read, per (batch, dtype, device).
        self._compiled_steps: dict[str, object] = {}
        self._static_contexts: dict[tuple, FrozenContext] = {}

    # --- batch plumbing -------------------------------------------------------------------

    def route_actions(
        self, match_states: torch.Tensor, grouped_key_presses: torch.Tensor
    ) -> torch.Tensor:
        """(G, T, D_loaded) match states + (G, P, T, K) per-perspective actions -> (G, T, P, K).

        Entry [:, :, s] holds the inputs of the player driving car slot s. A match's
        perspectives arrive sorted by ascending player_id (data.unified_dataset), so the
        perspective holding slot s's actions is the rank of slot s's player_id - read off
        the states' pid columns - among the match's four player_ids.
        """
        g, t, _ = match_states.shape
        p = self.config.n_players
        assert grouped_key_presses.shape[:3] == (g, p, t)
        assert grouped_key_presses.shape[3] == self.config.action_dim

        ranks = self.slot_ranks(match_states)

        kp = grouped_key_presses.float()
        group_index = torch.arange(g, device=kp.device)
        return torch.stack([kp[group_index, ranks[:, slot]] for slot in range(p)], dim=2)

    def slot_ranks(self, match_states: torch.Tensor) -> torch.Tensor:
        """(G, T, D_loaded) -> (G, P): rank of each car slot's player_id among the match's
        players; rank 0 is the lowest player_id, i.e. the perspective the loader puts in row 0."""
        g = match_states.shape[0]
        valid = ~match_states.isnan().any(dim=-1)
        first_valid = valid.int().argmax(dim=1)
        pids = match_states[torch.arange(g, device=match_states.device), first_valid][
            :, self.pid_cols
        ]
        if not torch.compiler.is_compiling():
            finite = pids[pids.isfinite()]
            assert torch.equal(finite, finite.round()), "player_id columns are not integral"
        pids = torch.nan_to_num(pids, nan=torch.finfo(pids.dtype).max)
        return pids.argsort(dim=-1).argsort(dim=-1)

    def prepare_batch(self, batch: Batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One row per match -> raw (B, T, D) fp32 with NaN rows, valid, actions (B, T, P, K)."""
        if not self.rocket_league:
            return self._prepare_single_perspective(batch)
        states = batch.physical_states.float()
        # Per-match batches stack the perspectives into the actions' leading dim (ascending
        # player_id, adjacent rows per match); fold them back to (B, P, T, K) for routing.
        assert batch.actions is not None
        key_presses = batch.actions.key_presses.unflatten(
            0, (states.shape[0], self.config.n_players)
        )
        actions = self.route_actions(states, key_presses)
        ranks = self.slot_ranks(states)
        if self.training and self.config.conditioned_car == "random":
            pick = torch.randint(0, ranks.shape[1], (ranks.shape[0], 1), device=ranks.device)
            self._ego_conditioned = torch.arange(ranks.shape[1], device=ranks.device) == pick
        else:
            self._ego_conditioned = ranks == 0
        raw = canonicalize_quaternions(states[..., self.input_indices], self.quat_groups)
        valid = ~raw.isnan().any(dim=-1)
        return raw, valid, actions

    def _prepare_single_perspective(
        self, batch: Batch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """A one-perspective schema (ViZDoom): one recording per sample, whose ego is player
        slot 0 and whose actions are the ego's; the other slots get no actions and the ego is
        the conditioned slot in training and inference alike."""
        states = batch.physical_states.float()
        assert batch.actions is not None
        key_presses = batch.actions.key_presses.float()  # (B, T, K)
        b, t, k = key_presses.shape
        assert b == states.shape[0] and k == self.config.action_dim
        actions = key_presses.new_zeros(b, t, self.config.n_players, k)
        actions[:, :, 0] = key_presses
        ego = torch.zeros(b, self.config.n_players, dtype=torch.bool, device=states.device)
        ego[:, 0] = True
        self._ego_conditioned = ego
        raw = states[..., self.input_indices]
        valid = ~raw.isnan().any(dim=-1)
        return raw, valid, actions

    def _model_input(self, raw: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        z = self.normalizer.normalize_abs(torch.nan_to_num(raw))
        return torch.where(valid[..., None], z, torch.zeros_like(z))

    def shift_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Align the conditioning one frame in the past: token t sees a_{t-1}, the action
        that produced frame t (zeros at t = 0)."""
        return torch.cat([torch.zeros_like(actions[:, :1]), actions[:, :-1]], dim=1)

    # --- trunk ----------------------------------------------------------------------------

    def split_state(self, z: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        """(B, T, D) -> the env groups' columns (RL: [game, ball]) and the cars (B, T, P, d)."""
        b, t, _ = z.shape
        env, start = [], 0
        for _, dim in self.env_groups:
            env.append(z[..., start : start + dim])
            start += dim
        cars = z[..., self.env_dim :]
        return env, cars.reshape(b, t, self.config.n_players, self.player_dim)

    def _env_features(self, env: list[torch.Tensor]) -> torch.Tensor:
        """Sum of the env groups' input MLPs, summed last group first (RL: ball + game)."""
        out = None
        for (group, _), x in reversed(list(zip(self.env_groups, env))):
            y = getattr(self, f"{group}_in")(x)
            out = y if out is None else out + y
        return out

    def _conditioning(
        self, shifted_actions: torch.Tensor, tau: torch.Tensor, conditioned: torch.Tensor | None
    ) -> torch.Tensor:
        """(B, T, P, K) past-aligned actions + (B, T) tau -> (B, T*P, h) per-token AdaLN cond.

        `conditioned` selects the cars whose actions the model sees (broadcast over frames
        when (B, P)); None means per-(frame, car) dropout in training and ego-only otherwise.
        A hidden car's action contribution is zero - exactly the null used for CFG.
        """
        b, t, p, _ = shifted_actions.shape
        encoded = self.action_encoder(shifted_actions)  # (B, T, P, h)
        if conditioned is None:
            if self.training:
                keep = torch.rand(b, t, p, device=encoded.device) >= self.config.action_dropout
            else:
                keep = torch.ones(b, t, p, dtype=torch.bool, device=encoded.device)
            if self.config.ego_actions_only or not self.training:
                assert self._ego_conditioned is not None, (
                    "conditioning on the ego car needs the mask prepare_batch records: run it "
                    "first or pass `conditioned` explicitly"
                )
                keep = keep & self._ego_conditioned[:, None, :]
        else:
            keep = conditioned
        if keep.dim() == 2:
            keep = keep[:, None, :].expand(b, t, p)
        encoded = encoded * keep[..., None].to(encoded.dtype)

        tau_emb = get_timestep_embedding(1000 * tau.reshape(-1).float(), embedding_dim=2 * 128)
        tau_emb = self.tau_encoder(tau_emb.to(encoded.dtype)).reshape(b, t, 1, -1)
        return (tau_emb + encoded).reshape(b, t * p, -1)

    def trunk(
        self,
        z: torch.Tensor,
        shifted_actions: torch.Tensor,
        tau: torch.Tensor,
        kv_caches: list[KVCache | None] | None = None,
        return_kv: bool = False,
        conditioned: torch.Tensor | None = None,
        frame_positions: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        context: FrozenContext | None = None,
    ):
        """Noised normalized states (B, T, D) + past-aligned actions (B, T, P, K) + tau (B, T)
        -> token features (B, T, P, h) and the updated caches.

        `context` (frozen_context) stands in for kv_caches on a denoise step: the same
        window, already rotated, giving bit-identical tokens without re-rotating it.

        With kv_caches, T counts the NEW frames (the rollout passes 1); rotary positions are
        window-relative, derived from the cache length. `frame_positions` (T,) and
        `attn_mask` override the defaults for layouts whose rows are not consecutive frames
        (the teacher-forced dual layout).
        """
        b, t, _ = z.shape
        p = self.config.n_players
        device = z.device

        env, cars = self.split_state(z)
        x = self.car_in(cars) + self._env_features(env)[:, :, None]
        x = x.reshape(b, t * p, -1)
        cond = self._conditioning(shifted_actions, tau, conditioned)

        if context is not None:
            assert kv_caches is None and not return_kv and frame_positions is None
            for i, layer in enumerate(self.layers):
                x, _ = layer(x, cond, context.rotary, None, context=context.layers[i])
            return x.reshape(b, t, p, -1), None

        if frame_positions is None:
            cached_frames = 0 if kv_caches is None or kv_caches[0] is None else (
                kv_caches[0][0].shape[1] // p
            )  # fmt: skip
            frame_positions = torch.arange(cached_frames + t, device=device)
            if kv_caches is None and t > 1:
                attn_mask = windowed_block_causal_mask(t, p, self.config.context_length, device)
        rotary = frame_slot_rotary(frame_positions, p, self.config.hidden_dim // self.config.n_head)

        new_caches = []
        for i, layer in enumerate(self.layers):
            cache = kv_caches[i] if kv_caches is not None else None
            x, kv = layer(x, cond, rotary, attn_mask, return_kv=return_kv, kv_cache=cache)
            if return_kv:
                new_caches.append(_cat_kv(cache, kv))

        return x.reshape(b, t, p, -1), new_caches if return_kv else None

    def train_trunk(
        self,
        z1: torch.Tensor,
        z_tau: torch.Tensor,
        shifted_actions: torch.Tensor,
        tau: torch.Tensor,
    ):
        """Cache-free trunk call on the training layout, returning the features of the T
        noised frames (B, T, P, h): the training-only torch.compile target, so the rollout's
        KV-cached, shape-changing calls stay eager and the head + loss math never enter the
        compiled graph.

        Diffusion forcing runs the noised sequence alone (each frame denoises against the
        noisy past). `teacher_forced` instead runs the dual layout - the T clean frames
        (tau = 1) followed by the same T frames noised, each noisy frame at the rotary
        position of the frame it predicts - so every frame denoises against the clean
        context, exactly the conditional the rollout samples from. The clean half's
        features are dropped; only the mask ties the halves together (teacher_forcing_mask).
        """
        if not self.config.teacher_forced:
            x, _ = self.trunk(z_tau, shifted_actions, tau)
            return x

        _b, t, _ = z1.shape
        device = z1.device
        z = torch.cat([z1, z_tau], dim=1)
        actions = torch.cat([shifted_actions, shifted_actions], dim=1)
        tau_dual = torch.cat([torch.ones_like(tau), tau], dim=1)
        positions = torch.arange(t, device=device).repeat(2)
        mask = teacher_forcing_mask(t, self.config.n_players, self.config.context_length, device)
        x, _ = self.trunk(z, actions, tau_dual, frame_positions=positions, attn_mask=mask)
        return x[:, t:]

    def predict_velocity(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Token features (B, T, P, h) -> per-token game+ball velocity (B, T, P, gb) and the
        merged per-slot car velocity (B, T, P*player_dim), both in the model column order."""
        out = self.head(tokens)
        game_ball = out[..., : self.env_dim]
        cars = out[..., self.env_dim :].flatten(-2)
        return game_ball, cars

    def merge_velocity(self, game_ball: torch.Tensor, cars: torch.Tensor) -> torch.Tensor:
        """Ensemble-averaged game+ball plus the per-slot car dims -> (B, T, D)."""
        return torch.cat([game_ball.mean(dim=2), cars], dim=-1)

    # --- training -------------------------------------------------------------------------

    def forward(
        self,
        batch: Batch,
        unroll_steps: int = 0,
        unroll_weight: float = 1.0,
        unroll_grad: Literal["all", "last_step"] = "all",
    ) -> dict[str, torch.Tensor]:
        """Training losses. `unroll_steps` > 0 adds the self-forcing term of
        `forward_unrolled` on the window's last k frames; 0 is the paper's training, bit for
        bit."""
        raw, valid, actions = self.prepare_batch(batch)
        if unroll_steps > 0:
            return self.forward_unrolled(
                raw, valid, actions, unroll_steps, unroll_weight, unroll_grad
            )
        sf = getattr(self, "self_forcing", None)
        if self.training and sf is not None and sf.enabled and sf.mode == "context":
            raw, scored, split = self.self_forced_history(raw, valid, actions)
            losses = self.forward_states(raw, valid, actions, scored=scored)
            losses["frac_self_forced"] = split.forced.float().mean().detach()
            return losses
        return self.forward_states(raw, valid, actions)

    @torch.no_grad()
    def self_forced_history(self, raw: torch.Tensor, valid: torch.Tensor, actions: torch.Tensor):
        """Self-forcing, mode `context` (training.self_forcing), the counterpart of the DSWM's
        and the VWM's: `steps` frames of a share of the batch's clean history replaced by the
        model's own rollout (`_flow_rollout`, the serving loop, no gradient) from the frames
        before them. Returns the spliced raw states, the (B, T) mask of frames to score -- a
        forced sample's frames from the end of its rollout on, with their recorded values as
        targets (the first one's step is taken from the rolled-out frame before it, as the
        teacher-forced layout reads it) -- and the split."""
        cfg = self.self_forcing
        b, t, _ = raw.shape
        split = sample_split(cfg, b, t, raw.device)
        scored = torch.ones(b, t, dtype=torch.bool, device=raw.device)
        if not split.forced.any():
            return raw, scored, split
        p, k = int(split.prompt[0]), cfg.steps
        idx = split.forced.nonzero().squeeze(1)
        assert self._ego_conditioned is not None
        conditioned = self._ego_conditioned
        # Eval mode, no gradient, and the step's autocast with its weight-cast cache off: casts
        # made here would otherwise be reused, gradient-free, by the training forward.
        with rollout_mode(self):
            frames = self._flow_rollout(
                raw[idx, : p + k], valid[idx, : p + k], actions[idx, : p + k], p, conditioned[idx]
            )
        self._ego_conditioned = conditioned
        rolled = torch.zeros_like(raw)
        rolled[idx, p : p + k] = torch.stack(frames, dim=1).to(raw.dtype)
        spliced = splice(raw, rolled, split)
        scored = ~split.context_mask(t)
        return spliced, scored, split

    def forward_states(
        self,
        raw: torch.Tensor,
        valid: torch.Tensor,
        actions: torch.Tensor,
        scored: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """The training losses from prepare_batch-style inputs (see rollout_states).
        `scored` (B, T) bool, when given, restricts the loss to those frames (self-forcing)."""
        z1 = self._model_input(raw, valid)
        b, t, _ = z1.shape

        if self.config.tau_sampling == "logit_normal":
            tau = torch.sigmoid(torch.randn(b, t, device=z1.device))
        else:
            tau = torch.rand(b, t, device=z1.device)
        # The noised variable is the frame itself, or its step from the previous frame
        # (frame 0 has none and is masked out of the loss; the trunk's clean half and
        # its cache stay absolute either way).
        if self.config.flow_target == "abs":
            target, weights, previous = z1, valid, self.normalizer.denormalize_abs
        else:
            raw_clean = torch.nan_to_num(raw)
            shifted_raw = torch.cat([raw_clean[:, :1], raw_clean[:, :-1]], dim=1)
            steps = self.normalizer.normalize_delta(raw_clean[:, 1:] - raw_clean[:, :-1])
            target = torch.cat([torch.zeros_like(z1[:, :1]), steps], dim=1)
            weights = valid & torch.cat([torch.zeros_like(valid[:, :1]), valid[:, :-1]], 1)

            def previous(z):
                return shifted_raw + self.normalizer.denormalize_delta(z)

        z0 = torch.randn_like(target)
        z_tau = tau[..., None] * target + (1 - tau[..., None]) * z0
        tokens = self.train_trunk(z1, z_tau, self.shift_actions(actions), tau)

        def raw_estimate(pred):  # one-step x1 estimate from the velocity
            return previous(z_tau + (1 - tau[..., None]) * pred)

        if scored is not None:
            weights = weights & scored
        return self._prediction_losses(tokens, target - z0, weights.float(), raw, raw_estimate)

    def forward_unrolled(
        self,
        raw: torch.Tensor,
        valid: torch.Tensor,
        actions: torch.Tensor,
        unroll_steps: int,
        unroll_weight: float = 1.0,
        unroll_grad: Literal["all", "last_step"] = "all",
    ) -> dict[str, torch.Tensor]:
        """Self-forcing: the usual training loss on the window's first T-k frames, plus a
        k-step unroll loss on the rest (ported from the 20 fps pipeline's forward_unrolled).

        The unroll IS the serving loop - `_flow_rollout`, the code rollout_states runs - with
        gradients kept: the clean context is prefilled into the KV cache once, then each of
        the k frames is integrated from noise over the full sampler against the cache,
        finalized (clamps, quaternion renorm, wall clamp), and cached as the next frame's
        context. The model is trained on its own drifted past, not on the ground-truth one.
        Conditioning is the serving one: the ego car's actions only, no dropout.

        The loss scores each DECODED ABSOLUTE frame against ground truth under the absolute
        z-score, continuous columns only (under a delta flow target a locally right step from
        a drifted state would otherwise score as perfect; the discrete columns are snapped
        and carry no gradient). `unroll_grad="last_step"` keeps gradients through the last
        sampler step of every frame only (and through the cache), a cheaper truncation in
        the spirit of Self Forcing (Huang et al. 2025); "all" backpropagates through every
        step, as the 20 fps pipeline (a one-step regressor) effectively did.
        """
        assert unroll_grad in ("all", "last_step"), unroll_grad
        total = raw.shape[1]
        n_context = total - unroll_steps
        if n_context < 2:
            raise ValueError(
                f"unroll_steps={unroll_steps} leaves {n_context} context frames of a "
                f"{total}-frame window; need at least 2"
            )
        losses = self.forward_states(
            raw[:, :n_context], valid[:, :n_context], actions[:, :n_context]
        )

        assert self._ego_conditioned is not None
        frames = self._flow_rollout(
            raw,
            valid,
            actions,
            n_context,
            self._ego_conditioned,
            grad_last_step_only=unroll_grad == "last_step",
        )
        predicted = torch.stack(frames, dim=1)  # (B, k, D) raw fp32
        truth = torch.nan_to_num(raw[:, n_context:]).float()
        err = (self.normalizer.normalize_abs(predicted) - self.normalizer.normalize_abs(truth)) ** 2
        w = valid[:, n_context:].float()
        denom = w.sum().clamp_min(1.0)
        loss_unroll = (err[..., ~self.flag_mask].mean(-1) * w).sum() / denom

        losses["loss_total"] = losses["loss_total"] + unroll_weight * loss_unroll
        losses["loss_unroll"] = loss_unroll.detach()
        with torch.no_grad():
            for name, cols in self.detail_families.items():
                losses[f"loss_unroll_{name}"] = (err[..., cols].mean(-1) * w).sum() / denom
            losses["loss_unroll_last_frame"] = (
                err[:, -1][..., ~self.flag_mask].mean(-1) * w[:, -1]
            ).sum() / w[:, -1].sum().clamp_min(1.0)
        return losses

    def _prediction_losses(self, tokens, target, w, raw_target, raw_estimate):
        """Token features (B, T', P, h) against the per-frame target (B, T', D), with the
        validity weights w (B, T'): the ensemble loss over every head output plus the logged
        detail losses. `raw_estimate` maps the merged prediction to raw units for the flag
        accuracies against raw_target."""
        p = self.config.n_players
        game_ball, cars = self.predict_velocity(tokens)
        denom = w.sum().clamp_min(1.0)
        gb_dim = self.env_dim
        # Every token predicts the game+ball dims and every prediction is penalized.
        err_gb = (game_ball.float() - target[..., :gb_dim][:, :, None]) ** 2  # (B, T', P, gb)
        err_cars = (cars.float() - target[..., gb_dim:]) ** 2  # (B, T', P*player_dim)

        loss_gb_slots = (err_gb.mean(-1) * w[..., None]).sum(dim=(0, 1)) / denom  # (P,)
        loss_game_ball = loss_gb_slots.mean()
        loss_cars = (err_cars.mean(-1) * w).sum() / denom
        n_outputs = p * gb_dim + p * self.player_dim
        loss_total = (p * gb_dim * loss_game_ball + p * self.player_dim * loss_cars) / n_outputs

        with torch.no_grad():
            err_col = torch.cat([err_gb.mean(2), err_cars], dim=-1)  # (B, T', D) model layout
            details = {
                "flags": err_col[..., self.flag_mask],
                "continuous": err_col[..., ~self.flag_mask],
            } | {name: err_col[..., cols] for name, cols in self.detail_families.items()}
            detail_losses = {
                f"loss_{name}": (values.mean(-1) * w).sum() / denom
                for name, values in details.items()
            }
            # The ensemble the rollout actually uses: the token-averaged game+ball prediction.
            ensemble = (game_ball.float().mean(2) - target[..., :gb_dim]) ** 2
            detail_losses["loss_game_ball_ensemble"] = (ensemble.mean(-1) * w).sum() / denom
            detail_losses |= {
                f"loss_game_ball_slot{i}": loss_gb_slots[i].detach() for i in range(p)
            }
            pred = self.merge_velocity(game_ball, cars).float()
            x1_hat = raw_estimate(pred)
            correct = (x1_hat[..., self.flag_mask] > 0.5) == (
                torch.nan_to_num(raw_target)[..., self.flag_mask] > 0.5
            )
            detail_losses["accuracy_flags"] = (correct.float().mean(-1) * w).sum() / denom

        return {
            "loss_total": loss_total,
            "loss_cars": loss_cars.detach(),
            "loss_game_ball": loss_game_ball.detach(),
        } | detail_losses

    # --- inference ------------------------------------------------------------------------

    def _finalize_frame(self, z: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        """One denoised normalized frame (B, D) -> finalized raw fp32: projected onto the
        arena (project_to_arena) with the scores rounded. Under a delta flow target z is the
        step from `previous`, the last finalized raw frame."""
        if self.config.flow_target == "delta":
            frame = previous + self.normalizer.denormalize_delta(z.float())
        else:
            frame = self.normalizer.denormalize_abs(z.float())
        frame = project_to_arena(
            frame, self.normalizer, self.flag_mask, self.unit_groups, self.position_groups
        )
        scores = frame[..., _columns(tuple(self.score_cols), frame.device)]
        return _put(frame, self.score_cols, scores.round())

    def _roll_caches(self, caches: list[KVCache]) -> list[KVCache]:
        """Keep at most context_length frames of cache: the sliding attention window."""
        limit = self.config.context_length * self.config.n_players
        return [(k[:, -limit:], v[:, -limit:]) if k.shape[1] > limit else (k, v) for k, v in caches]

    def _tau_schedule(self, device: torch.device) -> torch.Tensor:
        """The integration grid from pure noise (tau = 0) to clean (tau = 1)."""
        taus = build_inference_schedule(
            self.config.n_diffusion_steps, device, self.config.tau_schedule
        )
        shift = self.config.tau_schedule_shift
        return taus if shift == 1.0 else shift * taus / (1 + (shift - 1) * taus)

    def frozen_context(self, kv_caches: list[KVCache]) -> FrozenContext:
        """The cached window prepared once for a frame's sampler: rotary table built at the
        same window-relative positions trunk derives (cached frames, then the new one), the
        window's keys rotated with its leading rows, the new frame's rows kept for its tokens."""
        p = self.config.n_players
        cached_tokens = kv_caches[0][0].shape[1]
        assert cached_tokens % p == 0 and cached_tokens > 0
        positions = torch.arange(cached_tokens // p + 1, device=kv_caches[0][0].device)
        cos, sin = frame_slot_rotary(positions, p, self.config.hidden_dim // self.config.n_head)
        window = (cos[:-p], sin[:-p])
        layers = [(apply_rotary_emb(k, window).transpose(1, 2), v) for k, v in kv_caches]
        return FrozenContext(layers, (cos[-p:], sin[-p:]))

    def _static_context(self, kv_caches: list[KVCache]) -> FrozenContext:
        """frozen_context copied into buffers that keep one address for the whole rollout, so
        a CUDA-graphed step reads them in place instead of copying them in on every replay."""
        fresh = self.frozen_context(kv_caches)
        k0 = fresh.layers[0][0]
        key = (tuple(k0.shape), tuple(fresh.layers[0][1].shape), k0.dtype, k0.device)
        static = self._static_contexts.get(key)
        if static is None:
            static = FrozenContext(
                [(k.clone(), v.clone()) for k, v in fresh.layers],
                (fresh.rotary[0].clone(), fresh.rotary[1].clone()),
            )
            for tensor in [*static.rotary, *(t for kv in static.layers for t in kv)]:
                torch._dynamo.mark_static_address(tensor)
            self._static_contexts[key] = static
            return static
        for (k_dst, v_dst), (k, v) in zip(static.layers, fresh.layers):
            k_dst.copy_(k)
            v_dst.copy_(v)
        static.rotary[0].copy_(fresh.rotary[0])
        static.rotary[1].copy_(fresh.rotary[1])
        return static

    def _compiled_denoise_step(self, mode: str):
        """_denoise_step under torch.compile(mode), static shapes; used only at steady state
        (a full window), where every step of every frame has one shape. Outputs are cloned out
        of the CUDA-graph pool so a later replay cannot overwrite a frame still in use."""
        compiled = self._compiled_steps.get(mode)
        if compiled is None:
            inner = torch.compile(self._denoise_step, mode=mode, dynamic=False)

            def compiled(*args, **kwargs):
                torch.compiler.cudagraph_mark_step_begin()
                return inner(*args, **kwargs).clone()

            self._compiled_steps[mode] = compiled
        return compiled

    def _denoise_frame(
        self,
        actions: torch.Tensor,
        kv_caches: list[KVCache],
        conditioned: torch.Tensor,
        grad_last_step_only: bool = False,
        compile_mode: str | None = None,
    ) -> torch.Tensor:
        """Integrate one frame from pure noise against the cached context -> (B, 1, D)
        normalized (the frame, or its step from the previous one under a delta flow target).
        cfg_scale != 1 contrasts the conditioned prediction against the action-unconditioned
        one at every step. `grad_last_step_only` runs every step but the last without
        autograd (the truncated self-forcing unroll).

        Without autograd the steps read a FrozenContext (bit-identical, cheaper); with it they
        keep the re-rotating path, so training's backward is untouched. `compile_mode` (opt-in,
        no-grad only) runs the steady-state steps through torch.compile(mode=compile_mode),
        e.g. "reduce-overhead" for CUDA graphs: equal to eager up to the float tolerance of
        Inductor's fused kernels, not bit for bit."""
        b = actions.shape[0]
        device = actions.device
        z = torch.randn(b, 1, self.state_dim, device=device)
        taus = self._tau_schedule(device)
        n_steps = len(taus) - 1
        step_fn, context = self._denoise_step, None
        if compile_mode is not None:
            assert not torch.is_grad_enabled(), "compile_mode is an inference (no-grad) option"
        if not torch.is_grad_enabled() and (self.rollout_frozen_context or compile_mode):
            window = self.config.context_length * self.config.n_players
            if compile_mode is not None and kv_caches[0][0].shape[1] == window:
                step_fn = self._compiled_denoise_step(compile_mode)
                context = self._static_context(kv_caches)
            else:
                context = self.frozen_context(kv_caches)
        step_caches = None if context is not None else kv_caches
        for step, (tau, tau_next) in enumerate(itertools.pairwise(taus)):
            with torch.set_grad_enabled(
                torch.is_grad_enabled() and not (grad_last_step_only and step < n_steps - 1)
            ):
                z = step_fn(z, actions, step_caches, conditioned, tau, tau_next, b, context)
        return z

    def _denoise_step(
        self,
        z: torch.Tensor,
        actions: torch.Tensor,
        kv_caches: list[KVCache] | None,
        conditioned: torch.Tensor,
        tau: torch.Tensor,
        tau_next: torch.Tensor,
        b: int,
        context: FrozenContext | None = None,
    ) -> torch.Tensor:
        """One velocity step of `_denoise_frame`, against kv_caches or their FrozenContext."""
        tau_frame = tau.expand(b, 1)
        tokens, _ = self.trunk(
            z, actions, tau_frame, kv_caches, conditioned=conditioned, context=context
        )
        v = self.merge_velocity(*self.predict_velocity(tokens)).float()
        if self.config.cfg_scale != 1.0:
            hidden = torch.zeros_like(conditioned)
            tokens_u, _ = self.trunk(
                z, actions, tau_frame, kv_caches, conditioned=hidden, context=context
            )
            v_u = self.merge_velocity(*self.predict_velocity(tokens_u)).float()
            v = v_u + self.config.cfg_scale * (v - v_u)
        return z + (tau_next - tau) * v

    @torch.no_grad()
    def rollout(self, batch: Batch, n_context: int) -> torch.Tensor:
        """Autoregressive rollout -> (B, T, D) raw fp32; frames [0, n_context) copied from GT."""
        raw, valid, actions = self.prepare_batch(batch)
        return self.rollout_states(raw, valid, actions, n_context)

    @torch.no_grad()
    def rollout_states(
        self,
        raw: torch.Tensor,
        valid: torch.Tensor,
        actions: torch.Tensor,
        n_context: int,
        conditioned: torch.Tensor | None = None,
        compile_mode: str | None = None,
    ) -> torch.Tensor:
        """Rollout from prepare_batch-style inputs, for callers that build them directly.

        raw is model-space (G, T, D) fp32 with quaternion signs canonicalized along time
        (physical_states.canonicalize_quaternions), valid (G, T), actions (G, T, P, K).
        `conditioned` (G, P) bool marks which cars' action streams are real; callers that
        did not run prepare_batch (which records the ego mask) must pass it.
        `compile_mode` (opt-in) compiles the steady-state denoise step, e.g.
        "reduce-overhead" for CUDA graphs; see _denoise_frame for what it preserves.
        """
        _b, total, _ = raw.shape
        assert 0 < n_context < total
        if conditioned is None:
            assert self._ego_conditioned is not None, (
                "pass `conditioned` or run prepare_batch first (it records the ego mask)"
            )
            conditioned = self._ego_conditioned
        out = torch.nan_to_num(raw).float()
        frames = self._flow_rollout(
            raw, valid, actions, n_context, conditioned, compile_mode=compile_mode
        )
        return torch.cat([out[:, :n_context], torch.stack(frames, dim=1)], dim=1)

    def _flow_rollout(
        self,
        raw: torch.Tensor,
        valid: torch.Tensor,
        actions: torch.Tensor,
        n_context: int,
        conditioned: torch.Tensor,
        grad_last_step_only: bool = False,
        compile_mode: str | None = None,
    ) -> list[torch.Tensor]:
        """The flow rollout loop behind rollout_states, without its no_grad: the generated
        frames [n_context, T) as a list of (B, D) raw fp32. Differentiable (forward_unrolled
        trains through it); the frames are collected in a list because writing them into one
        tensor in place would break autograd."""
        b, total, _ = raw.shape
        shifted = self.shift_actions(actions)
        previous = torch.nan_to_num(raw[:, n_context - 1]).float()
        frames: list[torch.Tensor] = []
        cache_tau = 1.0 - self.config.inference_noise_level

        # Prefill the window with the clean context (tau = 1), then denoise frame by frame.
        z_ctx = self._model_input(raw[:, :n_context], valid[:, :n_context])
        tau_ctx = torch.ones(b, n_context, device=raw.device)
        _, caches = self.trunk(
            z_ctx, shifted[:, :n_context], tau_ctx, return_kv=True, conditioned=conditioned
        )
        assert caches is not None
        caches = self._roll_caches(caches)

        for t in range(n_context, total):
            z = self._denoise_frame(
                shifted[:, t : t + 1], caches, conditioned, grad_last_step_only, compile_mode
            )
            frame = self._finalize_frame(z.squeeze(1), previous)
            frames.append(frame)
            previous = frame
            if t + 1 == total:
                break
            z_cache = self.normalizer.normalize_abs(frame)[:, None]
            tau_cache = torch.full((b, 1), cache_tau, device=raw.device)
            if self.config.inference_noise_level > 0:
                z_cache = cache_tau * z_cache + (1 - cache_tau) * torch.randn_like(z_cache)
            _, caches = self.trunk(
                z_cache,
                shifted[:, t : t + 1],
                tau_cache,
                kv_caches=caches,
                return_kv=True,
                conditioned=conditioned,
            )
            assert caches is not None
            caches = self._roll_caches(caches)
        return frames

    # --- checkpointing --------------------------------------------------------------------

    def save_checkpoint(self, checkpoint_path: str | Path, extra_data: dict | None = None) -> None:
        save_checkpoint(self, checkpoint_path, self.CONFIG_FILENAME, extra_data)

    @classmethod
    def load_from_checkpoint(
        cls, checkpoint_path: str | Path, device: str | torch.device | None = None
    ) -> PhysicalWorldModel:
        checkpoint_path = resolve_checkpoint(checkpoint_path)
        config_raw = load_architecture_config(checkpoint_path, cls.CONFIG_FILENAME)
        config_raw.pop("_target_", None)
        # The normalizer buffers arrive via the state_dict; the stats file needn't exist here.
        config_raw["stats_path"] = None
        model = cls(PhysicalWorldModelConfig.model_validate(config_raw))
        return load_weights(model.to(device), checkpoint_path, device)


def _family_of(field: str) -> str | None:
    if ".location." in field:
        return "position"
    if ".angular_velocity." in field:
        return "angular_velocity"
    if ".velocity." in field:
        return "velocity"
    if ".rotation." in field:
        return "orientation"
    if field == "game.time_remaining":
        return "game_clock"
    if field.endswith(".boost_amount"):
        return "boost"
    return None


def _cat_kv(old: KVCache | None, new: KVCache | None) -> KVCache:
    assert new is not None
    if old is None:
        return new
    return torch.cat([old[0], new[0]], dim=1), torch.cat([old[1], new[1]], dim=1)


def _find_config(checkpoint_path: str | Path) -> Path:
    return find_config(checkpoint_path, PhysicalWorldModel.CONFIG_FILENAME)
