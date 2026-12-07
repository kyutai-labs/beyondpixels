"""Dual-stream world model: one flow-matching process over video latents *and* physical states.

The video half is the neural renderer this grew out of: a spatial DiT extended over time with
causal temporal self-attention and a diffusion-forcing objective (iid noise level per frame).
The physical state is no longer read-only conditioning. It is a second stream, noised by the
same flow matching -- which the state can carry because `StateFlowSpace` whitens it -- with its
own noise level per frame, drawn independently of the video's.

That independence is the whole point: which stream is clean and which is noise *is* the task
selector, so one set of weights covers three jobs at sampling time.

    state clean, video noised   -> render video from a physical state (the neural renderer)
    video clean, state noised   -> read a physical state off pixels (inverse graphics)
    both noised                 -> roll the world forward from nothing (world modeling)

Teacher forcing lives at tau = 1, which `torch.rand` never samples, so training does not reach
those three corners on its own. `sample_taus` therefore draws a *mode* per sample and pins the
teacher-forced stream's whole tau vector to 1, keeping iid per-frame noise on the other. Within
a mode the per-frame noise levels are what make the streaming rollout consistent: a cached past
frame sits at tau = 1 - noise_level and the current frame walks the schedule, both inside the
range training saw.

Conditioning is split by what it is. Diffusion time is global per stream and rides AdaLN-Zero.
The physical state is *spatial* -- its job is to place cars and the ball at particular screen
positions -- so it reaches the latents as a short set of per-entity tokens they cross-attend to,
and the state tokens read the latents back the same way. Each stream's tokens carry both
diffusion-time embeddings, so a stream reading the other can tell how far it is to be trusted;
without that the video branch could not know whether the state beside it is exact or pure noise.

Actions are the third input, and unlike the state they are never a target: they are the ego
player's controls, read off the recording, and they ride AdaLN-Zero in both streams exactly as
the video world model's do -- one encoded vector per frame added to that frame's diffusion-time
embedding. The convention is the world model's too: frame i is conditioned on the action that
*produced* it, so a rollout only ever needs inputs it has already seen played. Only the ego
car's controls are available in a single-perspective clip, which is also what makes this
comparable to the single-player video world model; the other three cars stay uncontrolled.

Classifier-free guidance no longer needs a learned null token set: with a noise level on the
state, the honest unconditional branch is that same state at tau = 0, which is in distribution
by construction. `cfg_scale` guides tau_state = 1 against tau_state = 0.
"""

from __future__ import annotations

import contextlib
import itertools
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from einops import rearrange
from pydantic import BaseModel, ConfigDict
from torch import nn

from data.actions import ActionConfig, ActionTensors
from data.batch import Batch
from data.physical_states import PhysicalStateSpec
from dual_stream.data import DEFAULT_EXCLUDE
from dual_stream.state_stream import StateStreamBlock
from neural_renderer.video_model import (
    FrozenCodecModel,
    KVCache,
    VideoDiTBlock,
    append_caches,
    apply_guidance,
    cache_length,
    has_time_attention,
    modulated_head,
    trim_caches,
    zero_init_gates,
)
from physical_world_model.model import split_entities
from physical_world_model.state_flow import StateFlowSpace, StateHead
from training.checkpoints import (
    find_config,
    load_architecture_config,
    load_weights,
    resolve_checkpoint,
)
from training.self_forcing import (
    ContextSplit,
    SelfForcingConfig,
    rollout_mode,
    sample_split,
    splice,
)
from world_model.layers.action_encoder import ActionEncoder
from world_model.layers.rope import PositionRoPE3D, RoPE, SpatialRoPE2D
from world_model.layers.timestep_encoder import DiffusionTimeEmbedding
from world_model.utils import build_inference_schedule

logger = logging.getLogger(__name__)

# The three jobs one set of weights does, named by which stream the model predicts; in the
# first two the other stream is teacher-forced.
MODES = ("predict_video", "predict_state", "predict_joint")


@dataclass
class PerFrameErrors:
    """One flow-matching error per (sample, frame, stream), beside the noise level it was drawn at.

    The losses average this away; keeping it lets evaluation ask how error varies with tau, which
    is what says *where* on the schedule a run is weak. Every field is (b, t) and nothing is
    masked here: `scored_*` marks the frames that stream's loss actually counts (a teacher-forced
    stream is excluded from its own, see `flow_matching_loss`), and the consumer applies it. That
    keeps the shapes static, so no device sync or recompile happens on the training path.
    """

    tau_video: torch.Tensor
    err_video: torch.Tensor
    scored_video: torch.Tensor
    tau_state: torch.Tensor
    err_state: torch.Tensor
    scored_state: torch.Tensor

    def streams(self) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """(tau, err, scored) per stream name."""
        return {
            "video": (self.tau_video, self.err_video, self.scored_video),
            "state": (self.tau_state, self.err_state, self.scored_state),
        }


class DualStreamConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    codec_checkpoint: str | None = None
    stats_path: str | None = None
    # data.physical_states schema of the states (vizdoom_v1: ego in player slot 0).
    state_schema: str = "rocket_league"
    # (height, width) to run the codec at; None = the size it was trained at (RL: 288 x 512).
    video_size: tuple[int, int] | None = None
    normalization: Literal["bounded", "std"] = "bounded"
    # What the state stream's flow matching runs over: the state itself, or the step from the
    # previous frame under the delta statistics. See `StateFlowSpace`. Relative states reach the
    # tokenizer as (noised step, clean previous state), so they cost one extra input vector per
    # token -- the absolute position the latents need in order to place a car.
    state_representation: Literal["absolute", "relative"] = "absolute"
    # Whether each state token also carries the previous frame's clean state. Orthogonal to
    # `state_representation`: a `relative` stream wants it, since a step says how fast things
    # move and never where they are, and an `absolute` one can have it -- at rollout every frame
    # past the first conditions on a clean past that an unanchored absolute stream never saw in
    # training, which is a candidate explanation for its rollouts being jittery.
    state_anchor: bool = False
    # Fraction of training clips whose anchor is masked to zero, i.e. the exact token an
    # unanchored model builds. Keeps an optional anchor a hint rather than a crutch, and covers
    # the one frame that has no past. Whole clips rather than scattered frames, so the unmasked
    # half reproduces the rollout condition exactly. Leave at 0 for a `relative` stream, which
    # has no working regime without its anchor.
    state_anchor_dropout: float = 0.0
    # Also rotate the state tokens' keys in the video's state cross-attention by the anchor's
    # ball and car locations (the renderer's `state_position_rope`). The locations stay in the
    # token content too, since the state head has to predict them. A zeroed anchor (dropped,
    # or an absolute clip's first frame) rotates by nothing.
    state_anchor_position_rope: bool = False
    # Training-only Gaussian noise on the anchor, in its whitened units, at a per-clip sigma
    # drawn from U(0, state_anchor_noise); flags stay clean. A clean ground-truth anchor in
    # training against the model's own state at rollout is an exposure bias: the video learns
    # to trust the anchor (and its position RoPE) exactly. 0 is the paper's model.
    state_anchor_noise: float = 0.0
    exclude_physical_states: tuple[str, ...] = DEFAULT_EXCLUDE
    n_players: int = 4
    hidden_dim: int = 768
    n_head: int = 12
    n_kv_head: int | None = None
    n_layers: int = 12
    n_sampling_steps: int = 10
    schedule_type: str = "linear"
    fps: int = 20
    time_attention_every: int = 4
    # Sigmoid output gate on every self-attention, the video world model's `attention_gating`:
    # one more dim x dim matrix in each qkv projection, in both streams.
    attention_gating: bool = False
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

    # --- action conditioning ---
    # Whose controls the model is conditioned on. "none" is the actionless model this grew out
    # of. "ego" is the recording's local player: the only action stream a single-perspective
    # clip carries, and the same conditioning the single-player video world model ran with,
    # which is what makes the two comparable. Conditioning on all four cars would mean joining
    # the match's other perspectives, which the clip dataset does not read.
    action_conditioning: Literal["none", "ego"] = "none"
    # The action vocabulary, forwarded from the dataset config. Required iff actions are on.
    actions: ActionConfig | None = None
    # Fraction of clips whose keyboard -- and, independently, whose mouse -- is replaced by a
    # learned dropout token, so the model still works when an input stream is missing. The
    # video world model's default.
    dropout_action_prob: float = 0.1

    # --- the state stream ---
    # Width of the state stream. It carries 6 tokens per frame against several hundred latent
    # tokens, so its FLOPs are noise but its parameters are not: at full width it would roughly
    # double the model. None means hidden_dim // 2.
    state_hidden_dim: int | None = None
    state_n_head: int | None = None  # None means n_head
    # Weight on the state stream's flow-matching loss, against the video's at 1.0. The two are
    # per-stream means over very different dimension counts, so this is a real knob.
    state_loss_weight: float = 1.0
    # Sampling weights over MODES, i.e. how much training each of the three inference modes
    # gets. (1, 0, 0) recovers the state-conditioned renderer this grew out of.
    mode_weights: tuple[float, float, float] = (0.4, 0.2, 0.4)
    # Sigma at which the whitened state space is clipped; see StateFlowSpace. A relative space
    # is never clipped, as in the physical world model.
    state_flow_clip: float = 4.0
    # Noise level a finished *state* frame is cached at, the state analogue of `noise_level`.
    state_noise_level: float | None = 0.2

    # Guidance strength on the physical state at sampling time: guides tau_state = 1 against
    # tau_state = 0 (a pure-noise state, the honest uninformative branch). 1.0 disables it and
    # skips the doubled forward. Only meaningful when the state is teacher-forced.
    cfg_scale: float = 1.0
    # Noise level at which a finished frame is written into the kv-cache: an extra forward pass
    # re-noises it to tau = 1 - noise_level first. Caching generated frames as if they were clean
    # is what lets rollout error compound silently, so the rollout tells the model how much to
    # trust its own past. A teacher-forced stream is always cached at tau = 1: it really is
    # clean, the same argument the prompt rests on. Setting *both* noise levels to None skips
    # the extra pass and caches the frames as the final diffusion step saw them instead.
    noise_level: float | None = 0.2
    # Retired: the saved configs carry it, at the one value every paper run used.
    activation_checkpointing: Literal[False] = False

    @property
    def action_conditioned(self) -> bool:
        return self.action_conditioning != "none"

    @property
    def relative_state(self) -> bool:
        return self.state_representation == "relative"

    @property
    def state_dim_hidden(self) -> int:
        return self.state_hidden_dim or self.hidden_dim // 2

    @property
    def state_heads(self) -> int:
        return self.state_n_head or self.n_head


class StateTokenizer(nn.Module):
    """Per-frame physical states as a short set of per-entity tokens, one stream's worth.

    One token for the game group, one for the ball, one per car slot, and -- when `maps` is
    configured -- one for the arena, taken from a learned per-map embedding. The cars share an
    encoder -- the slots are canonically ordered by (team, player_id), so identity comes
    from a learned per-entity embedding instead of from separate weights -- and the ego car
    carries an extra marker, since it is the one the camera follows.

    Both diffusion times are added to every token: the state's own, because a reader has to
    know how noisy this state is, and the video's, because the state stream reads the latents
    and has to know how noisy *they* are. The video stream learns tau_video through AdaLN, and
    these tokens are the only place it can learn tau_state.

    Under an anchored flow space each entity's encoder takes two vectors rather than one: the
    noised state being modeled, and the clean previous state. A relative space needs the anchor --
    a step says how fast things move and never where they are, and the anchor is the only place
    either stream can find out. An absolute space merely gets it, and gets it zeroed for part of
    training, which is exactly the token it would have built without one.
    """

    def __init__(self, config: DualStreamConfig, spec: PhysicalStateSpec):
        super().__init__()
        h = config.state_dim_hidden
        env, cars = split_entities(
            spec.entity_index_groups(), config.n_players, spec.schema.player_group
        )

        self.n_env = len(env)
        self.n_entities = self.n_env + len(cars) + (1 if config.maps else 0)
        self.n_inputs = 2 if config.state_anchor else 1

        # One encoder per env group (their widths differ), one shared across the car slots.
        self.env_widths = [len(cols) for _, cols in env]
        self.register_buffer(
            "env_columns",
            torch.tensor([i for _, cols in env for i in cols], dtype=torch.long),
            persistent=False,
        )
        self.env_encoders = nn.ModuleList(
            nn.Linear(width * self.n_inputs, h) for width in self.env_widths
        )
        self.register_buffer("car_columns", torch.tensor(cars, dtype=torch.long), persistent=False)
        self.car_encoder = nn.Linear(len(cars[0]) * self.n_inputs, h)
        self.map_embedding = nn.Embedding(len(config.maps), h) if config.maps else None

        self.entity_embedding = nn.Embedding(self.n_entities, h)
        self.ego_embedding = nn.Embedding(2, h)
        self.register_buffer(
            "entity_ids", torch.arange(self.n_entities, dtype=torch.long), persistent=False
        )

    def forward(
        self,
        features: torch.Tensor,
        slot: torch.Tensor,
        tau_tokens: torch.Tensor,
        map_id: torch.Tensor | None = None,
        anchor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # features: (b, t, spec.dim) whitened states; slot: (b,); map_id: (b,) long, required
        # iff `maps` is configured; tau_tokens: (b, t, 1, h), both streams' diffusion-time
        # embeddings already summed; anchor: (b, t, spec.dim), the clean previous state a
        # anchored flow space carries, required iff the flow space is anchored.
        b = features.shape[0]
        assert (anchor is not None) == (self.n_inputs == 2), (
            "the state tokenizer takes an anchor exactly when the flow space is anchored"
        )

        def env_groups(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return x.index_select(-1, self.env_columns).split(self.env_widths, dim=-1)

        def car_groups(x: torch.Tensor) -> torch.Tensor:
            flat = x.index_select(-1, self.car_columns.reshape(-1))
            return flat.unflatten(-1, self.car_columns.shape)

        env_features = env_groups(features)
        car_features = car_groups(features)
        if anchor is not None:
            env_features = tuple(
                torch.cat([group, group_anchor], dim=-1)
                for group, group_anchor in zip(env_features, env_groups(anchor))
            )
            car_features = torch.cat([car_features, car_groups(anchor)], dim=-1)
        tokens = [
            encoder(group)[..., None, :] for encoder, group in zip(self.env_encoders, env_features)
        ]
        tokens.append(self.car_encoder(car_features))
        if self.map_embedding is not None:
            assert map_id is not None, "`maps` is configured but no map_id was passed"
            map_token = self.map_embedding(map_id)[:, None, None]
            tokens.append(map_token.expand(-1, features.shape[1], -1, -1))
        out = torch.cat(tokens, dim=-2) + self.entity_embedding(self.entity_ids)

        # Mark which car token is the ego car, whose camera this clip is rendered from.
        is_ego = torch.zeros(b, self.n_entities, dtype=torch.long, device=features.device)
        is_ego.scatter_(1, (slot + self.n_env)[:, None], 1)
        return out + self.ego_embedding(is_ego)[:, None] + tau_tokens


class DualCaches:
    """The two temporal kv-cache lists a streaming rollout carries, one per stream.

    The video cache holds one entry per frame; the state cache holds `n_entities` (its
    block-causal attention runs over the flattened (t, e) sequence), so the same frame window
    scales by `n_entities` before it bounds the state FIFO.
    """

    def __init__(self, video: list[KVCache | None], state: list[KVCache | None], n_entities: int):
        self.video = video
        self.state = state
        self.n_entities = n_entities

    @property
    def n_frames(self) -> int:
        return cache_length(self.video + self.state)

    def _state_window(self, window: int | None) -> int | None:
        return None if window is None else window * self.n_entities

    def trim(self, window: int | None) -> DualCaches:
        return DualCaches(
            trim_caches(self.video, window),
            trim_caches(self.state, self._state_window(window)),
            self.n_entities,
        )

    def append(self, new: DualCaches, window: int | None) -> DualCaches:
        return DualCaches(
            append_caches(self.video, new.video, window),
            append_caches(self.state, new.state, self._state_window(window)),
            self.n_entities,
        )


class DualStreamBackbone(nn.Module):
    """Two flow-matching streams over a clip: video latents and physical states.

    Layer i runs the video block and then the state block, so within a layer the latents read
    the state as of layer i - 1 and the state reads the latents as of layer i. Both cross-stream
    paths are within-frame only; everything across time flows through each stream's own causal
    temporal attention. That is what keeps the streaming rollout exact -- a generated frame needs
    nothing from the other stream's future, and each stream's past is a plain kv-cache.
    """

    def __init__(
        self,
        config: DualStreamConfig,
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
        # video frames. The model's frame is the latent frame: the state stream runs at that
        # rate too, one state per latent, and the actions are pooled over the video frames a
        # latent covers. `config.fps` stays the video rate the clips are loaded at.
        self.temporal_downsampling = temporal_downsampling
        assert config.fps % temporal_downsampling == 0, (
            f"{config.fps} fps does not divide into latent frames of {temporal_downsampling}"
        )
        model_fps = config.fps // temporal_downsampling

        self.spec = PhysicalStateSpec(
            tuple(config.exclude_physical_states), schema=config.state_schema
        )
        # The flow space owns the state end to end: `normalization` picks the whitening it
        # inverts, so unlike the renderer there is no second `StateNormalizer` on the input
        # side. Only one convention may own the state when the state is also a target.
        self.state_flow = StateFlowSpace(
            self.spec,
            config.stats_path,
            config.normalization,
            config.state_flow_clip,
            relative=config.relative_state,
            anchored=config.state_anchor,
        )

        h = config.hidden_dim
        state_h = config.state_dim_hidden
        self.tau_embedding = DiffusionTimeEmbedding(h)
        self.slot_embedding = nn.Embedding(config.n_players, h)
        self.latent_proj = nn.Linear(latent_dim, h)
        self.spatial_rope = SpatialRoPE2D(h // config.n_head)
        self.temporal_rope = RoPE(h // config.n_head, fps=model_fps)
        self.state_temporal_rope = RoPE(state_h // config.state_heads, fps=model_fps)
        self.state_tau_embedding = DiffusionTimeEmbedding(state_h)
        self.video_tau_embedding_for_state = DiffusionTimeEmbedding(state_h)
        self.state_tokenizer = StateTokenizer(config, self.spec)
        self.anchor_rope = None
        if config.state_anchor_position_rope:
            assert config.state_anchor, "state_anchor_position_rope reads the anchor"
            self.anchor_rope = PositionRoPE3D(
                h // config.n_head, extent=self.spec.schema.rope_extent
            )
            self._init_anchor_positions()
        self.blocks = nn.ModuleList(
            VideoDiTBlock(
                config,
                time_attention=has_time_attention(config, i),
                state_attention=i % config.state_attention_every == 0,
                gating=config.attention_gating,
                state_dim=state_h,
            )
            for i in range(config.n_layers)
        )
        self.state_blocks = nn.ModuleList(
            StateStreamBlock(
                dim=state_h,
                video_dim=config.hidden_dim,
                n_head=config.state_heads,
                n_kv_head=None,
                attention_context=config.attention_context,
                gating=config.attention_gating,
            )
            for _ in range(config.n_layers)
        )
        self.state_head = StateHead(state_h, self.spec, config.n_players)
        # One action vector per frame, added to both streams' AdaLN conditioning. The state
        # stream is narrower, so it takes a projection of the same vector rather than an
        # encoder of its own.
        self.action_encoder, self.action_to_state = None, None
        if config.action_conditioned:
            assert config.actions is not None, (
                "action_conditioning needs an action config; forward the dataset's `actions` "
                "block to the model config"
            )
            self.action_encoder = ActionEncoder(
                num_key_presses=len(config.actions.valid_keys),
                dim=h,
                # One action step per video frame in this dataset: the steps a latent frame
                # covers are pooled into its one conditioning vector by a learned linear map,
                # as in the video world model.
                temporal_downsampling=temporal_downsampling,
                dropout_prob=config.dropout_action_prob,
                learned_temporal_pool=True,
            )
            self.action_to_state = nn.Linear(h, state_h)
        self.final_norm = nn.LayerNorm(h, elementwise_affine=False)
        self.final_modulation = nn.Linear(h, 2 * h)
        self.head = nn.Linear(h, latent_dim)

        zero_init_gates(self)
        self.state_head.zero_init()

    def _init_anchor_positions(self) -> None:
        """The location columns of each state token, in the tokenizer's entity order."""
        names = self.spec.field_names
        if self.spec.schema.is_rocket_league:
            location = {i for i, name in enumerate(names) if ".location." in name}
            n_positioned = 1 + self.config.n_players
        else:
            location = {c for cols in self.spec.position_index_groups() for c in cols}
            n_positioned = len(self.spec.schema.position_entity_keys())
        assert len(location) == 3 * n_positioned, (
            "state_anchor_position_rope needs the ball and car location fields in the spec"
        )
        groups = [cols for _, cols in self.spec.entity_index_groups()]
        rows = [[c for c in cols if c in location] or [0, 0, 0] for cols in groups]
        has = [any(c in location for c in cols) for cols in groups]
        if self.config.maps:
            rows.append([0, 0, 0])
            has.append(False)
        assert len(rows) == self.state_tokenizer.n_entities
        self.register_buffer("anchor_position_columns", torch.tensor(rows), persistent=False)
        self.register_buffer(
            "anchor_has_position", torch.tensor(has, dtype=torch.float32), persistent=False
        )

    def anchor_rotary(
        self, anchor: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Per-token key rotations (b, t, n_entities, head_dim) from the anchor's raw locations,
        or None without `state_anchor_position_rope`. An all-zero anchor frame is an absent one
        and gets the identity rotation."""
        if self.anchor_rope is None:
            return None
        assert anchor is not None, "state_anchor_position_rope needs the anchor"
        flow = self.state_flow
        raw = anchor.float() * flow.anchor_scale + flow.anchor_center
        present = anchor.ne(0).any(dim=-1).float()
        cols = self.anchor_position_columns
        pos = raw.index_select(-1, cols.reshape(-1)).unflatten(-1, cols.shape)
        pos = pos * self.anchor_has_position[:, None] * present[..., None, None]
        return self.anchor_rope(pos)

    # No `_pre_embed` here, unlike the renderer: the state reaching this model is already in
    # the flow space, because that is the space its noise was added in. Normalizing it a second
    # time on the input side would put the two streams on different conventions.

    def encode_actions(self, actions: ActionTensors | None, t: int) -> torch.Tensor | None:
        """The ego player's controls as one conditioning vector per frame, (b, t, hidden_dim).

        `actions` carries one step per *video* frame -- the input recorded *during* that frame --
        and each model frame is conditioned on the actions that produced its video frames, i.e.
        the steps ending one before it. That is what `ActionEncoder` builds: it pools the steps
        of each latent frame and prepends a learned token for the frame with no predecessor, the
        same convention (and the same `temporal_downsampling - 1` offset) as
        `LatentWorldModel.forward`. A rollout therefore only ever needs inputs it has already
        seen played.

        Called once per training step or once per rollout, never inside a diffusion loop: the
        encoder samples its own key/mouse dropout, and redrawing it per denoising step would
        move the conditioning under the sampler.
        """
        if self.action_encoder is None:
            return None
        assert actions is not None, "this model is action-conditioned: pass `actions`"
        td = self.temporal_downsampling
        assert actions.n_steps == t * td, (
            f"{actions.n_steps} action steps for {t} frames at temporal downsampling {td}"
        )
        off = td - 1
        return self.action_encoder(actions.slice_time(off, (t - 1) * td + off))

    def _embed(
        self,
        z_t: torch.Tensor,
        s_t: torch.Tensor,
        slot: torch.Tensor,
        tau_video: torch.Tensor,
        tau_state: torch.Tensor,
        map_id: torch.Tensor | None = None,
        anchor: torch.Tensor | None = None,
        action_cond: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t = z_t.shape[:2]

        def embed(module: nn.Module, tau: torch.Tensor) -> torch.Tensor:
            return module(tau[:, :, None, None, None]).reshape(b, t, 1, -1)

        cond = embed(self.tau_embedding, tau_video)
        state_cond = embed(self.state_tau_embedding, tau_state)
        # Built before the action joins the conditioning, so the state *tokens* stay a function
        # of the two noise levels alone; the action reaches both streams through AdaLN only.
        tau_tokens = state_cond + embed(self.video_tau_embedding_for_state, tau_video)
        if action_cond is not None:
            assert self.action_to_state is not None
            cond = cond + action_cond[:, :, None]
            state_cond = state_cond + self.action_to_state(action_cond)[:, :, None]
        state_tokens = self.state_tokenizer(s_t, slot, tau_tokens, map_id, anchor)
        x = self.latent_proj(z_t) + self.slot_embedding(slot)[:, None, None]
        return x, cond, state_tokens, state_cond

    def forward(
        self,
        z_t: torch.Tensor,
        s_t: torch.Tensor,
        slot: torch.Tensor,
        tau_video: torch.Tensor,
        tau_state: torch.Tensor,
        map_id: torch.Tensor | None = None,
        anchor: torch.Tensor | None = None,
        action_cond: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Velocity fields for both streams.

        z_t: (b, t, s, c_latent); s_t: (b, t, D) whitened; slot: (b,);
        tau_video, tau_state: (b, t); anchor: (b, t, D), required iff the flow space is relative;
        action_cond: (b, t, hidden_dim) from `encode_actions`, required iff actions are on.
        Returns (v_video, v_state), each shaped like its input.
        """
        x, cond, s, state_cond = self._embed(
            z_t, s_t, slot, tau_video, tau_state, map_id, anchor, action_cond
        )
        spatial_rotary_emb = self.spatial_rope(self.latent_height, self.latent_width, z_t.device)
        temporal_rotary_emb = self.temporal_rope(z_t.shape[1], z_t.device)
        state_rotary_emb = self.state_temporal_rope(z_t.shape[1], z_t.device)
        anchor_rotary_emb = self.anchor_rotary(anchor)
        for block, state_block in zip(self.blocks, self.state_blocks):
            x, _ = block(x, cond, s, spatial_rotary_emb, temporal_rotary_emb, anchor_rotary_emb)
            s, _ = state_block(s, state_cond, x, state_rotary_emb)
        return modulated_head(self, x, cond), self.state_head(s, state_cond)

    def forward_streaming(
        self,
        z_t: torch.Tensor,
        s_t: torch.Tensor,
        slot: torch.Tensor,
        tau_video: torch.Tensor,
        tau_state: torch.Tensor,
        caches: DualCaches | None = None,
        return_kv: bool = False,
        map_id: torch.Tensor | None = None,
        anchor: torch.Tensor | None = None,
        action_cond: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, DualCaches | None]:
        """Uncompiled forward with temporal kv-cache plumbing for streaming inference.

        With `caches` set, the inputs must be the single frame that follows them. Returned
        caches hold only this call's frames; the caller appends them with `DualCaches.append`.

        Temporal positions are taken from the cache length rather than from an absolute frame
        index: RoPE only ever sees query-key differences, and once the cache is windowed the
        absolute index no longer says how many keys are actually there.
        """
        x, cond, s, state_cond = self._embed(
            z_t, s_t, slot, tau_video, tau_state, map_id, anchor, action_cond
        )
        spatial_rotary_emb = self.spatial_rope(self.latent_height, self.latent_width, z_t.device)
        positions = (0 if caches is None else caches.n_frames) + z_t.shape[1]
        temporal_rotary_emb = self.temporal_rope(positions, z_t.device)
        state_rotary_emb = self.state_temporal_rope(positions, z_t.device)
        anchor_rotary_emb = self.anchor_rotary(anchor)

        new_video: list[KVCache | None] = []
        new_state: list[KVCache | None] = []
        for i, (block, state_block) in enumerate(zip(self.blocks, self.state_blocks)):
            x, to_cache = block(
                x,
                cond,
                s,
                spatial_rotary_emb,
                temporal_rotary_emb,
                anchor_rotary_emb,
                kv_cache=None if caches is None else caches.video[i],
                return_kv=return_kv,
            )
            new_video.append(to_cache)
            s, to_cache = state_block(
                s,
                state_cond,
                x,
                state_rotary_emb,
                kv_cache=None if caches is None else caches.state[i],
                return_kv=return_kv,
            )
            new_state.append(to_cache)
        return (
            modulated_head(self, x, cond),
            self.state_head(s, state_cond),
            DualCaches(new_video, new_state, self.state_tokenizer.n_entities)
            if return_kv
            else None,
        )

    # --- training ---

    def sample_taus(
        self, b: int, t: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-frame noise levels for both streams, plus the mode index each sample drew.

        Diffusion forcing draws an independent level per (sample, frame, stream). On top of
        that, a per-sample mode pins one stream's whole tau vector to 1, because that corner --
        teacher forcing -- is what two of the three inference modes ask for, and `torch.rand`
        reaches it with probability zero.

        Note both streams are always *evaluated*, whatever the mode; only the noise levels
        differ. A mode that skipped a branch would leave parameters without gradients, which
        is what trips DDP.
        """
        weights = torch.tensor(self.config.mode_weights, device=device, dtype=torch.float32)
        mode = torch.multinomial(weights, b, replacement=True)
        tau_video = torch.rand(b, t, device=device)
        tau_state = torch.rand(b, t, device=device)
        predict_video = (mode == MODES.index("predict_video"))[:, None]
        predict_state = (mode == MODES.index("predict_state"))[:, None]
        tau_state = torch.where(predict_video, torch.ones_like(tau_state), tau_state)
        tau_video = torch.where(predict_state, torch.ones_like(tau_video), tau_video)
        return tau_video, tau_state, mode

    def drop_anchors(self, anchor: torch.Tensor | None) -> torch.Tensor | None:
        """Mask a training batch's anchors to zero on a per-clip coin flip.

        A zeroed anchor is precisely the token an unanchored model builds, so the anchored and
        unanchored regimes share every weight and the model has to work in both. Whole clips
        rather than scattered frames: the anchor is per-frame conditioning that the temporal
        attention then mixes across the window, so only an entirely anchored clip is the
        condition a rollout actually runs in.

        At the default rate of 0 this is the identity, which is what a `relative` stream wants --
        it has no working regime without its anchor, so there is nothing to train for.
        """
        if anchor is None or self.config.state_anchor_dropout == 0.0:
            return anchor
        keep = torch.rand(anchor.shape[0], 1, 1, device=anchor.device)
        return anchor * (keep >= self.config.state_anchor_dropout)

    def noise_anchors(self, anchor: torch.Tensor | None) -> torch.Tensor | None:
        """Add `state_anchor_noise` (see the config) to a training batch's anchors. At 0 it draws
        nothing, so the paper's RNG stream is unchanged."""
        sigma_max = self.config.state_anchor_noise
        if anchor is None or sigma_max == 0.0 or not self.training:
            return anchor
        sigma = torch.rand(anchor.shape[0], 1, 1, device=anchor.device) * sigma_max
        noise = torch.randn_like(anchor) * sigma.to(anchor.dtype)
        flags = self.state_flow.flag_mask.to(anchor.device)
        return anchor + noise.masked_fill(flags, 0.0)

    def flow_matching_loss(
        self,
        z_1: torch.Tensor,
        state: torch.Tensor,
        slot: torch.Tensor,
        map_id: torch.Tensor | None = None,
        actions: ActionTensors | None = None,
        has_video: torch.Tensor | None = None,
        has_state: torch.Tensor | None = None,
        self_forced: ContextSplit | None = None,
    ) -> tuple[dict[str, torch.Tensor], PerFrameErrors]:
        """Both streams' flow-matching losses, plus per-family detail on the state.

        `state` is raw physical state; whitening into the flow space happens here, so the rest
        of the model only ever sees whitened states.

        Each stream is scored *only where it was noised*. At tau = 1 a stream's input already is
        its clean value, so the best prediction of `x_1 - x_0` is the input minus a mean-zero
        noise the model never saw: a degenerate target that teaches the head to copy its input
        and, worse, whose irreducible error would swamp the real loss. A teacher-forced stream is
        an input, so it is dropped from its own loss and kept in the other's. In the
        `(1, 0, 0)` arm the video mask is all ones and this reduces exactly to the renderer's
        plain MSE. A relative flow space drops one more frame from the state loss: the clip's
        first, whose step target is the constant zero.

        The second return value is the same errors before they are averaged over frames, which
        evaluation scatters against tau.

        `has_video` / `has_state` ((b,) bool, None = all present) mark samples of a mixed-modality
        batch whose stream is a zero placeholder: a state-only rlsynth clip has no camera, a
        video-only recording no physics. Absence is a statement about the *loss*, not the input,
        and it cannot be read off tau: tau = 0 is the generative corner, the most trained one,
        so deriving "absent" from it would delete the unconditional branch from training. An
        absent stream is pinned to tau = 0 (pure noise in, which says nothing about the data
        either way), its clean value and anchor zeroed, and it is dropped from its own loss
        while still being evaluated, so no parameter goes without a gradient. With both None
        this is exactly the paired loss.

        `self_forced` (training.self_forcing, mode `context`) marks the samples whose `z_1` and
        `state` already carry the model's own rollout over part of their history. On those,
        every frame up to the end of the rollout is context: held at the serving cache level
        (video tau = 1 - noise_level, state tau = 1 - state_noise_level, the levels the rollout
        cached them at) and never scored; the frames after it are noised as usual (both streams
        free, the joint mode a rollout runs in) and only their video is scored. Their state is
        not: the recorded states after a drifted rollout differ from it by a jump no rollout
        ever makes, which a relative stream would be taught to take.
        """
        s_1, anchor = self.state_flow.encode_clip(state)
        anchor = self.noise_anchors(self.drop_anchors(anchor))
        action_cond = self.encode_actions(actions, z_1.shape[1])
        # Drawn in this order (noise, then taus) so a paired batch reproduces the RNG stream of
        # the loss before presence flags existed.
        z_0 = torch.randn_like(z_1)
        s_0 = torch.randn_like(s_1)
        tau_video, tau_state, mode = self.sample_taus(z_1.shape[0], z_1.shape[1], z_1.device)
        present_video = present_state = None
        if has_video is not None:
            present_video = has_video.to(tau_video.dtype)[:, None]  # (b, 1)
            tau_video = tau_video * present_video
            z_1 = z_1 * present_video[..., None, None].to(z_1.dtype)
        if has_state is not None:
            present_state = has_state.to(tau_state.dtype)[:, None]
            tau_state = tau_state * present_state
            s_1 = s_1 * present_state[..., None].to(s_1.dtype)
            if anchor is not None:
                anchor = anchor * present_state[..., None].to(anchor.dtype)
        context = forced = None
        if self_forced is not None:
            context = self_forced.context_mask(z_1.shape[1])
            forced = self_forced.forced[:, None]
            if self_forced.forced.any():
                # A forced sample runs in the joint mode: neither stream teacher-forced.
                tau_video = torch.where(forced, torch.rand_like(tau_video), tau_video)
                tau_state = torch.where(forced, torch.rand_like(tau_state), tau_state)
            noise_video, noise_state = self_forced.cache_noise
            tau_video = torch.where(context, 1.0 - noise_video, tau_video)
            tau_state = torch.where(context, 1.0 - noise_state, tau_state)
        z_t = tau_video[:, :, None, None] * z_1 + (1 - tau_video[:, :, None, None]) * z_0
        s_t = tau_state[:, :, None] * s_1 + (1 - tau_state[:, :, None]) * s_0

        pred_video, pred_state = self(
            z_t, s_t, slot, tau_video, tau_state, map_id, anchor, action_cond
        )
        # Columns the statistics call constant are left out: their target never varies, so
        # regressing them would only teach the head to emit a bias.
        mask = self.state_flow.target_mask
        video_err = (pred_video.float() - (z_1 - z_0).float()) ** 2
        state_err = (pred_state.float() - (s_1 - s_0).float()) ** 2

        noised_video = (tau_video < 1.0).float()
        noised_state = (tau_state < 1.0).float()
        if self.state_flow.relative:
            # A relative clip opens on a zero step, which is a constant target the head has no
            # way to recognize as one. Scoring it would only add irreducible error.
            noised_state[:, 0] = 0.0
        if present_video is not None:
            noised_video = noised_video * present_video
        if present_state is not None:
            noised_state = noised_state * present_state
        if context is not None:
            noised_video = noised_video * (~context).float()
            noised_state = noised_state * (~forced).float()

        def per_frame_mean(err: torch.Tensor) -> torch.Tensor:
            # err: (b, t, ...) -> (b, t), one number per frame.
            return err.flatten(2).mean(-1) if err.dim() > 2 else err

        def masked(err: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            # err: (b, t, ...) -> a scalar over the (sample, frame) pairs `weight` selects.
            # The denominator is clamped because a small batch can be teacher-forced in one
            # stream throughout, which just means that stream has no signal this step.
            return (per_frame_mean(err) * weight).sum() / weight.sum().clamp_min(1.0)

        per_frame_video = per_frame_mean(video_err)
        per_frame_state = per_frame_mean(state_err[..., mask])
        loss_video = (per_frame_video * noised_video).sum() / noised_video.sum().clamp_min(1.0)
        loss_state = (per_frame_state * noised_state).sum() / noised_state.sum().clamp_min(1.0)

        losses = {
            "loss_total": loss_video + self.config.state_loss_weight * loss_state,
            "loss_video": loss_video.detach(),
            "loss_state": loss_state.detach(),
        }
        with torch.no_grad():
            for family, columns in self.state_flow.family_columns.items():
                keep = [c for c in columns if mask[c]]
                if keep:
                    losses[f"loss_state_{family}"] = masked(state_err[..., keep], noised_state)
            flags = self.state_flow.flag_mask & mask
            if flags.any():
                losses["loss_state_flags"] = masked(state_err[..., flags], noised_state)
            for i, name in enumerate(MODES):
                losses[f"frac_mode_{name}"] = (mode == i).float().mean()
            if self_forced is not None:
                f = self_forced.forced
                losses["frac_self_forced"] = f.float().mean()
                if f.any():
                    target = noised_video * f[:, None].float()
                    losses["loss_video_self_forced"] = (
                        per_frame_video * target
                    ).sum() / target.sum().clamp_min(1.0)
        per_frame = PerFrameErrors(
            tau_video=tau_video.detach(),
            err_video=per_frame_video.detach(),
            scored_video=noised_video.bool(),
            tau_state=tau_state.detach(),
            err_state=per_frame_state.detach(),
            scored_state=noised_state.bool(),
        )
        return losses, per_frame

    @torch.no_grad()
    def self_forced_history(
        self,
        z_1: torch.Tensor,
        state: torch.Tensor,
        slot: torch.Tensor,
        cfg: SelfForcingConfig,
        stream_kwargs: dict,
        map_id: torch.Tensor | None = None,
        actions: ActionTensors | None = None,
        eligible: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, ContextSplit]:
        """Self-forcing, mode `context` (training.self_forcing): replace `cfg.steps` frames of
        the history of a share of the batch with the model's own joint rollout from the frames
        before them, by the serving loop (`stream`: kv-cached, the full sampler, each finished
        frame re-noised to the cache level) without gradients. `z_1` (b, t, s, c) normalized
        latents, `state` (b, t, D) raw latent-rate states, `actions` at the video rate;
        `stream_kwargs` the sampler (`n_steps`, `schedule_type`, `cfg_scale`, `noise_level`,
        `state_noise_level`). Returns the spliced latents and states and the split the loss
        reads (`flow_matching_loss(self_forced=...)`), carrying the two cache levels."""
        assert cfg.mode == "context", (
            f"the dual-stream model self-forces in mode context, not {cfg.mode}"
        )
        b, t = z_1.shape[:2]
        split = sample_split(cfg, b, t, z_1.device, eligible=eligible)
        split.cache_noise = (
            float(stream_kwargs.get("noise_level") or 0.0),
            float(stream_kwargs.get("state_noise_level") or 0.0),
        )
        if not split.forced.any():
            return z_1, state, split
        p, k = int(split.prompt[0]), cfg.steps
        # Only the forced samples are rolled out: the others keep their recorded history.
        idx = split.forced.nonzero().squeeze(1)
        if actions is not None:
            actions = actions.slice_time(0, (p + k) * self.temporal_downsampling).select(idx)
        frames = list(
            self.stream(
                slot[idx],
                z_1[idx, : p + k],
                state[idx, : p + k],
                p,
                teacher_video=False,
                teacher_state=False,
                map_id=None if map_id is None else map_id[idx],
                actions=actions,
                **stream_kwargs,
            )
        )
        z_roll, s_roll = torch.zeros_like(z_1), torch.zeros_like(state)
        z_roll[idx, p : p + k] = torch.cat([f[0] for f in frames], dim=1).to(z_1.dtype)
        s_roll[idx, p : p + k] = torch.cat([f[1] for f in frames], dim=1).to(state.dtype)
        return splice(z_1, z_roll, split), splice(state, s_roll, split), split

    # --- inference ---

    @torch.no_grad()
    def stream(
        self,
        slot: torch.Tensor,
        z: torch.Tensor,
        state: torch.Tensor,
        n_context: int,
        teacher_video: bool,
        teacher_state: bool,
        n_steps: int,
        schedule_type: str,
        cfg_scale: float = 1.0,
        noise_level: float | None = 0.2,
        state_noise_level: float | None = 0.2,
        map_id: torch.Tensor | None = None,
        actions: ActionTensors | None = None,
        blind_state: bool = False,
        absent_video: bool = False,
        absent_state: bool = False,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Autoregressive frame-by-frame denoising of both streams, with sliding kv-caches.

        One loop covers all three modes; `teacher_video` / `teacher_state` say which stream is
        given rather than generated. A teacher-forced stream is fed at tau = 1 for every frame
        and cached there -- it really is clean, the same argument the prompt rests on. A
        generated stream walks the diffusion schedule, is projected back onto the state manifold
        if it is the state, and is cached at tau = 1 - noise_level: a (value, tau) pair training
        actually saw, unlike tau = 1, which `torch.rand` never samples. With both noise levels
        None the last diffusion step's kv is reused instead, one fewer forward per frame.

        Yields one (latent frame, raw state frame) pair per generated frame, so callers can decode
        as each lands (the real-time serving pattern) or just collect them. Both streams' caches
        are FIFOs of attention_context - 1 frames -- each generated frame attends to exactly the
        window it trained with, itself included -- and slide forward together.

        `z` holds clean latents: the first `n_context` frames are the prompt, and all t_total of
        them if the video is teacher-forced. `state` is raw physical state on the same
        convention. Under guidance both branches share one latent trajectory but keep their own
        caches, so the prompt pass is doubled too.

        Under an anchored flow space each frame conditions on the previous *emitted* state -- the
        prompt's last ground-truth frame, then whatever the rollout produced -- which is what
        makes the anchors the model conditions on at inference its own rather than the truth's.
        A relative frame additionally steps from it.

        `actions` covers prompt and rollout alike, one step per frame. It is encoded once for the
        whole clip and then sliced per frame, which is exact: the encoding is per-frame, so a
        frame's conditioning does not depend on how much of the clip was handed over at once.

        `blind_state` cuts the state stream's own history out of the loop: every cached state
        frame, the prompt's included, is written as pure noise at tau = 0 and every anchor is
        zeroed, so nothing about any other frame's state reaches the model and each frame's state
        is read off the pixels in the window alone. With the video teacher-forced that is the
        "ahistoric" inverse-renderer read-out the uncertainty probe samples. It needs a stream
        whose zeroed anchor is in distribution: an unanchored absolute one, or an anchored one
        trained with anchor dropout. A relative frame is a step from the previous state, which is
        exactly what blinding removes.

        `absent_video` is the mixed-modality model's state-only mode, for data with no camera
        (rlsynth): the video stream is held at tau = 0 -- pure noise, the regime an absent stream
        trained in -- for every frame, prompt included, and never denoised. `z` is then only read
        for its shape. The yielded latents are that noise.

        `absent_state` is its mirror, the video-only mode, for video with no state to give
        (human gameplay): the state stream is held at tau = 0 -- pure noise, zeroed anchors, the
        exact input a video-only training clip gave it -- for every frame and never denoised, so
        only the video is generated. Unlike `blind_state` it does not ask the model to read
        states off the pixels, so it suits relative streams too. The yielded states are the
        prompt's last raw state, held.
        """
        assert not (teacher_video and teacher_state), "nothing left to sample"
        assert n_context >= 1, "the rollout needs at least one prompt frame to step from"
        assert not (absent_video and teacher_video), "a teacher-forced video cannot be absent"
        assert not (absent_state and (teacher_state or blind_state or absent_video)), (
            "an absent state is neither given, hidden, nor alongside an absent video"
        )
        if blind_state:
            assert not teacher_state, "a teacher-forced state cannot also be hidden"
            assert not self.config.relative_state, (
                "a relative frame is a step from the previous state, which is what blinding removes"
            )
            assert not self.config.state_anchor or self.config.state_anchor_dropout > 0, (
                "a blind rollout zeroes every anchor, which this model never saw in training "
                "(state_anchor_dropout = 0)"
            )
            assert not (noise_level is None and state_noise_level is None), (
                "a blind rollout acts on the state's cache write, which reusing the last step skips"
            )
        b, t_total = state.shape[:2]
        window = self.config.attention_context
        window = None if window is None else window - 1
        device = state.device
        s_all, anchor_all = self.state_flow.encode_clip(state)
        action_all = self.encode_actions(actions, t_total)
        timesteps = build_inference_schedule(n_steps, device, schedule_type)
        # Guidance contrasts a teacher-forced state against pure noise, so it says nothing
        # unless the state is what is being conditioned on.
        guided = cfg_scale != 1.0 and teacher_state
        n = 2 * b if guided else b
        reuse_last_step = noise_level is None and state_noise_level is None

        def branch(x: torch.Tensor) -> torch.Tensor:
            return x.repeat(2, *([1] * (x.dim() - 1))) if guided else x

        map_id_in = None if map_id is None else branch(map_id)

        # One fixed noise for the unconditional branch, reused at every step and frame: a fresh
        # draw per step would make the branch being guided against jitter.
        s_uncond = torch.randn(b, 1, s_all.shape[-1], device=device)

        def state_input(
            s_frames: torch.Tensor, tau: torch.Tensor, anchor: torch.Tensor | None
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            if not guided:
                return s_frames, tau, anchor
            uncond = s_uncond.expand_as(s_frames)
            return (
                torch.cat([s_frames, uncond]),
                torch.cat([tau, torch.zeros_like(tau)]),
                None if anchor is None else torch.cat([anchor, torch.zeros_like(anchor)]),
            )

        if (blind_state or absent_state) and anchor_all is not None:
            anchor_all = torch.zeros_like(anchor_all)
        prompt_state = s_all[:, :n_context]
        prompt_tau = torch.ones(b, n_context, device=device)
        if blind_state or absent_state:
            prompt_state, prompt_tau = torch.randn_like(prompt_state), torch.zeros_like(prompt_tau)
        s_prompt, tau_state_prompt, anchor_prompt = state_input(
            prompt_state,
            prompt_tau,
            None if anchor_all is None else anchor_all[:, :n_context],
        )
        z_prompt, tau_video_prompt = z[:, :n_context], torch.ones(n, n_context, device=device)
        if absent_video:
            z_prompt, tau_video_prompt = (
                torch.randn_like(z_prompt),
                torch.zeros_like(tau_video_prompt),
            )
        _, _, caches = self.forward_streaming(
            branch(z_prompt),
            s_prompt,
            branch(slot),
            tau_video_prompt,
            tau_state_prompt,
            return_kv=True,
            map_id=map_id_in,
            anchor=anchor_prompt,
            action_cond=None if action_all is None else branch(action_all[:, :n_context]),
        )
        assert caches is not None
        # The prompt is usually longer than the rollout window; start the cache at capacity.
        caches = caches.trim(window)

        ones = torch.ones(b, 1, device=device)
        last = len(timesteps) - 2
        prev_raw = state[:, n_context - 1 : n_context]
        for i in range(n_context, t_total):
            if teacher_video:
                z_i = z[:, i : i + 1]
            else:
                z_i = torch.randn(b, 1, self.n_tokens, self.latent_dim, device=device)
            if teacher_state:
                s_i = s_all[:, i : i + 1]
            else:
                s_i = torch.randn(b, 1, s_all.shape[-1], device=device)
            anchor_i = None if anchor_all is None else self.state_flow.encode_anchor(prev_raw)
            if (blind_state or absent_state) and anchor_i is not None:
                anchor_i = torch.zeros_like(anchor_i)
            action_i = None if action_all is None else branch(action_all[:, i : i + 1])

            new_caches = None
            for step, (t0, t1) in enumerate(itertools.pairwise(timesteps)):
                tau_video = ones if teacher_video else t0.expand(b, 1)
                if absent_video:
                    tau_video = torch.zeros_like(ones)
                tau_state = ones if teacher_state else t0.expand(b, 1)
                if absent_state:
                    tau_state = torch.zeros_like(ones)
                return_kv = reuse_last_step and step == last
                s_in, tau_state_in, anchor_in = state_input(s_i, tau_state, anchor_i)
                pred_video, pred_state, step_caches = self.forward_streaming(
                    branch(z_i),
                    s_in,
                    branch(slot),
                    branch(tau_video),
                    tau_state_in,
                    caches=caches,
                    return_kv=return_kv,
                    map_id=map_id_in,
                    anchor=anchor_in,
                    action_cond=action_i,
                )
                if return_kv:
                    new_caches = step_caches
                if not (teacher_video or absent_video):
                    z_i = z_i + (t1 - t0) * apply_guidance(pred_video, cfg_scale if guided else 1.0)
                if not (teacher_state or absent_state):
                    s_i = s_i + (t1 - t0) * pred_state[:b]

            if teacher_state:
                raw_i = state[:, i : i + 1]
            elif absent_state:
                raw_i = prev_raw
            else:
                # A finished state frame goes back onto the manifold before anything reads it:
                # the rest of the rollout conditions on it, so an invalid state would compound.
                # The projected frame is then re-encoded, so the cache write and the next frame's
                # anchor agree with the state that was actually emitted.
                raw_i = self.state_flow.sample_to_raw(s_i, prev_raw)
                s_i = self.state_flow.encode(raw_i, prev_raw)

            if not reuse_last_step:
                tau_v = 1.0 if teacher_video or noise_level is None else 1.0 - noise_level
                tau_v = 0.0 if absent_video else tau_v
                tau_s = (
                    1.0 if teacher_state or state_noise_level is None else 1.0 - state_noise_level
                )
                # tau = 0 renoises to pure noise, which is the whole of what a blind rollout caches.
                tau_s = 0.0 if blind_state or absent_state else tau_s
                s_cache, tau_state_in, anchor_in = state_input(
                    _renoise(s_i, tau_s), torch.full((b, 1), tau_s, device=device), anchor_i
                )
                _, _, new_caches = self.forward_streaming(
                    branch(_renoise(z_i, tau_v)),
                    s_cache,
                    branch(slot),
                    torch.full((n, 1), tau_v, device=device),
                    tau_state_in,
                    caches=caches,
                    return_kv=True,
                    map_id=map_id_in,
                    anchor=anchor_in,
                    action_cond=action_i,
                )
            assert new_caches is not None
            caches = caches.append(new_caches, window)
            prev_raw = raw_i
            yield z_i, raw_i

    @torch.no_grad()
    def sample_streaming(
        self,
        slot: torch.Tensor,
        z: torch.Tensor,
        state: torch.Tensor,
        n_context: int,
        teacher_video: bool,
        teacher_state: bool,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Collect `stream` into (video latents, raw states), prompt frames included.

        The prompt's states come back as the ground truth that primed the cache, not as its
        round trip through the flow space.
        """
        frames = list(
            self.stream(slot, z, state, n_context, teacher_video, teacher_state, **kwargs)
        )
        z_out = torch.cat([z[:, :n_context], *(frame[0] for frame in frames)], dim=1)
        s_out = torch.cat([state[:, :n_context], *(frame[1] for frame in frames)], dim=1)
        return z_out, s_out


def _renoise(x: torch.Tensor, tau: float) -> torch.Tensor:
    """Take a clean value back to the noise level a cache write wants it at."""
    if tau >= 1.0:
        return x
    return tau * x + (1 - tau) * torch.randn_like(x)


@contextlib.contextmanager
def _eager_streaming(backbone: DualStreamBackbone):
    """Run the backbone's streaming forward eagerly for the duration. The trainer compiles it
    (dynamic shapes) for the metrics rollouts; inside a self-forcing training step its prompt
    length changes every batch, and a rank recompiling while the others wait at the gradient
    all-reduce trips the NCCL timeout."""
    compiled = backbone.__dict__.get("forward_streaming")
    if compiled is None:
        yield
        return
    del backbone.forward_streaming  # falls back to the class's (eager) method
    try:
        yield
    finally:
        backbone.forward_streaming = compiled


class DualStreamModel(FrozenCodecModel):
    def __init__(self, config: DualStreamConfig):
        super().__init__(config.codec_checkpoint, config.video_size)
        self.config = config
        self.backbone = DualStreamBackbone(config, **self.backbone_geometry())

    @property
    def temporal_downsampling(self) -> int:
        return self.backbone.temporal_downsampling

    def latent_rate(self, states: torch.Tensor) -> torch.Tensor:
        """Video-rate states (b, t_video, D) -> one per latent frame: the state at the first
        video frame each latent covers, the frame a stride-subsampled clip would keep."""
        td = self.temporal_downsampling
        assert states.shape[1] % td == 0, (
            f"{states.shape[1]} state frames do not fill whole latent frames of {td}"
        )
        return states[:, ::td]

    def _n_latent_frames(self, n_video_frames: int) -> int:
        td = self.temporal_downsampling
        assert n_video_frames % td == 0, (
            f"a {n_video_frames}-frame prompt does not fill whole latent frames of {td}"
        )
        return n_video_frames // td

    @property
    def frame_size(self) -> tuple[int, int]:
        """(height, width) the codec was trained at, which every frame is resized to."""
        video = self.codec.config.encoder.video
        return video.height, video.width

    @torch.no_grad()
    def resize_video(self, video: torch.Tensor) -> torch.Tensor:
        """(b, t, 3, H, W) uint8 frames at any resolution -> the codec's, bilinear + antialias.

        The same arithmetic as the loader-side `data.unified_dataset.resize_frames`, run on the
        device instead: on the CPU workers it costs ~3 ms per frame, here ~4 ms per batch.
        """
        if tuple(video.shape[-2:]) == self.frame_size:
            return video
        frames = torch.nn.functional.interpolate(
            video.flatten(0, 1).float(), self.frame_size, mode="bilinear", antialias=True
        )
        return frames.round_().clamp_(0, 255).to(torch.uint8).unflatten(0, video.shape[:2])

    def preprocess_batch(self, batch: Batch) -> Batch:
        """Bring a batch on the device to the model's conventions: video at the codec's size."""
        if batch.video is not None:
            batch.video = self.resize_video(batch.video)
        return batch

    @torch.no_grad()
    def encode_frames(self, video: torch.Tensor, max_chunk_frames: int = 32) -> torch.Tensor:
        """Encode (b, t, 3, H, W) uint8 video to normalized latents (b, t, s, c).

        Chunked along time, which is *exact* for this encoder rather than an approximation: DINO
        folds time into the batch and the bottleneck is either per-frame or a Conv3d whose
        temporal kernel equals its stride, so frames outside a chunk cannot influence it as long
        as each chunk is a whole number of stride blocks.

        Chunking is necessary, not just tidy. The aggregation stacks all seven DINO layers at
        (t, 1024, h, w), which for a 320-frame clip -- what `mode="predict_state"` conditions
        on -- is a single 4.9 GiB allocation, next to a training step's resident model and
        optimizer.
        """
        video = self.resize_video(video)
        stride = self.codec.temporal_downsampling
        per_step = max(1, max_chunk_frames // max(video.shape[0], 1))
        chunk = max(stride, (per_step // stride) * stride)
        latents = []
        for start in range(0, video.shape[1], chunk):
            _, encoder_output = self.codec.encode(
                video[:, start : start + chunk].float() / 255.0, trim_video=False
            )
            latents.append(encoder_output.z)
        return self.normalize_latents(torch.cat(latents, dim=1))

    def normalize_latents(self, z: torch.Tensor) -> torch.Tensor:
        """Raw codec latents (b, t, c, h, w) -- fresh from the encoder or precomputed -- to the
        backbone's normalized token layout (b, t, (h w), c)."""
        z = (z.float() - self.latent_mean) / self.latent_std
        return rearrange(z, "b t c h w -> b t (h w) c")

    # training.self_forcing; the trainer sets it from `run.self_forcing` (off by default).
    self_forcing: SelfForcingConfig = SelfForcingConfig()

    def forward(self, batch: Batch) -> dict[str, torch.Tensor]:
        return self.losses_with_per_frame(batch)[0]

    @torch.no_grad()
    def self_forced_history(
        self, z_1: torch.Tensor, state: torch.Tensor, batch: Batch
    ) -> tuple[torch.Tensor, torch.Tensor, ContextSplit]:
        """Self-forcing, mode `context`, on a training batch: `DualStreamBackbone
        .self_forced_history` with this model's serving sampler, rolled out in eval mode. Only
        paired samples are forced: a mixed batch's placeholder stream has nothing to roll out
        from."""
        cfg = self.self_forcing
        eligible = torch.ones(z_1.shape[0], dtype=torch.bool, device=z_1.device)
        for flag in (batch.has_video, batch.has_state):
            if flag is not None:
                eligible = eligible & flag.to(z_1.device)
        kwargs = self._stream_kwargs(cfg.sampler_steps)
        if cfg.noise_level is not None:
            kwargs["noise_level"] = cfg.noise_level
        if cfg.state_noise_level is not None:
            kwargs["state_noise_level"] = cfg.state_noise_level
        if cfg.schedule_type is not None:
            kwargs["schedule_type"] = cfg.schedule_type
        with rollout_mode(self), _eager_streaming(self.backbone):
            return self.backbone.self_forced_history(
                z_1,
                state,
                batch.slot,
                cfg,
                kwargs,
                map_id=batch.map_id,
                actions=batch.actions,
                eligible=eligible,
            )

    def losses_with_per_frame(self, batch: Batch) -> tuple[dict[str, torch.Tensor], PerFrameErrors]:
        """`forward`'s losses, plus the per-(sample, frame) errors they average over.

        A batch that carries precomputed `latents` is used as is; otherwise the video is encoded.
        """
        if batch.latents is not None:
            z_1 = self.normalize_latents(batch.latents)
        else:
            z_1 = self.encode_frames(batch.video)
        state = self.latent_rate(batch.physical_states)
        split = None
        sf = getattr(self, "self_forcing", None)
        if getattr(self, "training", False) and sf is not None and sf.enabled:
            z_1, state, split = self.self_forced_history(z_1, state, batch)
        return self.backbone.flow_matching_loss(
            z_1,
            state,
            batch.slot,
            batch.map_id,
            batch.actions,
            batch.has_video,
            batch.has_state,
            **({} if split is None else {"self_forced": split}),
        )

    def _stream_kwargs(self, n_steps: int | None, cfg_scale: float | None = None) -> dict:
        return {
            "n_steps": n_steps or self.config.n_sampling_steps,
            "schedule_type": self.config.schedule_type,
            "cfg_scale": cfg_scale if cfg_scale is not None else self.config.cfg_scale,
            "noise_level": self.config.noise_level,
            "state_noise_level": self.config.state_noise_level,
        }

    @torch.no_grad()
    def sample_rollout_streaming(
        self,
        context_video: torch.Tensor,
        states: torch.Tensor,
        slot: torch.Tensor,
        mode: str = "predict_video",
        video: torch.Tensor | None = None,
        decoder_context: int | None = 16,
        n_steps: int | None = None,
        cfg_scale: float | None = None,
        map_id: torch.Tensor | None = None,
        actions: ActionTensors | None = None,
        decode_video: bool = True,
        blind_state: bool = False,
        absent_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unroll one of the three modes; returns (decoded video, raw states). The real-time
        serving loop: denoise one frame, decode it, repeat.

        `context_video` is the prompt (b, t_ctx, 3, H, W) uint8 and `states` is raw state over
        prompt + rollout (b, t_total, D). For `mode="predict_state"` also pass the whole clip's
        video as `video`, since the rollout is conditioned on it rather than generating it.

        Each frame is decoded as it lands by re-decoding only the last `decoder_context` latents
        through the codec's causal convs and keeping the newest frame -- the interactive
        player's `decoder_context_frames` pattern, which is what makes per-frame decode
        affordable. The prompt frames are decoded once, jointly, as the codec reconstruction.

        `decoder_context=None` denoises the same way but decodes the whole sequence in one call
        at the end, which is what the video world model does, so it is the comparable path when
        a metric is read off both models' pixels. It does 1/`decoder_context` of the decode
        work, though that does not show up in a rollout's wall clock -- the denoising loop is
        what a rollout spends its time on. The per-frame path is what serving actually runs.

        `decode_video=False` skips the decode and returns an empty video: under `predict_state` the
        decoded frames are the codec's reconstruction of the input, so a caller that only wants
        the states should not pay for them. `blind_state` and `absent_state` are
        `DualStreamBackbone.stream`'s.

        Video in and out at the video rate, `states` in at the video rate, states out at the
        latent rate, one per model frame, the prompt's being the ground truth that primed the
        cache.
        """
        assert mode in MODES, f"unknown mode {mode!r}, expected one of {MODES}"
        td = self.temporal_downsampling
        t_ctx = self._n_latent_frames(context_video.shape[1])
        states = self.latent_rate(states)
        z = self.encode_frames(_teacher_video(mode, context_video, video))
        frame_iter = self.backbone.stream(
            slot,
            z,
            states,
            t_ctx,
            teacher_video=mode == "predict_state",
            teacher_state=mode == "predict_video",
            map_id=map_id,
            actions=actions,
            blind_state=blind_state,
            absent_state=absent_state,
            **self._stream_kwargs(n_steps, cfg_scale),
        )

        streamed_decode = decode_video and decoder_context is not None
        whole_decode = decode_video and decoder_context is None
        decoded = [self._decode_latents(z[:, :t_ctx])] if streamed_decode else []
        # Only the whole-sequence decode needs the latents kept; the other two paths are done
        # with each frame as it lands.
        latents = [z[:, :t_ctx]] if whole_decode else []
        raw = [states[:, :t_ctx]]
        z_recent = z[:, :t_ctx][:, -decoder_context:] if streamed_decode else None
        for _ in range(t_ctx, states.shape[1]):
            z_i, raw_i = next(frame_iter)
            raw.append(raw_i)
            if whole_decode:
                latents.append(z_i)
            if streamed_decode:
                z_recent = torch.cat([z_recent, z_i], dim=1)[:, -decoder_context:]
                decoded.append(self._decode_latents(z_recent)[:, -td:])
        raw_states = torch.cat(raw, dim=1)
        if whole_decode:
            video = self._decode_latents(torch.cat(latents, dim=1))
        elif streamed_decode:
            video = torch.cat(decoded, dim=1)
        else:
            video = z.new_zeros(0)
        return video, raw_states

    @classmethod
    def load_from_checkpoint(
        cls, checkpoint_path: str | Path, device: str | torch.device | None = None
    ) -> DualStreamModel:
        checkpoint_path = resolve_checkpoint(checkpoint_path)
        config_raw = load_architecture_config(checkpoint_path, cls.CONFIG_FILENAME)
        config_raw.pop("_target_", None)
        # Retired knobs still present in older run configs.
        for retired in (
            "n_frames",
            "n_context_frames",
            "state_fourier_freqs",
            "state_score_bins",
            "init_backbone_from",
        ):
            config_raw.pop(retired, None)
        # The flow space's buffers arrive via the state_dict, so the stats file needn't exist.
        config_raw["stats_path"] = None
        model = cls(DualStreamConfig.model_validate(config_raw))
        return load_weights(model.to(device), checkpoint_path, device)


def _teacher_video(
    mode: str, context_video: torch.Tensor, video: torch.Tensor | None
) -> torch.Tensor:
    if mode != "predict_state":
        return context_video
    assert video is not None, "mode='predict_state' conditions on the whole clip: pass `video`"
    assert video.shape[1] >= context_video.shape[1]
    return video


def _find_config(checkpoint_path: str | Path) -> Path:
    return find_config(checkpoint_path, DualStreamModel.CONFIG_FILENAME)
