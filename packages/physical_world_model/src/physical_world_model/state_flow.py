"""The whitened space physical states are modeled in, and the head that writes them back out.

`StateFlowSpace` decides *what* the noise is added to. Flow matching wants every modeled
dimension to carry comparable signal against a unit-variance noise, which `bounded`
normalization does not deliver: it maps each column's observed min/max onto [-1, 1], and the
median column then uses only ~0.68 of that box while 18 of 121 use under a quarter (see
an internal notebook). A dimension whose signal is 0.05 wide is
invisible under unit noise for nearly the whole trajectory. So `std` z-scores the continuous
columns instead -- the same thing the video codec's `latent_std` does for latents -- and clips to
`clip` sigma, which is what keeps `std`'s heavy tails (jump/dodge timers reach 75 sigma) from
blowing up. Flags are not z-scored: a flag that is 0 in 99.99% of frames has a tiny sigma, and
dividing by it would send the rare 1s to enormous values. They are mapped {0, 1} -> {-1, +1}
instead, which already sits at the right scale.

The same space can be *relative*: the flow variable is then the frame-to-frame delta under the
delta statistics, encoded exactly as `PhysicalWorldModel` with `flow_target=delta` does -- every
column z-scored, flags included, and no sigma clip. A delta is not a state until something is
added to it, so a relative space also emits an anchor -- the previous frame's state under the
absolute statistics, likewise the world model's plain z-score of its clean past -- that the
state tokens carry as clean conditioning beside the noised delta. Without it the model would only ever see how fast things move and never where
they are, and rendering needs where.

Whether the anchor is emitted is its own switch (`anchored`), not a consequence of the flow
variable, so an absolute space can carry one too. At rollout every frame but the first has a
clean previous state to condition on, and an absolute stream that never saw one in training is
being asked something off-distribution; the anchor closes that gap.

Both pieces are shared: the dual-stream renderer generates states as a second stream, and the
world model predicts them from its video features as an auxiliary loss. Neither the space nor the
output head knows which of the two it is serving.
"""

from __future__ import annotations

import logging

import torch
from torch import nn

from data.physical_states import PhysicalStateSpec
from physical_world_model.model import (
    StateNormalizer,
    arena_position_groups,
    family_columns,
    project_to_arena,
    split_entities,
)

logger = logging.getLogger(__name__)

MIN_RANGE = 1e-6  # half-range guard for near-constant dims under `bounded`


class StateFlowSpace(nn.Module):
    """Maps raw physical states to the whitened space the flow matching happens in, and back.

    Wraps a `StateNormalizer` in `std` mode -- center = mean, scale = std, which is the
    whitening flow matching wants -- and adds the three things a *target* space needs that an
    input space does not: a sigma clip, a mask over the columns worth predicting, and a
    projection of a sampled state back onto the manifold real states live on.

    `target_mask` drops columns whose statistics say they never vary (`cars.*.team` is constant
    by construction -- `order_cars` sorts by it, so the slot index already carries it -- along
    with `is_demolished` and `max_dodge_time` on this dataset). Predicting them is a degenerate
    target; at decode time their recorded constant is written back in, so the emitted state is
    still a full state vector.

    With `relative`, the flow variable is the frame-to-frame delta under the delta statistics and
    every method that crosses between raw and flow space takes the previous raw frame to difference
    against or add back to. `encode_anchor` then gives the absolute view of that previous frame,
    which the state tokens carry alongside the delta. Both follow the physical world model's
    convention rather than the absolute space's: flags are z-scored like every other column and
    nothing is clipped, so a kickoff or goal-reset teleport stays a (very large) step instead of
    being truncated. A mispredicted step is still a permanent offset in absolute space rather
    than one bad frame.

    `anchored` is independent of `relative`: it says whether the anchor is emitted, never what
    the flow variable is. A relative space wants it -- nothing else says where its step starts --
    and an absolute one can have it, but neither implies the other, and unanchored relative is a
    legal (if not very useful) corner rather than a special case the code has to rule out.
    """

    center: torch.Tensor
    scale: torch.Tensor
    anchor_center: torch.Tensor
    anchor_scale: torch.Tensor
    constant_raw: torch.Tensor
    flag_mask: torch.Tensor
    target_mask: torch.Tensor

    def __init__(
        self,
        spec: PhysicalStateSpec,
        stats_path: str | None,
        normalization: str = "std",
        clip: float = 4.0,
        relative: bool = False,
        anchored: bool = False,
    ):
        super().__init__()
        self.spec = spec
        self.clip = clip
        self.relative = relative
        self.anchored = anchored
        self.dim = spec.dim
        self.quat_groups = spec.quaternion_index_groups()
        # What a projected state renormalises: the quaternions (RL), or any unit-vector field.
        self.unit_groups = spec.unit_vector_index_groups()
        names = spec.field_names

        self.normalizer = StateNormalizer(self.dim)
        flag_indices = spec.flag_indices()
        if stats_path is not None:
            self.normalizer.load_stats(stats_path, names, [] if relative else flag_indices)
            if normalization == "bounded":
                self._rescale_to_bounds(flag_indices)
        else:
            logger.warning("No stats_path: the state flow space is the identity")

        flag_mask = torch.zeros(self.dim, dtype=torch.bool)
        flag_mask[flag_indices] = True
        self.register_buffer("flag_mask", flag_mask, persistent=False)

        # These buffers are persistent: they are derived from the stats file, and a checkpoint has
        # to carry them the way `StateNormalizer`'s buffers do, or a model reloaded with
        # stats_path=None would silently run with an identity flow space.
        if relative:
            center = self.normalizer.center_delta.clone()
            scale = self.normalizer.scale_delta.clone()
        else:
            # load_stats leaves flags unnormalized in {0, 1}; the flow space wants {-1, +1}.
            center = self.normalizer.center_abs.clone()
            scale = self.normalizer.scale_abs.clone()
            center[flag_mask] = 0.5
            scale[flag_mask] = 0.5
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)

        if self.anchored:
            # The anchor is an absolute state whatever the flow variable is, so it keeps the
            # absolute convention -- which under `absolute` makes it the same map as `encode`.
            anchor_center = self.normalizer.center_abs.clone()
            anchor_scale = self.normalizer.scale_abs.clone()
            if not relative:
                anchor_center[flag_mask] = 0.5
                anchor_scale[flag_mask] = 0.5
            self.register_buffer("anchor_center", anchor_center)
            self.register_buffer("anchor_scale", anchor_scale)

        # A column the stats call constant is a degenerate flow target: keep its value, drop
        # it from the loss. Flags are exempt -- a flag that is constant in the stats is still
        # a flag, and snapping it costs nothing.
        constant = (self.normalizer.max_abs - self.normalizer.min_abs).abs() <= 0
        self.register_buffer("target_mask", ~constant)
        self.register_buffer("constant_raw", self.normalizer.min_abs.clone())
        if stats_path is not None:
            dropped = [names[i] for i in constant.nonzero().flatten().tolist()]
            logger.info(
                f"State flow space: {int(self.target_mask.sum())}/{self.dim} predicted columns, "
                f"{len(dropped)} constant and held fixed"
                + (
                    f" ({', '.join(dropped[:6])}{', ...' if len(dropped) > 6 else ''})"
                    if dropped
                    else ""
                )
            )

        rocket_league = spec.schema.is_rocket_league
        # The goal-mouth wall clamp is Rocket League's; another schema clamps to the stats only.
        self.position_groups = arena_position_groups(names) if rocket_league else []
        # The per-family breakdown of the state losses, so a regression points at the physics
        # that broke rather than at one scalar.
        self.family_columns = family_columns(names, None if rocket_league else spec.schema)

    def _rescale_to_bounds(self, flag_indices: list[int]) -> None:
        """Center and scale from the observed min/max instead of mean/std, so every column
        lands in [-1, 1]; flags stay unnormalized, as `load_stats` leaves them."""
        for prefix in ("abs", "delta"):
            low = getattr(self.normalizer, f"min_{prefix}")
            high = getattr(self.normalizer, f"max_{prefix}")
            center = (low + high) / 2
            scale = ((high - low) / 2).clamp_min(MIN_RANGE)
            center[flag_indices] = 0.0
            scale[flag_indices] = 1.0
            getattr(self.normalizer, f"center_{prefix}").copy_(center)
            getattr(self.normalizer, f"scale_{prefix}").copy_(scale)

    def encode_clip(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Raw states (b, t, D) -> (flow-space targets, absolute anchors or None if unanchored).

        Frame 0 is differenced against itself, so a relative clip opens on a zero delta: there is
        no previous frame to step from, and a constant is the one target a head cannot learn to
        tell apart from a real one. `flow_matching_loss` drops it from the loss for that reason.

        An anchored absolute clip opens on the *masked* anchor instead. Frame 0 anchoring on
        itself is harmless when the target is a step -- the step is zero and unscored -- but the
        absolute target is that same frame, so a self-anchor would hand the head its answer.
        """
        prev = torch.cat([raw[:, :1], raw[:, :-1]], dim=1)
        z = self.encode(raw, prev)
        if not self.anchored:
            return z, None
        anchor = self.encode_anchor(prev)
        if not self.relative:
            anchor = torch.cat([torch.zeros_like(anchor[:, :1]), anchor[:, 1:]], dim=1)
        return z, anchor

    def encode(self, raw: torch.Tensor, prev_raw: torch.Tensor | None = None) -> torch.Tensor:
        """Raw states (..., D) -> the whitened space flow matching runs in.

        Relative: the step from `prev_raw` to `raw`, whitened by the delta statistics.
        """
        raw = torch.nan_to_num(raw)
        if self.relative:
            assert prev_raw is not None, "a relative flow space encodes a step from prev_raw"
            raw = raw - torch.nan_to_num(prev_raw)
        return self._clip((raw - self.center) / self.scale)

    def encode_anchor(self, prev_raw: torch.Tensor) -> torch.Tensor:
        """Previous raw states -> the absolute space the state tokens are anchored in."""
        assert self.anchored, "this flow space has no anchor"
        return self._clip((torch.nan_to_num(prev_raw) - self.anchor_center) / self.anchor_scale)

    def _clip(self, z: torch.Tensor) -> torch.Tensor:
        """The sigma clip, which a relative space does not apply."""
        return z if self.relative else z.clamp(-self.clip, self.clip)

    def decode(self, z: torch.Tensor, prev_raw: torch.Tensor | None = None) -> torch.Tensor:
        """Whitened states -> raw units, with the held-constant columns written back in.

        Always fp32, for the relative branch's sake: under bf16, prev + delta rounds the slow
        dimensions' per-frame ticks away entirely.
        """
        raw = z.float() * self.scale + self.center
        if self.relative:
            assert prev_raw is not None, "a relative flow space decodes a step onto prev_raw"
            raw = raw + prev_raw.float()
        return torch.where(self.target_mask, raw, self.constant_raw)

    def sample_to_raw(self, z: torch.Tensor, prev_raw: torch.Tensor | None = None) -> torch.Tensor:
        """The rollout path: a sampled whitened state -> a valid raw state, projected onto the
        manifold real states live on (`project_to_arena`, the transition model's guards).

        Applied once per finished frame, never mid-trajectory: an intermediate z_t is not a
        state and has no manifold to be projected onto.
        """
        return self.project(self.decode(z, prev_raw))

    def project(self, raw: torch.Tensor) -> torch.Tensor:
        return project_to_arena(
            raw, self.normalizer, self.flag_mask, self.unit_groups, self.position_groups
        )


class StateHead(nn.Module):
    """Per-entity heads back to the flat state vector, mirroring `StateTokenizer`'s encoders.

    One head per environment group (their widths differ), one shared across the car slots --
    the slots are canonically ordered, so slot identity belongs in the token, not in separate
    output weights. Zero-initialized, so the stream predicts a zero velocity field at init.
    """

    def __init__(self, dim: int, spec: PhysicalStateSpec, n_players: int):
        super().__init__()
        env, cars = split_entities(spec.entity_index_groups(), n_players, spec.schema.player_group)

        self.state_dim = spec.dim
        self.n_env = len(env)
        self.n_cars = len(cars)
        self.env_widths = [len(cols) for _, cols in env]
        self.register_buffer(
            "env_columns",
            torch.tensor([i for _, cols in env for i in cols], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "car_columns", torch.tensor(cars, dtype=torch.long).reshape(-1), persistent=False
        )
        self.env_heads = nn.ModuleList(nn.Linear(dim, width) for width in self.env_widths)
        self.car_head = nn.Linear(dim, len(cars[0]))

        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.final_modulation = nn.Linear(dim, 2 * dim)

    def zero_init(self) -> None:
        for head in (*self.env_heads, self.car_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.init.zeros_(self.final_modulation.weight)
        nn.init.zeros_(self.final_modulation.bias)

    def forward(self, s: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # s: (b, t, e, c) -> (b, t, state_dim), scattered back into the flat column layout.
        gamma, beta = self.final_modulation(cond).chunk(2, dim=-1)
        s = (1 + gamma) * self.final_norm(s) + beta
        parts = [head(s[:, :, i]) for i, head in enumerate(self.env_heads)]
        env = torch.cat(parts, dim=-1)
        # Sliced to n_cars rather than to the end: the tokenizer appends a map token after the
        # cars when `maps` is configured, and the arena is conditioning, not a predicted entity.
        cars = self.car_head(s[:, :, self.n_env : self.n_env + self.n_cars]).flatten(-2)

        out = torch.zeros(*s.shape[:2], self.state_dim, dtype=env.dtype, device=env.device)
        return out.index_copy(-1, self.env_columns, env).index_copy(-1, self.car_columns, cars)
