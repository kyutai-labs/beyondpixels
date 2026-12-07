"""Self-forcing: fine-tuning an autoregressive world model on its own rollouts, so that what it
conditions on in training is what it conditions on when serving. One config and one window
split for every world model in the repo; each model supplies the rollout and the loss.

A model trained only on ground-truth history (teacher forcing, or diffusion forcing's noisy
ground truth) never sees the small errors its own frames carry, and at serving time those errors
compound. Self-forcing shows the model its own past during training. Two ways, by what the loss
can score:

`through` (the physical world model, `PhysicalWorldModel.forward_unrolled`): the last k frames
of a window are a rollout of the serving loop *with gradients*, and the decoded frames are
regressed onto the ground truth. Right for a low-dimensional state, where the regression target
is the quantity of interest and its mean is a valid state.

`context` (the dual-stream model and the video world model): k frames of a window's history are
replaced by the model's own rollout from the frames before them (the serving sampler, no
gradient), cached exactly as serving caches them (re-noised to the serving cache level), and
the model's usual flow-matching loss is applied to the real frames that follow. The loss stays
the generative one, so the video stream learns the distribution of the next frame given a
self-generated past instead of regressing to its blurry mean, which is what `through` would do
on pixels or latents. It is scheduled sampling for diffusion forcing: the targets after the
rollout are the recorded frames, so the model also learns to pull a drifted past back onto
the data, and short rollouts (k of a second or two) keep that correction small.

A window of T frames is split, per sample, as

    [ 0 .. p )        real prompt         clean context, not scored
    [ p .. p + k )    the model's rollout context at the serving cache level, not scored
    [ p + k .. T )    real targets        the usual per-frame noise levels, scored

with p drawn uniformly so that at least `min_prompt` frames of prompt and `min_targets` frames
of target remain. A fraction `prob` of the batch is self-forced; the rest keeps the base loss
unchanged, which anchors the fine-tune to the model it starts from.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Literal

import torch
from omegaconf import DictConfig


@dataclass(frozen=True)
class SelfForcingConfig:
    """`run.self_forcing` of any world-model training config (absent or steps 0 = off)."""

    mode: Literal["through", "context"] = "context"
    # Frames of the window that are the model's own (rollout length), at the model's frame rate.
    steps: int = 0
    # `through`: weight of the unroll loss; `context`: unused (the loss is the model's own).
    weight: float = 1.0
    # `through`: "all" backpropagates through every sampler step, "last_step" only the last.
    grad: Literal["all", "last_step"] = "all"
    # `context`: share of each batch self-forced; the rest takes the base loss.
    prob: float = 0.5
    # `context`: denoising steps of the rollout (None: the model's serving default).
    sampler_steps: int | None = None
    # `context`: prompt frames kept before the rollout, and target frames scored after it.
    min_prompt: int = 4
    min_targets: int = 4
    # `context`: the level a finished frame is re-noised to before it is cached, per stream
    # (video, then the dual-stream model's state); None takes the model's own serving setting.
    # Training holds the rollout frames at the same level, so the two agree.
    noise_level: float | None = None
    state_noise_level: float | None = None
    # `context`: the rollout's sampling schedule (None: the model's serving default).
    schedule_type: str | None = None

    @property
    def enabled(self) -> bool:
        return self.steps > 0

    @classmethod
    def from_run(cls, run: DictConfig | dict | None) -> SelfForcingConfig:
        """From `run.self_forcing` (a mapping). The physical world model's older flat keys
        (`run.unroll_steps`, `unroll_weight`, `unroll_grad`) still mean mode `through`."""
        run = dict(run or {})
        block = dict(run.get("self_forcing") or {})
        if int(block.get("steps", 0) or 0) > 0:
            return cls(**block)
        if int(run.get("unroll_steps", 0) or 0) > 0:
            return cls(
                mode="through",
                steps=int(run["unroll_steps"]),
                weight=float(run.get("unroll_weight", 1.0)),
                grad=str(run.get("unroll_grad", "all")),
            )
        return cls()


@dataclass
class ContextSplit:
    """Where each sample's rollout sits: `prompt` (b,) frames of real prompt, then `steps`
    frames of rollout, for the samples `forced` (b,) bool; the others are untouched."""

    prompt: torch.Tensor
    steps: int
    forced: torch.Tensor
    # Cache re-noise level per stream the rollout used, so the loss holds the context there.
    cache_noise: tuple[float, ...] = ()

    def context_mask(self, t: int) -> torch.Tensor:
        """(b, t) bool: the frames the model conditions on but is not scored on, i.e. the
        prompt and the rollout of a forced sample; all False for an unforced one."""
        frames = torch.arange(t, device=self.prompt.device)[None]
        return (frames < (self.prompt + self.steps)[:, None]) & self.forced[:, None]

    def rollout_mask(self, t: int) -> torch.Tensor:
        """(b, t) bool: the rollout frames alone."""
        frames = torch.arange(t, device=self.prompt.device)[None]
        inside = (frames >= self.prompt[:, None]) & (frames < (self.prompt + self.steps)[:, None])
        return inside & self.forced[:, None]


def sample_split(
    cfg: SelfForcingConfig,
    batch_size: int,
    n_frames: int,
    device: torch.device,
    eligible: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> ContextSplit:
    """Draw the batch's prompt length and which samples are self-forced. One prompt length for
    the whole batch, so the rollout runs batched; `eligible` (b,) bool restricts forcing to
    samples that can be rolled out (a mixed-modality batch's paired ones)."""
    hi = n_frames - cfg.steps - cfg.min_targets
    if hi < cfg.min_prompt:
        raise ValueError(
            f"self_forcing.steps={cfg.steps} with min_prompt={cfg.min_prompt} and "
            f"min_targets={cfg.min_targets} does not fit a {n_frames}-frame window"
        )
    p = torch.randint(cfg.min_prompt, hi + 1, (1,), device=device, generator=generator)
    prompt = p.expand(batch_size).clone()
    # A fixed number of forced samples per batch, round(prob * b), drawn among the eligible
    # ones, rather than an independent coin per sample: under DDP every rank then rolls out the
    # same number of samples, and no rank waits at the gradient all-reduce for one that drew
    # more (the rollout is serial and dominates the step).
    ok = (
        torch.ones(batch_size, dtype=torch.bool, device=device)
        if eligible is None
        else eligible.to(device)
    )
    n = min(int(cfg.prob * batch_size + 0.5), int(ok.sum()))
    score = torch.rand(batch_size, device=device, generator=generator).masked_fill(~ok, 2.0)
    forced = torch.zeros(batch_size, dtype=torch.bool, device=device)
    if n > 0:
        forced[score.argsort()[:n]] = True
    return ContextSplit(prompt=prompt, steps=cfg.steps, forced=forced)


def splice(real: torch.Tensor, rolled: torch.Tensor, split: ContextSplit) -> torch.Tensor:
    """`real` (b, t, ...) with each forced sample's rollout frames replaced by `rolled`
    (b, t, ...), which only needs to be meaningful on those frames."""
    mask = split.rollout_mask(real.shape[1])
    return torch.where(
        mask.view(*mask.shape, *([1] * (real.dim() - 2))), rolled.to(real.dtype), real
    )


def dmd_direction(
    generated: torch.Tensor, x1_real: torch.Tensor, x1_fake: torch.Tensor
) -> torch.Tensor:
    """DMD's update direction for a generated sample: the fake score's clean estimate minus
    the teacher's, divided per sample by the mean absolute error of the teacher's estimate
    against the sample (Yin et al. 2024's weighting, which keeps the step size independent of
    the noise level). The generator is regressed onto `generated - direction`."""
    dims = tuple(range(1, generated.dim()))
    weight = (
        (generated.float() - x1_real.float()).abs().mean(dim=dims, keepdim=True).clamp_min(1e-6)
    )
    return ((x1_fake.float() - x1_real.float()) / weight).to(generated.dtype)


@contextlib.contextmanager
def rollout_mode(model: torch.nn.Module):
    """The context a `context`-mode rollout runs in, inside a training step: eval mode, no
    gradients, and the step's autocast with its weight-cast cache OFF.

    The cache is the subtle part. Autocast keeps one low-precision copy of each weight per
    autocast region; a copy made under no_grad carries no autograd history, and the training
    forward that follows in the same region reuses it, so no gradient reaches those weights
    (DDP then fails on the next step: "parameters that were not used in producing loss").
    A nested region with cache_enabled=False makes the rollout cast afresh and cache nothing."""
    was_training = model.training
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enabled = (
        torch.is_autocast_enabled(device) if device == "cuda" else torch.is_autocast_enabled("cpu")
    )
    dtype = torch.get_autocast_dtype(device)
    model.eval()
    try:
        with (
            torch.no_grad(),
            torch.autocast(device, dtype=dtype, enabled=enabled, cache_enabled=False),
        ):
            yield
    finally:
        model.train(was_training)


def load_finetune_weights(model: torch.nn.Module, checkpoint) -> None:
    """Warm-start `model` from a checkpoint's weights only (`run.finetune_from`): the step
    counter, optimizer, scheduler and W&B run start fresh. Call it before the EMA and the
    optimizer exist so neither starts from the pre-fine-tune weights. strict=False, so a
    fine-tune can add parameters the source lacks (they keep their fresh initialisation)."""
    import logging

    from training.checkpoints import resolve_checkpoint

    logger = logging.getLogger(__name__)
    src = resolve_checkpoint(checkpoint)
    logger.info(f"Fine-tuning: loading model weights from {src}")
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    if missing:
        logger.info(f"Fine-tune: {len(missing)} param(s) initialised fresh (missing): {missing}")
    if unexpected:
        logger.warning(f"Fine-tune: {len(unexpected)} unexpected param(s) ignored: {unexpected}")
