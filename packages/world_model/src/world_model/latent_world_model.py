from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import torch
from einops import rearrange
from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict, model_validator
from torch import Tensor, nn

from codec.video_codec import VideoCodec
from data.actions import ActionConfig, ActionTensors
from data.batch import Batch
from ml_utils.utils import ImageConfig
from training.checkpoints import find_config, load_state, resolve_checkpoint, save_checkpoint
from training.self_forcing import (
    ContextSplit,
    SelfForcingConfig,
    rollout_mode,
    sample_split,
    splice,
)
from world_model.diffusion_transformer import DiffusionTransformer
from world_model.layers.action_encoder import ActionEncoder
from world_model.utils import build_inference_schedule

# Options of removed alternatives, with the one value the paper's models use. Saved configs, and
# the composed configs of the paper sweeps, still carry them; any other value is refused.
_RETIRED_OPTIONS: dict[str, Any] = {
    "positional_encoding": "rope",
    "spatial_positional_encoding": "rope",  # not "learned" per-cell embeddings
    "patch_size": 1,  # patchifying the latent grid
    "n_register_tokens": 0,
    "ada_attn_ln": True,  # not a plain LayerNorm before attention
    "latent_mean_std": None,  # the codec checkpoint carries them
    "dropout_action_per_player": False,  # per-key action dropout
    "psd_loss_prob": 0.0,  # PSD-M self-distillation
    "psd_weight": 0.0,
}
# Options of removed features that had no effect on the paper's models whatever their value:
# the codec's posterior mean (an RAE codec has none), the per-key dropout's subset rate.
_IGNORED_OPTIONS = ("use_codec_posterior_mean", "action_subset_drop_prob")


class LatentWorldModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actions: ActionConfig
    video: ImageConfig
    codec_checkpoint: str | None = None

    causal: bool = True
    activation_checkpointing: bool = False
    # If True, condition each denoising step on the clean latents of the previous frames
    # (adds the past_proj and bos parameters).
    use_clean_past: bool = False

    dropout_action_prob: float = 0.1
    learned_temporal_pool: bool = False

    attention_gating: bool = False
    attention_context: int | None = None
    # Condition on actions at a lower rate than they are recorded: the last action of each
    # group of actions.target_fps / actions_fps steps stands for the whole group (what a
    # controller running at actions_fps would give). None reads every step's own action.
    actions_fps: int | None = None

    n_context_frames: int = 39  # only used during inference

    hidden_dim: int = 2048
    n_head: int = 16
    n_kv_head: int | None = None
    n_layers: int = 16
    time_attention_every: int = 1

    @model_validator(mode="before")
    @classmethod
    def _drop_retired_options(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        for key, off in _RETIRED_OPTIONS.items():
            value = data.pop(key, off)
            assert value == off, f"{key}={value!r}: that feature was removed, only {off!r} loads"
        for key in _IGNORED_OPTIONS:
            data.pop(key, None)
        state_aux = data.pop("state_aux", None) or {}
        assert not state_aux.get("enabled", False), "the auxiliary state head was removed"
        return data


class WorldModelInferenceConfig(BaseModel):
    n_diffusion_steps: int = 10
    # Noise level for the kv-cache update pass; None merges that pass into the
    # last diffusion step (one fewer forward per frame, see denoise_streaming).
    noise_level: float | None = 0.2
    # Sampling-schedule shape: "linear_quadratic" (default) or "linear" (uniform).
    schedule_type: str = "linear_quadratic"


@contextlib.contextmanager
def _eager(module: nn.Module):
    """Run a module that was `compile()`d eagerly for the duration (its compiled call is set
    aside and restored). torch.compiler.disable does not reach a module compiled that way, and
    a rollout's ever-changing shapes would recompile it into the recompile limit, each graph
    keeping its own memory."""
    compiled = getattr(module, "_compiled_call_impl", None)
    module._compiled_call_impl = None
    try:
        yield
    finally:
        module._compiled_call_impl = compiled


class LatentWorldModel(nn.Module):
    def __init__(self, config: LatentWorldModelConfig) -> None:
        super().__init__()
        self.config = config

        assert config.codec_checkpoint is not None, "the world model needs a frozen codec"
        # Explicit device="cpu" so the codec doesn't leak onto cuda:0 of every DDP rank
        # before the outer .to(local_rank) places the world model.
        self.codec = VideoCodec.load_from_checkpoint(
            resolve_checkpoint(config.codec_checkpoint), device="cpu"
        )
        self.codec.requires_grad_(False)

        self.codec.config.encoder.video.height = self.config.video.height
        self.codec.config.encoder.video.width = self.config.video.width
        self.codec.eval()

        assert self.codec.info_from_checkpoint is not None
        self.latent_mean, self.latent_std = self.codec.info_from_checkpoint["latent_mean_std"]

        self.latent_dim = self.codec.latent_dim
        self.temporal_downsampling = self.codec.temporal_downsampling
        self.spatial_downsampling = self.codec.spatial_downsampling
        self.n_context_latents = config.n_context_frames // self.temporal_downsampling
        self.actions_hold = 1
        if config.actions_fps is not None:
            self.actions_hold, remainder = divmod(config.actions.target_fps, config.actions_fps)
            assert remainder == 0 and self.action_temporal_downsampling % self.actions_hold == 0, (
                f"actions at {config.actions_fps} fps do not tile the {config.actions.target_fps} "
                f"fps steps of a latent frame"
            )
        assert config.n_context_frames < config.video.timesteps, (
            f"Number of context frames ({config.n_context_frames}) must be smaller "
            f"than the total window size ({config.video.timesteps})."
        )

        self.world_model = DiffusionTransformer(
            config,
            latent_dim=self.latent_dim,
            temporal_downsampling=self.temporal_downsampling,
            spatial_downsampling=self.spatial_downsampling,
        )

        self.action_encoder = ActionEncoder(
            num_key_presses=len(config.actions.valid_keys),
            dim=config.hidden_dim,
            temporal_downsampling=self.action_temporal_downsampling,
            dropout_prob=config.dropout_action_prob,
            learned_temporal_pool=config.learned_temporal_pool,
        )
        # Learned "beginning of sequence" latent used as the past of the first frame.
        self.bos = None
        if config.use_clean_past:
            self.bos = nn.Parameter(
                0.02
                * torch.randn(
                    self.world_model.latent_height, self.world_model.latent_width, self.latent_dim
                )
            )

    @property
    def n_action_steps(self) -> int:
        n_latent_frames = self.config.video.timesteps // self.temporal_downsampling
        return (n_latent_frames - 1) * self.action_temporal_downsampling

    def forward(self, batch: Batch) -> dict[str, Tensor]:
        if batch.latents is not None:
            z = self.latents_from_batch(batch)
        else:
            self.codec.preprocess_batch(batch)
            with torch.no_grad():
                z = self.encode_frames(batch.video[:, : self.config.video.timesteps])

        off = self.action_temporal_downsampling - 1
        held = self._held(batch.actions.slice_time(off, self.n_action_steps + off))
        a = self.action_encoder(held)
        split = None
        if self.training and self.self_forcing.enabled:
            z, split = self.self_forced_history(z, held)
        return self.diffusion_loss(z, a, split)

    # training.self_forcing; the trainer sets it from `run.self_forcing` (off by default).
    self_forcing: SelfForcingConfig = SelfForcingConfig()

    # Eager: the rollout's single-frame calls against a growing cache change shape every frame,
    # which a compiled world model would recompile for until it hit the recompile limit. The
    # training forward keeps its compiled graph.
    @torch.compiler.disable
    @torch.no_grad()
    def self_forced_history(self, z: Tensor, held: ActionTensors) -> tuple[Tensor, ContextSplit]:
        """Self-forcing, mode `context` (training.self_forcing): replace `steps` latent frames
        of the history of a share of the batch with the model's own rollout from the frames
        before them, by the serving sampler (`denoise_streaming`, kv-cached, each finished
        frame re-noised to the cache level) in eval mode, without gradients. The actions are
        re-encoded in eval mode, as a rollout reads them (no key dropout)."""
        cfg = self.self_forcing
        assert cfg.mode == "context", (
            f"the video world model self-forces in mode context, not {cfg.mode}"
        )
        assert not self.config.use_clean_past, "self-forcing does not handle the clean-past input"
        b, t = z.shape[:2]
        # The trainer fills the sampler settings from the eval config's inference block, the
        # ones every rollout of this model is scored with (train_world_model.py).
        assert cfg.noise_level is not None and cfg.sampler_steps and cfg.schedule_type, (
            "the video world model's self-forcing needs noise_level, sampler_steps and "
            "schedule_type (the serving sampler); the trainer fills them from eval.world_model_metrics"
        )
        noise = float(cfg.noise_level)
        split = sample_split(cfg, b, t, z.device)
        split.cache_noise = (noise,)
        if not split.forced.any():
            return z, split
        p, k = int(split.prompt[0]), cfg.steps
        # Only the forced samples are rolled out, one at a time: the rollout's growing kv cache
        # (every layer's keys and values, re-allocated as each frame is appended) costs ~3 GB a
        # sample for the 1.2B model, on top of a training step that already fills the GPU.
        z_roll = torch.zeros_like(z)
        with rollout_mode(self), _eager(self.world_model):
            a_all = self.action_encoder(held)
            for i in split.forced.nonzero().squeeze(1).tolist():
                z_roll[i : i + 1, p : p + k] = self._rollout_frames(
                    z[i : i + 1, :p], a_all[i : i + 1], k, cfg, noise
                ).to(z.dtype)
        if z.is_cuda:
            # Hand the freed cache blocks back before the training forward, the step's peak.
            torch.cuda.empty_cache()
        return splice(z, z_roll, split), split

    def _held(self, actions: ActionTensors) -> ActionTensors:
        """Actions cut to whole latent frames, at `actions_fps`."""
        return actions.hold_time(self.actions_hold)

    def _rollout_frames(
        self, prompt: Tensor, a: Tensor, k: int, cfg: SelfForcingConfig, noise: float
    ) -> Tensor:
        """`k` latent frames generated after `prompt` (b, p, h, w, c) by the serving sampler,
        the kv cache growing from the prompt (slide=False); `a` the encoded actions of the
        whole window. Returns (b, k, h, w, c)."""
        p = prompt.shape[1]
        window = torch.cat([prompt, torch.randn_like(prompt[:, -1:])], dim=1)
        caches, rolled = None, []
        for j in range(k):
            window, caches = self.denoise_streaming(
                window,
                a[:, : p + j + 1] if caches is None else a[:, p + j - 1 : p + j + 1],
                streaming_kv_caches=caches,
                n_diffusion_steps=cfg.sampler_steps,
                noise_level=noise,
                schedule_type=cfg.schedule_type,
                slide=False,
            )
            rolled.append(window[:, -1:].clone())
            window = torch.cat([window[:, -1:], torch.randn_like(window[:, -1:])], dim=1)
        return torch.cat(rolled, dim=1)

    def diffusion_loss(
        self, z: Tensor, a: Tensor, self_forced: ContextSplit | None = None
    ) -> dict[str, Tensor]:
        """Flow matching on the whole window, each frame at its own noise level. Under
        `self_forced` the forced samples' frames up to the end of their rollout are context:
        held at the cache level the rollout used (tau = 1 - noise_level) and not scored."""
        shifted_z = None
        if self.config.use_clean_past:
            assert self.bos is not None
            shifted_z = torch.cat(
                [self.bos[None, None].repeat(z.shape[0], 1, 1, 1, 1), z[:, :-1]], dim=1
            )

        # Flow matching on the full batch, each frame at its own noise level
        context = None
        if self_forced is None:
            z_t, v, tau = self.prepare_training_inputs(z)
        else:
            context = self_forced.context_mask(z.shape[1])
            z_0 = torch.randn_like(z)
            v = z - z_0
            tau = self.sample_training_tau(z)
            held_tau = torch.full_like(tau, 1.0 - self_forced.cache_noise[0])
            tau = torch.where(context[:, :, None, None, None], held_tau, tau)
            z_t = tau * z + (1 - tau) * z_0
        pred_v = self.world_model(z_t, a, tau, clean_past=shifted_z)
        if context is None:
            loss_diffusion = torch.nn.functional.mse_loss(pred_v.float(), v.float())
            return {"loss_total": loss_diffusion, "loss_diffusion": loss_diffusion}
        per_frame = ((pred_v.float() - v.float()) ** 2).flatten(2).mean(-1)  # (b, t)
        scored = (~context).float()
        loss_diffusion = (per_frame * scored).sum() / scored.sum().clamp_min(1.0)
        losses = {"loss_total": loss_diffusion, "loss_diffusion": loss_diffusion.detach()}
        with torch.no_grad():
            f = self_forced.forced
            losses["frac_self_forced"] = f.float().mean()
            target = scored * f[:, None].float()
            losses["loss_diffusion_self_forced"] = (
                per_frame * target
            ).sum() / target.sum().clamp_min(1.0)
        return losses

    def latents_from_batch(self, batch: Batch) -> Tensor:
        """The clip's stored codec latents (scripts/precompute_renderer_latents.py), cut to
        the training window and laid out like `encode_video`'s output."""
        z = batch.latents[:, : self.config.video.timesteps // self.temporal_downsampling]
        return rearrange(self.normalize_tokens(z), "b t c h w -> b t h w c")

    def encode_frames(self, video: Tensor) -> Tensor:
        """Preprocessed video, (b, t, 3, H, W) in [0, 1], to normalized tokens (b, t, h, w, c)."""
        _, encoder_output = self.codec.encode(video, trim_video=False)
        return rearrange(self.normalize_tokens(encoder_output.z), "b t c h w -> b t h w c")

    def prepare_training_inputs(self, z_1: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        z_0 = torch.randn_like(z_1)
        v = z_1 - z_0

        # Sample number of context frames
        tau = self.sample_training_tau(z_1)
        z_t = tau * z_1 + (1 - tau) * z_0

        return z_t, v, tau

    def sample_training_tau(self, z_1: Tensor) -> Tensor:
        batch_size, n_latents = z_1.shape[:2]
        device = z_1.device
        tau = torch.rand(batch_size, n_latents, device=device)

        return rearrange(tau, "b t -> b t 1 1 1")

    def denoise_streaming(
        self,
        z_t: Tensor,
        a: Tensor,
        streaming_kv_caches=None,
        n_diffusion_steps=10,
        noise_level: float | None = 0.2,
        schedule_type: str = "linear_quadratic",
        slide: bool = True,
    ):
        """
        Parameters
            z_t: (b t h w c) with last latent being complete gaussian noise
            a: (b t c)
            streaming_kv_caches: List of kv cache
            noise_level: Noise level at which the finished frame is stored in the
                kv cache (an extra forward pass re-noises it to tau=1-noise_level).
                None skips that extra pass and caches the frame as seen by the
                final diffusion step instead (input at tau=timesteps[-2]).
            slide: drop the cache's oldest frame as the new one is appended (serving, with
                a full window); False appends only, so a rollout that starts inside a
                training window keeps its whole prompt (self-forcing).

        Returns
            (z_t, streaming_kv_caches)
        """
        batch_size, n_latents = z_t.shape[:2]
        n_context_latents = n_latents - 1
        device = z_t.device
        timesteps = build_inference_schedule(n_diffusion_steps, device, schedule_type)
        delta_ts = timesteps[1:] - timesteps[:-1]

        # Initialise streaming_kv_caches
        if (n_context_latents > 0) and streaming_kv_caches is None:
            context_clean_past = None
            if self.config.use_clean_past:
                assert self.bos is not None
                context_clean_past = torch.cat(
                    [self.bos.repeat(batch_size, 1, 1, 1, 1), z_t[:, :-2]], dim=1
                )
            context_tau = torch.ones(
                (batch_size, n_context_latents, 1, 1, 1), device=device, dtype=z_t.dtype
            )
            z_t_prefix = z_t[:, :-1]

            _, streaming_kv_caches = self.world_model(
                z_t_prefix,
                a[:, :-1],
                context_tau,
                return_kv=True,
                clean_past=context_clean_past,
            )

        # The past frame is always a clean (un-noised) latent.
        clean_past = z_t[:, -2:-1] if self.config.use_clean_past else None

        last_kv_cache = None
        for step_idx, (timestep, delta_t) in enumerate(zip(timesteps[:-1], delta_ts)):
            tau = timestep * torch.ones((batch_size, 1, 1, 1, 1), device=device, dtype=z_t.dtype)
            # With noise_level=None, reuse the final step's forward to also produce
            # the kv cache instead of running a dedicated call after the loop.
            return_kv = noise_level is None and step_idx == len(delta_ts) - 1

            pred_v = self.world_model(
                z_t[:, -1:],
                a[:, -1:],
                tau,
                kv_caches=streaming_kv_caches,
                return_kv=return_kv,
                clean_past=clean_past,
            )
            if return_kv:
                pred_v, last_kv_cache = pred_v

            z_t[:, -1:] += delta_t * pred_v

        if noise_level is not None:
            # update streaming kv cache
            # add noise on last frame
            current_tau = (1 - noise_level) * torch.ones(
                (batch_size, 1, 1, 1, 1), device=device, dtype=z_t.dtype
            )
            current_z_t = current_tau * z_t[:, -1:] + (1 - current_tau) * torch.randn_like(
                z_t[:, -1:]
            )
            current_z_t = current_z_t.to(dtype=z_t.dtype)
            _, last_kv_cache = self.world_model(
                current_z_t,
                a[:, -1:],
                current_tau,
                kv_caches=streaming_kv_caches,
                return_kv=True,
                clean_past=clean_past,
            )

        # Slide the cached window: drop its oldest frame (unless growing), append the new one.
        drop = 1 if slide else 0
        for i in range(len(streaming_kv_caches)):
            if streaming_kv_caches[i] is not None:
                k_ctx, v_ctx = streaming_kv_caches[i]
                new_k, new_v = last_kv_cache[i]
                streaming_kv_caches[i] = (
                    torch.cat([k_ctx[:, drop:], new_k], dim=1).clone(),
                    torch.cat([v_ctx[:, drop:], new_v], dim=1).clone(),
                )

        return z_t, streaming_kv_caches

    def _window_actions(self, actions: ActionTensors, start: int, window_size: int) -> Tensor:
        """The encoded actions driving the latent window `[start, start + window_size)`."""
        off = self.action_temporal_downsampling - 1
        action_start = start * self.action_temporal_downsampling + off
        action_end = (start + window_size - 1) * self.action_temporal_downsampling + off
        return self.action_encoder(
            self._held(actions.slice_time(action_start, action_end))
        ).clone()  # clone because of torch.compile

    @torch.no_grad()
    def sample_rollout_streaming(
        self,
        batch: Batch,
        n_context_frames: int,
        decoder_context: int,
        inference: WorldModelInferenceConfig,
    ) -> Tensor:
        """The renderer's serving loop (neural_renderer.metrics) on this model: the clip's
        first `n_context_frames` as the prompt, then one latent frame at a time from the
        clip's actions, each decoded through the last `decoder_context` latents. The prompt's
        last `n_context_latents` seed the window, as many as the renderer's kv-cache keeps.
        `batch.video` is the loader's uint8 frames at the codec's size, left untouched since
        the caller scores against it. Returns (b, t, 3, H, W) in [0, 1] at the video rate,
        the prompt's codec reconstruction first."""
        td = self.temporal_downsampling
        t_prompt, t_total = n_context_frames // td, batch.video.shape[1] // td
        assert self.n_context_latents <= t_prompt, "the prompt must fill the model's context"
        z_prompt = self.encode_frames(batch.video[:, :n_context_frames].float() / 255.0)
        z_t = torch.randn(
            (z_prompt.shape[0], t_total, *z_prompt.shape[2:]),
            dtype=z_prompt.dtype,
            device=z_prompt.device,
        )
        z_t[:, :t_prompt] = z_prompt
        window_size = self.n_context_latents + 1

        def decode(z: Tensor) -> Tensor:
            return self.decode_to_video(z).clamp(0, 1)

        frames = [decode(z_prompt)]
        z_recent = z_prompt[:, -decoder_context:]
        streaming_kv_caches = None
        for start in range(t_prompt - self.n_context_latents, t_total - window_size + 1):
            z_t[:, start : start + window_size], streaming_kv_caches = self.denoise_streaming(
                z_t[:, start : start + window_size],
                self._window_actions(batch.actions, start, window_size),
                streaming_kv_caches=streaming_kv_caches,
                n_diffusion_steps=inference.n_diffusion_steps,
                noise_level=inference.noise_level,
                schedule_type=inference.schedule_type,
            )
            z_new = z_t[:, start + window_size - 1 : start + window_size]
            z_recent = torch.cat([z_recent, z_new], dim=1)[:, -decoder_context:]
            frames.append(decode(z_recent)[:, -td:])
        return torch.cat(frames, dim=1)

    def normalize_tokens(self, z: Tensor) -> Tensor:
        return (z - self.latent_mean) / self.latent_std

    def unnormalize_tokens(self, z: Tensor) -> Tensor:
        return self.latent_std * z + self.latent_mean

    def decode_to_video(self, z: Tensor) -> Tensor:
        """Normalized tokens (b, t, h, w, c) to video in [0, 1] (unclamped)."""
        z = self.unnormalize_tokens(rearrange(z, "b t h w c -> b t c h w"))
        return self.codec.decode(z) * 0.5 + 0.5

    def train(self, mode: bool = True):
        super().train(mode)
        self.codec.eval()

        return self

    CONFIG_FILENAME = "world_model_config.yaml"

    def save_checkpoint(self, checkpoint_path: str | Path, extra_data: dict | None = None) -> None:
        save_checkpoint(self, checkpoint_path, self.CONFIG_FILENAME, extra_data)

    @classmethod
    def load_from_checkpoint(
        cls, checkpoint_path: str | Path, device: str | torch.device | None = None
    ) -> LatentWorldModel:
        checkpoint_path = resolve_checkpoint(checkpoint_path)
        config_path = find_config(checkpoint_path, cls.CONFIG_FILENAME)
        config_raw = OmegaConf.to_container(
            OmegaConf.load(config_path).model.architecture.config, resolve=True
        )
        assert isinstance(config_raw, dict)
        # hydra's instantiation targets, on the config and on its video block
        for section in (config_raw, config_raw.get("video", {})):
            section.pop("_target_", None)
        model = cls(LatentWorldModelConfig.model_validate(config_raw))
        model.to(device)

        checkpoint = torch.load(checkpoint_path, map_location=device)
        load_state(model, checkpoint["state_dict"])
        return model

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def action_temporal_downsampling(self):
        """Actions per LATENT frame. Used by action_encoder and n_action_steps."""
        return self.config.actions.target_fps * self.temporal_downsampling // self.config.video.fps
