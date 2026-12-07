"""Price a generated frame on the paper's stacks: latency at batch 1, cost per player as the
batch grows to the memory wall, memory, weights, eager against torch.compile (Sec 4.1,
Figure 3 right, Figure 4, and the latency study of sweeps/paper/latency.py).

The full per-frame serving pipeline of each stack, one latent frame (two video frames at 20
fps, 0.1 s of play) per step:

    pwm    the transition model alone: one 10 fps step (10-step flow sampler, finalization,
           cache append) - the "one step takes X ms with torch.compile" number
    scwm   transition step + renderer streaming step (its flow sampler over the latent frame,
           cache append) + codec decode of the newest frames, re-decoding the last
           --decoder-context latents as the paper's eval and the interactive player do
    vwm    video world model step (denoise_streaming) + the same codec decode
    dswm   dual-stream step: the next frame of DualStreamBackbone.stream in the joint mode
           Table 1 scores (state and video denoised together over the sampler, then the cache
           write at the eval's re-noise levels, video 0 / state 0.3) + the same codec decode

The inputs are synthetic (random states, latents and encoded actions): what a frame costs does
not depend on its content, and it lets the ladders be priced without trained weights.

TIMING. Every step is measured at steady state, the cache already holding its full window
(the prompt consumed): the cost a player pays forever after. Each component is timed between
CUDA events recorded around it, with no synchronisation inside the step; `total` is the host
wall clock of the whole step up to a synchronize after it, so launch overhead shows against
`gpu_total` (first event to last). Cache appends inside a component are timed as laps of it
(`transition_cache_append`, `renderer_cache_append`, `world_model_cache_append`). Every row
keeps the per-step samples and their mean, std, p50, p90, p99, min and max. Before the timed
steps, a first build of the batch runs one step (`first_step_ms`: compilation and autotuning
when compiled), then a fresh build is timed from a cold context to its first generated frame
(`prefill_ms`: prompt pass + first step + decode), then --warmup untimed steps.

MEMORY, per row: `resident_gb` allocated before the build (the weights), `cache_gb` held
across steps after it (kv caches and rolling windows, at full context), `peak_gb` /
`peak_reserved_gb` over the prefill and the steps, `workspace_gb` = peak - resident - cache
(activations and workspace). `weights` gives parameter counts and bytes at the stored dtype
(the steps run under bf16 autocast).

Models come from checkpoints, or are randomly initialised at a given width (--pwm-widths,
--vwm-widths: the transition recipe of sweeps/paper/t2_transition.py, or a reference VWM
checkpoint's config with hidden_dim overridden); `weights_source` says which. The renderer
always comes from its checkpoint's config (weights loaded unless --random-init). The renderer
and VWM build their codec from the config's codec_checkpoint; --codec-checkpoint points it
elsewhere. The DSWM loads whole from its checkpoint.

BATCH. One row is one player (one camera) for scwm, vwm and dswm; the transition model carries
a whole 4-player match per row, so scwm runs ceil(players / 4) transition rows for `players`
renderer rows, and the pwm stack's rows are matches (4 players each). The batch doubles from
1 until CUDA raises OOM, peak allocation passes --oom-fraction of the card, or --max-batch.

COMPILE MODES (--compile-modes). `eager` and `compile` are the paper's two columns. Two more
price the output-preserving rollout speedups of the transition model (pwm and scwm stacks only):

    eager_legacy  eager, with the denoise steps re-rotating the whole cached window on every
                  trunk call (rollout_frozen_context=False): the step as it was before the
                  FrozenContext change; `eager` against it is that change's gain, bit-identical
    graphs        the steady-state denoise step through torch.compile(mode="reduce-overhead")
                  (CUDA graphs over fixed-address context buffers: rollout_states(compile_mode=
                  "reduce-overhead")), finalization and cache append eager; the renderer and
                  codec compiled as under `compile`. Equal to eager up to Inductor's float
                  tolerance (test_rollout_speed.py)

A compiled item is checked once against an eager load of the same models on the same input
(batch 1, three steps): `equivalence` holds each component's max abs difference.

--sampler-steps adds transition-model items (pwm stack) at those flow-sampler step counts
(the model's own, 10, is the plain item), named `..._s<n>`.

DECODE MODES (--decode-modes, scwm only). `window` re-decodes the last --decoder-context
latents per frame (the paper's eval and the player); `kv_cache` decodes each latent once
through the decoder's sliding temporal kv-cache (sample_rollout_streaming(decoder_kv_cache=
True), the renderer eval's metrics.decoder_kv_cache). NOT output-identical: a cached frame's
keys carry their own past, so the receptive field compounds over layers - price it, do not
swap it into the paper's numbers.

Embarrassingly parallel: under torchrun every rank takes every WORLD_SIZE-th (stack, model,
compile) item, writes <output-dir>/bench_<item>.json with an `env` record (GPU, driver, torch,
CUDA, host, compile settings), and no collective is ever called (the batch search leaves the
allocator holding most of the card). --active-ranks N leaves only the first N ranks working,
so an item can be measured alone on its node.

    torchrun --nproc_per_node=8 scripts/bench/bench_efficiency.py --output-dir out \\
        --pwm-widths 256 384 512 704 1024 1472 --renderer-checkpoint <ckpt> \\
        --vwm-checkpoint <ckpt> --vwm-widths 512 704 1024 1472 2048
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import socket
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
from omegaconf import OmegaConf

from physical_world_model.model import PhysicalWorldModel, PhysicalWorldModelConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("bench_efficiency")

# The Table 1 transition recipe (sweeps/paper/t2_transition.py, arm tf_delta); only the
# width moves along the ladder, with 8 heads over 4 kv heads at every width.
TRANSITION_RECIPE = {
    "n_head": 8,
    "n_kv_heads": 4,
    "n_layers": 10,
    "fps": 10,
    "clip_length": 40,
    "context_length": 39,
    "ego_actions_only": True,
    "teacher_forced": True,
    "flow_target": "delta",
    "tau_sampling": "uniform",
}
N_PLAYERS = 4
GB = 2**30
SEED = 1234
# The cache re-noise levels (video, state) of the paper's DSWM eval (t1_dswm_eval.py, App. I).
DSWM_NOISE = (0.0, 0.3)

Step = Callable[[], object]  # one component of a serving step; returns what it produced


# --- timing ------------------------------------------------------------------------------

# Laps recorded inside a step (a cache append within a component): (name, start, end) marks.
LAPS: list[tuple[str, object, object]] = []


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def mark(device: torch.device):
    """A point on the device's timeline: a recorded CUDA event, or the host clock on CPU."""
    if device.type != "cuda":
        return time.perf_counter()
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def elapsed_ms(start, end) -> float:
    return (end - start) * 1000 if isinstance(start, float) else start.elapsed_time(end)


@contextmanager
def lap(name: str, device: torch.device) -> Iterator[None]:
    start = mark(device)
    yield
    LAPS.append((name, start, mark(device)))


def probe(owner, attr: str, name: str, device: torch.device, when: Callable[[dict], bool]):
    """Time the calls of `owner.<attr>` whose kwargs `when` selects as the lap `name`: the
    cache write inside a model's own streaming loop. Wraps whatever is there, compiled or not."""
    fn = getattr(owner, attr)

    def timed(*args, **kwargs):
        if not when(kwargs):
            return fn(*args, **kwargs)
        with lap(name, device):
            return fn(*args, **kwargs)

    setattr(owner, attr, timed)


def summarize(samples: list[float]) -> dict[str, float]:
    t = torch.tensor(samples, dtype=torch.float64)
    out = {"mean": t.mean().item(), "std": t.std().item() if len(t) > 1 else 0.0}
    out |= {f"p{q}": torch.quantile(t, q / 100).item() for q in (50, 90, 99)}
    return out | {"min": t.min().item(), "max": t.max().item()}


def run_steps(components: dict[str, Step], n: int) -> dict[str, object]:
    out: dict[str, object] = {}
    for _ in range(n):
        out = {name: fn() for name, fn in components.items()}
    return out


def time_steps(
    components: dict[str, Step], warmup: int, iters: int, device: torch.device
) -> dict[str, list[float]]:
    """`warmup` untimed steps, then per-step samples (ms) over `iters`: each component and
    lap between its marks, `gpu_total` from the first mark to the last, `total` the host
    wall clock to a synchronize after the step."""
    run_steps(components, warmup)
    sync(device)
    samples: dict[str, list[float]] = defaultdict(list)
    for _ in range(iters):
        LAPS.clear()
        t0 = time.perf_counter()
        marks = [mark(device)]
        for fn in components.values():
            fn()
            marks.append(mark(device))
        sync(device)
        samples["total"].append((time.perf_counter() - t0) * 1000)
        samples["gpu_total"].append(elapsed_ms(marks[0], marks[-1]))
        for name, start, end in zip(components, marks, marks[1:]):
            samples[name].append(elapsed_ms(start, end))
        laps: dict[str, float] = defaultdict(float)
        for name, start, end in LAPS:
            laps[name] += elapsed_ms(start, end)
        for name, ms in laps.items():
            samples[name].append(ms)
    LAPS.clear()
    return dict(samples)


def weights(module: torch.nn.Module) -> dict:
    params = sum(p.numel() for p in module.parameters())
    stored = sum(t.numel() * t.element_size() for t in [*module.parameters(), *module.buffers()])
    dtypes = sorted({str(p.dtype).removeprefix("torch.") for p in module.parameters()})
    return {"params": params, "gb_stored": stored / GB, "gb_bf16": 2 * params / GB, "dtype": dtypes}


def window_decoder(
    decode_latents: Callable[[torch.Tensor], torch.Tensor],
    z_ctx: torch.Tensor,
    decoder_context: int,
    td: int,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Decode each new latent's video frames by re-decoding the last `decoder_context`
    latents and keeping the newest `td` frames (the eval's and the player's per-frame decode)."""
    recent = [z_ctx[:, -decoder_context:]]

    def decode(z: torch.Tensor) -> torch.Tensor:
        recent[0] = torch.cat([recent[0], z], dim=1)[:, -decoder_context:]
        return decode_latents(recent[0])[:, -td:]

    return decode


# --- the transition model ----------------------------------------------------------------


def transition_recipe(fps: int = 10) -> dict:
    """The Table 1 recipe at `fps`, its 4 s window held in SECONDS (App F.2): 40 frames of
    context at 10 fps, 240 at 60. fps=10 is TRANSITION_RECIPE itself."""
    clip = 4 * fps
    return TRANSITION_RECIPE | {"fps": fps, "clip_length": clip, "context_length": clip - 1}


def load_pwm(source: str, device: torch.device, fps: int = 10) -> PhysicalWorldModel:
    """A checkpoint path, or `width:<W>` for a random init of the transition recipe at `fps`."""
    if source.startswith("width:"):
        width = int(source.split(":")[1])
        config = PhysicalWorldModelConfig(hidden_dim=width, **transition_recipe(fps))
        model = PhysicalWorldModel(config).to(device)
    else:
        from training.checkpoints import resolve_checkpoint

        model = PhysicalWorldModel.load_from_checkpoint(resolve_checkpoint(source), device=device)
    return model.eval().requires_grad_(False)


def pwm_stepper(
    model: PhysicalWorldModel, rows: int, device: torch.device, compile_mode: str | None = None
) -> Step:
    """One serving step of the transition model at steady state: the cache holds the full
    context_length window, the frame is integrated from noise over the sampler, finalized,
    appended to the cache (the lap `transition_cache_append`), and the cache slides. The
    rollout loop of rollout_states, one iteration at a time. `compile_mode` compiles the
    denoise step (rollout_states')."""
    # other batch sizes' CUDA-graph buffers; this one's are kept, so a rebuild replays
    model._static_contexts = {k: v for k, v in model._static_contexts.items() if k[0][0] == rows}
    p, k = model.config.n_players, model.config.action_dim
    n_ctx = model.config.context_length
    conditioned = torch.zeros(rows, p, dtype=torch.bool, device=device)
    conditioned[:, 0] = True
    z_ctx = torch.randn(rows, n_ctx, model.state_dim, device=device)
    actions = torch.zeros(rows, n_ctx, p, k, device=device)
    tau = torch.ones(rows, n_ctx, device=device)
    _, caches = model.trunk(z_ctx, actions, tau, return_kv=True, conditioned=conditioned)
    state = {
        "caches": model._roll_caches(caches),
        "prev": model.normalizer.denormalize_abs(z_ctx[:, -1]),
    }
    action = torch.zeros(rows, 1, p, k, device=device)
    tau_cache = torch.ones(rows, 1, device=device)

    def step() -> torch.Tensor:
        z = model._denoise_frame(action, state["caches"], conditioned, compile_mode=compile_mode)
        frame = model._finalize_frame(z.squeeze(1), state["prev"])
        with lap("transition_cache_append", device):
            _, caches = model.trunk(
                model.normalizer.normalize_abs(frame)[:, None],
                action,
                tau_cache,
                kv_caches=state["caches"],
                return_kv=True,
                conditioned=conditioned,
            )
            state["caches"] = model._roll_caches(caches)
        state["prev"] = frame
        return frame

    return step


def compile_pwm(model: PhysicalWorldModel) -> None:
    # Every steady-state call has one shape (the cache is always full), so a static compile
    # of the trunk covers the step; the finalization stays eager.
    model.trunk = torch.compile(model.trunk, dynamic=False)


# --- the renderer ------------------------------------------------------------------------


def _with_codec(config: dict, codec: str | None) -> dict:
    if codec is not None:
        config["codec_checkpoint"] = codec
    return config


def load_renderer(source: str, codec: str | None, random_init: bool, device: torch.device):
    from neural_renderer.video_model import (
        VideoNeuralRenderer,
        VideoNeuralRendererConfig,
        _find_config,
    )
    from training.checkpoints import resolve_checkpoint

    checkpoint = resolve_checkpoint(source)
    if not random_init and codec is None:
        return VideoNeuralRenderer.load_from_checkpoint(checkpoint, device=device).eval()
    raw = OmegaConf.to_container(
        OmegaConf.load(_find_config(checkpoint)).model.architecture.config, resolve=True
    )
    assert isinstance(raw, dict)
    raw.pop("_target_", None)
    for retired in ("n_frames", "n_context_frames", "init_backbone_from", "state_fourier_freqs",
                    "state_score_bins", "normalization"):  # fmt: skip
        raw.pop(retired, None)
    raw["stats_path"] = None
    model = VideoNeuralRenderer(VideoNeuralRendererConfig.model_validate(_with_codec(raw, codec)))
    model.to(device)
    if not random_init:
        state_dict = torch.load(checkpoint, map_location=device, weights_only=True)["state_dict"]
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith("codec.")}
        state_dict = {k: v for k, v in state_dict.items() if "normalizer.symlog" not in k}
        model.load_state_dict(state_dict, strict=False)
    return model.eval().requires_grad_(False)


def renderer_steppers(
    renderer,
    cameras: int,
    n_frames: int,
    decoder_context: int,
    device: torch.device,
    decoder_kv_cache: bool = False,
) -> tuple[Step, Step]:
    """(render, decode): `render` takes the next latent frame of the renderer's own streaming
    generator (stream_latents, the code sample_rollout_streaming runs) on random states;
    `decode` decodes the newest frames through the last `decoder_context` latents, or with
    `decoder_kv_cache` decodes the newest latent once against the decoder's temporal cache of
    the last decoder_context - 1 frames (sample_rollout_streaming's two decode loops)."""
    backbone = renderer.backbone
    td = backbone.temporal_downsampling
    window = renderer.config.attention_context
    t_ctx = max(1, (window - 1) if window else 39)
    t_total = t_ctx + n_frames
    norm = backbone.normalizer
    states = norm.center_abs + norm.scale_abs.clamp_max(1e3) * 0.5 * torch.randn(
        cameras, t_total * td, backbone.spec.dim, device=device
    )
    slot = torch.randint(0, N_PLAYERS, (cameras,), device=device)
    map_id = torch.zeros(cameras, dtype=torch.long, device=device) if renderer.config.maps else None
    z_ctx = torch.randn(cameras, t_ctx, backbone.n_tokens, backbone.latent_dim, device=device)
    frames = backbone.stream_latents(
        states, slot, z_ctx, renderer.config.n_sampling_steps, renderer.config.schedule_type,
        1.0, renderer.config.noise_level, map_id=map_id,
    )  # fmt: skip
    state = {}

    def render() -> torch.Tensor:
        state["z"] = next(frames)
        return state["z"]

    if decoder_kv_cache:
        from neural_renderer.video_model import append_caches, trim_caches

        window = decoder_context - 1
        _, caches = renderer._decode_latents_streaming(z_ctx[:, -decoder_context:], None)
        state["caches"] = trim_caches(caches, window)

        def decode_cached() -> torch.Tensor:
            video, new = renderer._decode_latents_streaming(state["z"], state["caches"])
            state["caches"] = append_caches(state["caches"], new, window)
            return video

        return render, decode_cached

    decode = window_decoder(renderer._decode_latents, z_ctx, decoder_context, td)
    return render, lambda: decode(state["z"])


def compile_renderer(renderer) -> None:
    from neural_renderer.metrics import compile_rollout

    # The eval's: streaming forward + codec decodes, static shapes. The DSWM has the same
    # backbone.forward_streaming / codec layout and is compiled the same way.
    compile_rollout(renderer)


# --- the video world model ---------------------------------------------------------------


def load_vwm(source: str, width: int | None, codec: str | None, device: torch.device):
    """A trained VWM, or (width given) its config at that hidden_dim, randomly initialised."""
    from training.checkpoints import find_config, resolve_checkpoint
    from world_model.latent_world_model import LatentWorldModel, LatentWorldModelConfig

    checkpoint = resolve_checkpoint(source)
    cfg = OmegaConf.load(find_config(checkpoint, LatentWorldModel.CONFIG_FILENAME))
    if width is None and codec is None:
        model = LatentWorldModel.load_from_checkpoint(checkpoint, device=device)
    else:
        raw = OmegaConf.to_container(cfg.model.architecture.config, resolve=True)
        assert isinstance(raw, dict)
        for section in (raw, raw.get("video", {})):
            section.pop("_target_", None)
        if width is not None:
            raw["hidden_dim"] = width
        model = LatentWorldModel(LatentWorldModelConfig.model_validate(_with_codec(raw, codec)))
        model.to(device)
        if width is None:
            state_dict = torch.load(checkpoint, map_location=device)["state_dict"]
            state_dict = {k: v for k, v in state_dict.items() if not k.startswith("codec.")}
            model.load_state_dict(state_dict, strict=False)
    inference = OmegaConf.select(cfg, "eval.world_model_metrics.inference", default={}) or {}
    return model.eval().requires_grad_(False), OmegaConf.to_container(inference, resolve=True)


def vwm_steppers(
    model, inference: dict, players: int, decoder_context: int, device: torch.device
) -> tuple[Step, Step]:
    """(step, decode): one denoise_streaming call at steady state (a full window, the cache
    built), then the newest frames decoded through the last `decoder_context` latents - the
    loop of LatentWorldModel.sample_rollout_streaming."""
    from world_model.latent_world_model import WorldModelInferenceConfig

    config = WorldModelInferenceConfig(**inference)
    wm = model.world_model
    window = model.n_context_latents + 1
    shape = (players, window, wm.latent_height, wm.latent_width, model.latent_dim)
    z_t = torch.randn(shape, device=device)
    actions = torch.randn(players, window, model.config.hidden_dim, device=device)

    def denoise(z: torch.Tensor, caches):
        return model.denoise_streaming(
            z, actions, streaming_kv_caches=caches, n_diffusion_steps=config.n_diffusion_steps,
            noise_level=config.noise_level, schedule_type=config.schedule_type,
        )  # fmt: skip

    z_t, caches = denoise(z_t, None)  # builds the context cache
    state = {"z": z_t, "caches": caches}

    def step() -> torch.Tensor:
        z = torch.cat([state["z"][:, 1:], torch.randn_like(state["z"][:, :1])], dim=1)
        state["z"], state["caches"] = denoise(z, state["caches"])
        return state["z"][:, -1:]

    decode = window_decoder(
        model.decode_to_video, z_t, decoder_context, model.temporal_downsampling
    )
    return step, lambda: decode(state["z"][:, -1:])


def compile_vwm(model) -> None:
    # The world model's forward, compiled as scripts/eval_physical_wm_renderer.py's
    # world_model.compile() does, but as an attribute the cache-write probe can wrap.
    model.world_model.forward = torch.compile(model.world_model.forward)
    model.decode_to_video = torch.compile(model.decode_to_video)


# --- the dual-stream world model -----------------------------------------------------------


def load_dswm(source: str, device: torch.device):
    from dual_stream.model import DualStreamModel

    model = DualStreamModel.load_from_checkpoint(source, device=device)
    model.config.noise_level, model.config.state_noise_level = DSWM_NOISE
    return model.eval().requires_grad_(False)


def dswm_steppers(
    model, cameras: int, n_frames: int, decoder_context: int, device: torch.device
) -> tuple[Step, Step]:
    """(step, decode): `step` takes the next frame of DualStreamBackbone.stream in the joint
    mode (both streams from noise, the model's sampler, the cache write at its noise levels)
    after a prompt that fills the attention window, on random states, latents and idle ego
    actions; `decode` is sample_rollout_streaming's per-frame windowed decode."""
    from data.actions import ActionTensors

    backbone, config = model.backbone, model.config
    td = model.temporal_downsampling
    t_ctx = config.attention_context or 40
    t_total = t_ctx + n_frames
    norm = backbone.state_flow.normalizer
    states = norm.center_abs + norm.scale_abs.clamp_max(1e3) * 0.5 * torch.randn(
        cameras, t_total, backbone.spec.dim, device=device
    )
    slot = torch.randint(0, N_PLAYERS, (cameras,), device=device)
    map_id = torch.zeros(cameras, dtype=torch.long, device=device) if config.maps else None
    z_ctx = torch.randn(cameras, t_ctx, backbone.n_tokens, backbone.latent_dim, device=device)
    actions = None
    if config.action_conditioned:
        assert config.actions is not None
        actions = ActionTensors(config.actions, batch_size=cameras)
        steps, keys = t_total * td, len(config.actions.valid_keys)
        actions.key_presses = torch.zeros(cameras, steps, keys, dtype=torch.int32, device=device)
        actions.mouse_movements = torch.zeros(cameras, steps, 2, device=device)
        actions.game_mouse_sensitivity = torch.ones(cameras, device=device)
    frames = backbone.stream(
        slot, z_ctx, states, t_ctx, teacher_video=False, teacher_state=False, map_id=map_id,
        actions=actions, **model._stream_kwargs(None),
    )  # fmt: skip
    state = {}

    def step() -> tuple[torch.Tensor, torch.Tensor]:
        state["z"], raw = next(frames)
        return state["z"], raw

    decode = window_decoder(model._decode_latents, z_ctx, decoder_context, td)
    return step, lambda: decode(state["z"])


# --- the batch sweep ---------------------------------------------------------------------


def free(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def allocated(device: torch.device) -> int:
    return torch.cuda.memory_allocated(device) if device.type == "cuda" else 0


def batch_sweep(
    build: Callable[[int], dict[str, Step]],
    players_per_row: Callable[[int], int],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[dict], str | None]:
    """Double the batch from 1 until OOM, the memory fraction or --max-batch; one row per
    batch that ran. Returns (rows, why the sweep stopped)."""
    rows: list[dict] = []
    batch = 1
    cuda = device.type == "cuda"
    capacity = torch.cuda.get_device_properties(device).total_memory if cuda else None
    while batch <= args.max_batch:
        iters = args.iters if batch <= args.large_batch else max(3, args.iters // 4)
        warmup = args.warmup if batch <= args.large_batch else max(2, args.warmup // 2)
        try:
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
                free(device)
                t0 = time.perf_counter()
                run_steps(build(batch), 1)  # compiles this batch's shapes, if compiled
                sync(device)
                first_ms = (time.perf_counter() - t0) * 1000
                free(device)
                resident = allocated(device)
                t0 = time.perf_counter()
                components = build(batch)
                run_steps(components, 1)
                sync(device)
                prefill_ms = (time.perf_counter() - t0) * 1000
                samples = time_steps(components, warmup, iters, device)
                cache = allocated(device) - resident
        except torch.cuda.OutOfMemoryError:
            return rows, f"OOM at batch {batch}"
        peak = torch.cuda.max_memory_allocated(device) if cuda else 0
        reserved = torch.cuda.max_memory_reserved(device) if cuda else 0
        players = players_per_row(batch)
        latency = {name: summarize(values) for name, values in samples.items()}
        total = latency["total"]["mean"]
        rows.append(
            {
                "batch": batch,
                "players": players,
                "ms_per_latent_frame": total,
                "ms_per_latent_frame_std": latency["total"]["std"],
                "ms_per_video_frame": total / args.video_frames_per_latent,
                "ms_per_latent_frame_per_player": total / players,
                "components_ms": {name: latency[name]["mean"] for name in components},
                "latency_ms": latency,
                "samples_ms": {k: [round(v, 4) for v in vs] for k, vs in samples.items()},
                "first_step_ms": first_ms,
                "prefill_ms": prefill_ms,
                "peak_gb": peak / GB,
                "peak_reserved_gb": reserved / GB,
                "resident_gb": resident / GB,
                "cache_gb": cache / GB,
                "workspace_gb": (peak - resident - cache) / GB,
                "iters": iters,
            }
        )
        p50 = latency["total"]["p50"]
        logger.info(f"  batch {batch:4d} ({players} players): {total:8.2f} ms (p50 {p50:.2f}), "
                    f"prefill {prefill_ms:.0f} ms, {peak / GB:6.2f} GB")  # fmt: skip
        del components
        if args.batch_one_only:
            return rows, "batch 1 only"
        if capacity is not None and peak > args.oom_fraction * capacity:
            return rows, f"peak {peak / GB:.1f} GB past {args.oom_fraction} of the card"
        if total > args.max_ms:
            return rows, f"{total:.0f} ms per frame past --max-ms"
        batch *= 2
    return rows, f"max batch {args.max_batch}"


def max_abs_diff(reference, output) -> tuple[float, float]:
    """(max |reference - output|, max |reference|) over a component's output(s)."""
    if isinstance(reference, torch.Tensor):
        reference, output = (reference,), (output,)
    ref = torch.cat([t.float().flatten() for t in reference])
    out = torch.cat([t.float().flatten() for t in output])
    return (ref - out).abs().max().item(), ref.abs().max().item()


def equivalence(
    build_reference: Callable[[int], dict[str, Step]],
    build: Callable[[int], dict[str, Step]],
    device: torch.device,
    steps: int = 3,
) -> dict[str, dict[str, float]]:
    """Each component's output after `steps` steps at batch 1 (a CUDA-graphed step replays
    from the third), the timed build against an eager one, same seed: are we timing the same
    computation?"""
    outputs = []
    for make in (build_reference, build):
        torch.manual_seed(SEED)
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
            outputs.append(run_steps(make(1), steps))
    LAPS.clear()
    result = {}
    for name, reference in outputs[0].items():
        diff, scale = max_abs_diff(reference, outputs[1][name])
        result[name] = {"max_abs_diff": diff, "reference_max_abs": scale}
    return result


# --- one item ----------------------------------------------------------------------------


def load_models(item: dict, args: argparse.Namespace, device: torch.device) -> dict:
    """The item's models, seeded: a second load (the eager reference of the equivalence
    check) draws the same random init."""
    torch.manual_seed(SEED)
    stack, models = item["stack"], {}
    if stack in ("pwm", "scwm"):
        pwm = models["pwm"] = load_pwm(item["pwm"], device, args.pwm_fps)
        if item.get("sampler_steps"):
            pwm.config.n_diffusion_steps = item["sampler_steps"]
        pwm.rollout_frozen_context = item.get("mode") != "eager_legacy"
    if stack == "scwm":
        models["renderer"] = load_renderer(
            item["renderer"], args.codec_checkpoint, args.random_init, device
        )
    if stack == "vwm":
        models["vwm"], models["inference"] = load_vwm(
            item["vwm"], item.get("width"), args.codec_checkpoint, device
        )
    if stack == "dswm":
        models["dswm"] = load_dswm(item["dswm"], device)
    return models


def compile_models(models: dict, mode: str) -> None:
    if mode == "compile" and "pwm" in models:
        compile_pwm(models["pwm"])
    if mode in ("compile", "graphs"):
        for key in ("renderer", "dswm"):
            if key in models:
                compile_renderer(models[key])
        if "vwm" in models:
            compile_vwm(models["vwm"])


def install_probes(models: dict, device: torch.device) -> None:
    """Time the cache writes inside the video models' streaming loops as laps, where they are
    a forward of their own (a noise level set; None folds the write into the last sampler
    step, and there is nothing apart to time)."""

    def cache_write(key: str) -> Callable[[dict], bool]:
        return lambda kwargs: bool(kwargs.get("return_kv")) and kwargs.get(key) is not None

    if "renderer" in models and models["renderer"].config.noise_level is not None:
        backbone = models["renderer"].backbone
        probe(
            backbone, "forward_streaming", "renderer_cache_append", device, cache_write("kv_caches")
        )
    if "dswm" in models:  # DSWM_NOISE sets both levels
        backbone = models["dswm"].backbone
        probe(
            backbone, "forward_streaming", "world_model_cache_append", device, cache_write("caches")
        )
    if "vwm" in models and models["inference"].get("noise_level", 0.2) is not None:
        wm = models["vwm"].world_model
        probe(wm, "forward", "world_model_cache_append", device, cache_write("kv_caches"))


def builder(
    item: dict, models: dict, args: argparse.Namespace, device: torch.device, step_mode
) -> tuple[Callable[[int], dict[str, Step]], Callable[[int], int]]:
    """(build, players per row): build(batch) -> the step's components, at steady state."""
    stack = item["stack"]
    n_frames = 2 * args.warmup + args.iters + 4  # the generators' length, with room to spare
    if stack == "pwm":
        return (
            lambda b: {"transition": pwm_stepper(models["pwm"], b, device, step_mode)},
            lambda b: N_PLAYERS * b,
        )
    if stack in ("vwm", "dswm"):

        def build_video(players: int) -> dict[str, Step]:
            if stack == "vwm":
                step, decode = vwm_steppers(
                    models["vwm"], models["inference"], players, args.decoder_context, device
                )
            else:
                step, decode = dswm_steppers(
                    models["dswm"], players, n_frames, args.decoder_context, device
                )
            return {"world_model": step, "decode": decode}

        return build_video, lambda b: b
    assert stack == "scwm", stack
    pwm, renderer = models["pwm"], models["renderer"]
    td = renderer.backbone.temporal_downsampling
    steps_per_latent = round(pwm.config.fps * td / renderer.config.fps)
    assert steps_per_latent >= 1, (pwm.config.fps, renderer.config.fps, td)

    def build(cameras: int) -> dict[str, Step]:
        transition = pwm_stepper(pwm, math.ceil(cameras / N_PLAYERS), device, step_mode)
        render, decode = renderer_steppers(
            renderer, cameras, n_frames, args.decoder_context, device,
            decoder_kv_cache=item.get("decode") == "kv_cache",
        )  # fmt: skip

        def transition_steps() -> torch.Tensor:
            for _ in range(steps_per_latent):
                frame = transition()
            return frame

        return {"transition": transition_steps, "renderer": render, "decode": decode}

    return build, lambda b: b


def describe(item: dict, models: dict) -> dict:
    """What the item serves with: widths, parameter counts, weights, where they came from."""
    out: dict = {"weights": {}, "weights_source": {}}
    if "pwm" in models:
        pwm = models["pwm"]
        out |= {"width": pwm.config.hidden_dim, "fps": pwm.config.fps,
                "context_length": pwm.config.context_length,
                "n_sampling_steps": pwm.config.n_diffusion_steps,
                "wm_params": sum(p.numel() for p in pwm.parameters())}  # fmt: skip
        out["weights"]["transition"] = weights(pwm)
        random = item["pwm"].startswith("width:")
        out["weights_source"]["transition"] = "random_init" if random else item["pwm"]
    if "renderer" in models:
        renderer = models["renderer"]
        out["weights"] |= {"renderer": weights(renderer.backbone), "codec": weights(renderer.codec),
                           "codec_decoder": weights(renderer.codec.decoder)}  # fmt: skip
        out["weights_source"]["renderer"] = item["renderer"]
        out["transition_steps_per_latent_frame"] = round(
            models["pwm"].config.fps * renderer.backbone.temporal_downsampling
            / renderer.config.fps
        )  # fmt: skip
    model = models.get("vwm") or models.get("dswm")
    if model is not None:
        parts = [m for name, m in model.named_children() if name != "codec"]
        params = sum(p.numel() for m in parts for p in m.parameters())
        out |= {"width": model.config.hidden_dim, "wm_params": params}
        if "vwm" in models:
            out["inference"] = models["inference"]
            random = item.get("width") is not None
            out["weights_source"]["world_model"] = "random_init" if random else item["vwm"]
        else:
            out |= {"n_sampling_steps": model.config.n_sampling_steps, "noise_levels": DSWM_NOISE}
            out["weights_source"]["world_model"] = item["dswm"]
        out["weights"] = {
            "world_model": {
                "params": params,
                "gb_stored": sum(weights(m)["gb_stored"] for m in parts),
                "gb_bf16": 2 * params / GB,
                "dtype": sorted({d for m in parts for d in weights(m)["dtype"]}),
            },
            "codec": weights(model.codec),
            "codec_decoder": weights(model.codec.decoder),
        }
    return out


def run_item(item: dict, args: argparse.Namespace, device: torch.device) -> dict:
    mode = item.get("mode", "compile" if item["compile"] else "eager")
    step_mode = "reduce-overhead" if mode == "graphs" else None  # rollout_states' compile_mode
    models = load_models(item, args, device)
    result = dict(item) | describe(item, models)
    compile_models(models, mode)
    install_probes(models, device)
    build, players_per_row = builder(item, models, args, device, step_mode)
    result["rows"], result["stopped"] = batch_sweep(build, players_per_row, args, device)
    if mode in ("compile", "graphs") and result["rows"]:
        free(device)
        reference = load_models(item, args, device)
        build_reference, _ = builder(item, reference, args, device, None)
        result["equivalence"] = equivalence(build_reference, build, device)
    return result


# --- the work list -----------------------------------------------------------------------

COMPILE_MODES = ("eager", "compile", "eager_legacy", "graphs")
TRANSITION_ONLY_MODES = ("eager_legacy", "graphs")  # speedups of the transition rollout
COMPILE_SETTINGS = {
    "eager": "none",
    "eager_legacy": "none; rollout_frozen_context=False",
    "compile": "torch.compile, default mode: transition trunk (dynamic=False); renderer and "
    "DSWM forward_streaming + codec decodes (dynamic=False); VWM world-model forward + "
    "decode_to_video",
    "graphs": "transition denoise step torch.compile(mode='reduce-overhead', dynamic=False), "
    "finalization and cache append eager; renderer as under compile",
}


def work_items(args: argparse.Namespace) -> list[dict]:
    pwm_sources = [f"width:{w}" for w in args.pwm_widths] + list(args.pwm_checkpoints)
    items = []
    for compiled in args.compile_modes:
        assert compiled in COMPILE_MODES, (compiled, COMPILE_MODES)
        flag = compiled in ("compile", "graphs")
        # The paper's two modes keep their item dicts (and so their json names) unchanged.
        extra = {"mode": compiled} if compiled in TRANSITION_ONLY_MODES else {}
        for source in pwm_sources:
            ladder = source.startswith("width:")
            if "pwm" in args.stacks:
                pwm = {"stack": "pwm", "pwm": source, "compile": flag, "ladder": ladder} | extra
                items.append(pwm)
                items += [pwm | {"sampler_steps": n} for n in getattr(args, "sampler_steps", [])]
            if "scwm" in args.stacks:
                assert args.renderer_checkpoint, "the scwm stack needs --renderer-checkpoint"
                for decode in args.decode_modes:
                    assert decode in ("window", "kv_cache"), decode
                    items.append(
                        {"stack": "scwm", "pwm": source, "renderer": args.renderer_checkpoint,
                         "compile": flag, "ladder": ladder}
                        | extra | ({"decode": decode} if decode != "window" else {})
                    )  # fmt: skip
        if compiled in TRANSITION_ONLY_MODES:
            continue
        if "vwm" in args.stacks:
            for width in args.vwm_widths:
                assert args.vwm_checkpoint, "--vwm-widths needs --vwm-checkpoint for the config"
                items.append(
                    {"stack": "vwm", "vwm": args.vwm_checkpoint, "width": width, "compile": flag,
                     "ladder": True}
                )  # fmt: skip
            for source in args.vwm_checkpoints:
                items.append({"stack": "vwm", "vwm": source, "compile": flag, "ladder": False})
        if "dswm" in args.stacks:
            for source in getattr(args, "dswm_checkpoints", []):
                items.append({"stack": "dswm", "dswm": source, "compile": flag, "ladder": False})
    return items


def item_name(item: dict) -> str:
    source = item.get("pwm") or item.get("vwm") or item.get("dswm")
    tag = f"w{item['width']}" if item.get("width") else Path(str(source)).parts[-2:]
    tag = tag if isinstance(tag, str) else "-".join(tag)
    tag = tag.replace("width:", "w").replace("/", "-")
    mode = item.get("mode", "compile" if item["compile"] else "eager")
    steps = f"_s{item['sampler_steps']}" if item.get("sampler_steps") else ""
    decode = "_deckv" if item.get("decode") == "kv_cache" else ""
    return f"{item['stack']}_{tag}_{mode}{steps}{decode}"


def environment(device: torch.device, mode: str, world_size: int, active_ranks: int) -> dict:
    env = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "world_size": world_size,
        "active_ranks": active_ranks,
        "compile_mode": mode,
        "compile_settings": COMPILE_SETTINGS[mode],
        "gpu": "cpu",
    }
    if device.type == "cuda":
        query = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        try:
            driver = subprocess.run(
                query, capture_output=True, text=True, timeout=30, check=False
            ).stdout
        except (OSError, subprocess.SubprocessError):
            driver = ""
        env |= {
            "gpu": torch.cuda.get_device_name(device),
            "driver": driver.split("\n")[0].strip() or None,
            "cudnn": torch.backends.cudnn.version(),
        }
    return env


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--stacks", nargs="+", default=["pwm", "scwm", "vwm"], help="+ dswm")
    parser.add_argument("--pwm-widths", nargs="*", default=[])
    parser.add_argument("--pwm-checkpoints", nargs="*", default=[])
    parser.add_argument(
        "--pwm-fps", type=int, default=10,
        help="Rate of the --pwm-widths random inits, window held at 4 s (App F.2: 60)",
    )  # fmt: skip
    parser.add_argument(
        "--sampler-steps", nargs="*", default=[], help="Extra pwm items at these sampler steps"
    )
    parser.add_argument("--renderer-checkpoint", default=None)
    parser.add_argument("--vwm-checkpoint", default=None, help="Config source for --vwm-widths")
    parser.add_argument("--vwm-widths", nargs="*", default=[])
    parser.add_argument("--vwm-checkpoints", nargs="*", default=[])
    parser.add_argument("--dswm-checkpoints", nargs="*", default=[])
    parser.add_argument("--codec-checkpoint", default=None, help="Renderer and VWM codec")
    parser.add_argument("--random-init", action="store_true", help="Renderer weights random")
    parser.add_argument(
        "--compile-modes", nargs="+", default=["eager", "compile"],
        help=f"Any of {COMPILE_MODES}; {TRANSITION_ONLY_MODES} skip the vwm and dswm stacks",
    )  # fmt: skip
    parser.add_argument(
        "--decode-modes", nargs="+", default=["window"], help="scwm decode: window, kv_cache"
    )
    parser.add_argument("--decoder-context", type=int, default=16)
    parser.add_argument("--video-frames-per-latent", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--large-batch", type=int, default=16, help="Fewer iters past this")
    parser.add_argument("--max-batch", type=int, default=1024)
    parser.add_argument("--max-ms", type=float, default=60_000.0)
    parser.add_argument("--oom-fraction", type=float, default=0.92)
    parser.add_argument("--batch-one-only", action="store_true")
    parser.add_argument(
        "--active-ranks", type=int, default=None,
        help="Only the first N ranks work (an item measured alone on its node); default all",
    )  # fmt: skip
    parser.add_argument(
        "--repeat", type=int, default=0, help="Which repetition of a run this is (env.repeat)"
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    # Every list also takes one comma-separated value (what a launcheon sweep passes).
    for key in ("stacks", "pwm_widths", "pwm_checkpoints", "vwm_widths", "vwm_checkpoints",
                "dswm_checkpoints", "compile_modes", "decode_modes", "sampler_steps"):  # fmt: skip
        values = [v for value in getattr(args, key) for v in str(value).split(",") if v]
        numeric = key.endswith(("widths", "steps"))
        setattr(args, key, [int(v) for v in values] if numeric else values)

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    active = min(args.active_ranks or world_size, world_size)
    if rank >= active:
        logger.info(f"rank {rank}: idle (--active-ranks {active})")
        return
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    torch._dynamo.config.cache_size_limit = 64
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    items = work_items(args)
    mine = items[rank::active]
    logger.info(f"rank {rank}, {active} of {world_size} active: {len(mine)}/{len(items)} items")
    for item in mine:
        name = item_name(item)
        path = out / f"bench_{name}.json"
        if path.exists():
            logger.info(f"{name}: done already")
            continue
        logger.info(f"{name}: {item}")
        t0 = time.perf_counter()
        try:
            result = run_item(item, args, device)
        except Exception as error:  # one broken item must not cost the others
            logger.exception(f"{name} failed")
            failed = dict(item) | {"name": name, "error": repr(error)}
            (out / f"bench_{name}.error.json").write_text(json.dumps(failed, indent=1))
            continue
        mode = item.get("mode", "compile" if item["compile"] else "eager")
        env = environment(device, mode, world_size, active) | {"repeat": args.repeat}
        result |= {
            "name": name,
            "device": env["gpu"],
            "env": env,
            "decoder_context": args.decoder_context,
            "seconds": time.perf_counter() - t0,
        }
        path.write_text(json.dumps(result, indent=1, sort_keys=True))
        logger.info(f"{name}: wrote {path}")
        free(device)


if __name__ == "__main__":
    main()
