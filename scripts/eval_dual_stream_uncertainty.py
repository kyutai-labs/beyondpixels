"""Section 4.4 / Figure 6 / Appendix J: posterior samples of the physical state read off video.

The dual-stream model as an inverse renderer: the video is teacher-forced (tau_video = 1) and the
state stream is sampled, N times per clip with N noise seeds, so each frame's state comes back as
an N-sample posterior given the pixels. Two read-outs, picked with `--conditions`:

    blind     every cached state frame, the prompt's included, is pure noise at tau = 0 and every
              anchor is zeroed, so a frame's state is read off the pixels in the attention window
              and nothing else. The probe the paper's numbers come from. Needs a
              stream whose zeroed past is in distribution: absolute, unanchored or trained with
              anchor dropout (Table 3's `dswm_abs`, `dswm_abs_rope`); `DualStreamBackbone.stream`
              refuses the others.
    sighted   the streaming inverse renderer as served: the prompt's true states prime the cache,
              then each frame anchors on and caches the state the read-out itself emitted, at
              `--state-noise-level`. What the relative-state paper DSWM can run. Its samples are
              whole trajectories, so a hidden car's spread grows from zero at the end of the
              prompt instead of being a per-frame posterior.

Nothing here decides anything. Per clip and condition it writes, under `<out-dir>/<condition>/`:

    clip{seed}.npz        truth, the N posterior samples, field names, ego slot, arena, rate
    clip{seed}_video.mp4  the input video at the state rate, one frame per state frame
    clip{seed}.json       the per-clip ego / other-car spread and error (the sanity check)

`scripts/figures/fig5.py` turns a condition's directory into the figures and their numbers on a
CPU. States come out at the model's latent rate (the video rate over the codec's temporal
downsampling, 10 Hz for the paper's models).

Clips are sharded by rank under torchrun (`--n-clips` in total, round-robin). A clip is named by
the seed that drew it, `--seed + rank + i * world_size`, the old dump's convention:

    torchrun --nproc_per_node=8 scripts/eval_dual_stream_uncertainty.py \\
        --checkpoint <run>/checkpoint-250000 --out-dir <dir> --n-clips 8
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from data.actions import stack_action_tensors
from data.physical_states import N_CARS
from dual_stream.data import create_clip_dataloader
from dual_stream.model import DualStreamModel, _find_config
from physical_world_model.viz import encode_mp4
from training.checkpoints import resolve_checkpoint
from training.distributed_utils import get_distributed_settings, set_up_distributed

sys.path.insert(0, str(Path(__file__).parent / "figures"))
from uncertainty_analysis import match_identities

logging.basicConfig(format="%(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)

CONDITIONS = ("blind", "sighted")


def clip_batch(cfg, clip_length: int, seed: int):
    """One test clip for this rank, video and all. Shards are split by rank."""
    arch = cfg.model.architecture.config
    action_keys = (
        list(arch.actions.valid_keys) if arch.get("action_conditioning", "none") != "none" else None
    )
    dataloader = create_clip_dataloader(
        index_path=Path(cfg.dataset.test_webdataset_index),
        batch_size=1,
        seed=seed,
        clip_length=clip_length,
        clips_per_recording=1,
        exclude_physical_states=list(arch.exclude_physical_states),
        omit_replays=cfg.dataset.get("omit_replays", False),
        action_keys=action_keys,
        target_fps=int(arch.fps),
        maps=list(cfg.dataset.maps),
        shuffle_buffer_size=1,
        max_concurrent_threads=1,
        num_workers=1,
        prefetch_factor=1,
        infinite=True,
    )
    return next(iter(dataloader))


@torch.no_grad()
def posterior_samples(
    model: DualStreamModel,
    batch,
    n_context: int,
    n_seeds: int,
    seed_batch: int,
    condition: str,
    n_steps: int | None,
    noise_level: float,
    state_noise_level: float,
) -> torch.Tensor:
    """-> (n_seeds, t, D) raw states at the latent rate, the prompt's frames being the truth.

    The video is encoded once and the seeds ride the batch dimension, `seed_batch` at a time:
    the read-outs are independent draws either way, and one encode instead of N is the cheap
    half of the 10x this saves over one pass per seed.
    """
    backbone = model.backbone
    t_ctx = model._n_latent_frames(n_context)
    z = model.encode_frames(batch.video)
    states = model.latent_rate(batch.physical_states)
    out = []
    for start in range(0, n_seeds, seed_batch):
        n = min(seed_batch, n_seeds - start)
        frames = backbone.stream(
            batch.slot.repeat(n),
            z.repeat(n, 1, 1, 1),
            states.repeat(n, 1, 1),
            t_ctx,
            teacher_video=True,
            teacher_state=False,
            n_steps=n_steps or model.config.n_sampling_steps,
            schedule_type=model.config.schedule_type,
            noise_level=noise_level,
            state_noise_level=state_noise_level,
            map_id=None if batch.map_id is None else batch.map_id.repeat(n),
            actions=None if batch.actions is None else stack_action_tensors([batch.actions] * n),
            blind_state=condition == "blind",
        )
        generated = [raw for _, raw in frames]
        out.append(torch.cat([states[:, :t_ctx].repeat(n, 1, 1), *generated], dim=1))
        logger.info(f"{condition}: seeds {start + 1}-{start + n}/{n_seeds}")
    return torch.cat(out).float()


def summarise(samples: np.ndarray, truth: np.ndarray, names: list[str], slot: int, t0: int):
    """Mean ground-plane spread (std over seeds) and RMS error per entity group, generated frames
    only, with same-team slots matched to the truth -- the numbers to eyeball in the log."""
    cols = [[names.index(f"cars.{i}.location.{c}") for c in "xy"] for i in range(N_CARS)]
    cars = np.stack([samples[..., c] for c in cols], axis=-2)[:, t0:]  # (S, T, cars, 2)
    true = np.stack([truth[..., c] for c in cols], axis=-2)[t0:]  # (T, cars, 2)
    teams = np.round([truth[0, names.index(f"cars.{i}.team")] for i in range(N_CARS)])
    cars = np.stack([match_identities(cars[:, t], true[t], teams, slot) for t in range(len(true))], 1)  # fmt: skip
    spread = np.hypot(*cars.std(axis=0).transpose(2, 0, 1))  # (T, cars)
    error = np.sqrt(((cars - true[None]) ** 2).sum(-1).mean(0))  # (T, cars)
    others = [i for i in range(N_CARS) if i != slot]
    return {
        "ego_spread_uu": float(spread[:, slot].mean()),
        "others_spread_uu": float(spread[:, others].mean()),
        "ego_rms_error_uu": float(error[:, slot].mean()),
        "others_rms_error_uu": float(error[:, others].mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--conditions", nargs="+", default=["blind"], help=f"of {CONDITIONS}")
    parser.add_argument("--n-context", type=int, default=80, help="prompt, video frames")
    parser.add_argument("--n-generate", type=int, default=400, help="read-out, video frames")
    parser.add_argument("--n-seeds", type=int, default=10, help="posterior samples per frame")
    parser.add_argument("--seed-batch", type=int, default=10, help="seeds per forward batch")
    parser.add_argument("--n-clips", type=int, default=8, help="clips in total, over all ranks")
    parser.add_argument("--n-steps", type=int, default=None, help="default: the model's own")
    # The paper's cache re-noise levels (Appendix I). The video is teacher-forced, so its level
    # does nothing; the state's matters only to `sighted`.
    parser.add_argument("--noise-level", type=float, default=0.0)
    parser.add_argument("--state-noise-level", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    # `--conditions blind sighted` or, from a launcher, `--conditions "blind sighted"`.
    args.conditions = [c for item in args.conditions for c in item.split()]
    assert set(args.conditions) <= set(CONDITIONS), f"conditions must be of {CONDITIONS}"

    settings = set_up_distributed() if "LOCAL_RANK" in os.environ else get_distributed_settings()
    device = (
        torch.device("cuda", settings.device) if torch.cuda.is_available() else torch.device("cpu")
    )
    torch.manual_seed(args.seed + settings.rank)

    checkpoint = resolve_checkpoint(args.checkpoint)
    config_path = _find_config(checkpoint)
    assert config_path is not None, f"no run config above {checkpoint}"
    cfg = OmegaConf.load(config_path)
    model = DualStreamModel.load_from_checkpoint(checkpoint, device=device)
    model.eval()
    names = list(model.backbone.spec.field_names)
    state_fps = model.config.fps // model.temporal_downsampling
    td = model.temporal_downsampling

    out_dir = Path(args.out_dir)
    my_clips = range(settings.rank, args.n_clips, settings.world_size)
    for index in my_clips:
        clip_seed = args.seed + index
        name = f"clip{clip_seed}"
        batch = model.preprocess_batch(
            clip_batch(cfg, args.n_context + args.n_generate, clip_seed).to(device)
        )
        truth = model.latent_rate(batch.physical_states)[0].float().cpu().numpy()
        slot = int(batch.slot[0])
        for condition in args.conditions:
            logger.info(f"rank {settings.rank}: === {name} {condition} ===")
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                samples = posterior_samples(
                    model,
                    batch,
                    args.n_context,
                    args.n_seeds,
                    args.seed_batch,
                    condition,
                    args.n_steps,
                    args.noise_level,
                    args.state_noise_level,
                )
            samples_np = samples.cpu().numpy()
            t_ctx = args.n_context // td
            summary = summarise(samples_np, truth, names, slot, t_ctx)
            # The control that has to hold before anything downstream means anything: the ego
            # spread must stay in the tens of uu. A wide posterior everywhere would say the state
            # flow is undertrained, not that the information is missing.
            logger.info(f"rank {settings.rank}: {name} {condition} {json.dumps(summary)}")

            cond_dir = out_dir / condition
            cond_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cond_dir / f"{name}.npz",
                truth=truth.astype(np.float32),
                # The streaming read-out has no separate reference pass; the first sample is it.
                reference=samples_np[0].astype(np.float32),
                samples=samples_np.astype(np.float32),
                field_names=np.array(names),
                slot=np.int32(slot),
                n_players=np.int32(model.config.n_players),
                n_context=np.int32(t_ctx),
                fps=np.int32(state_fps),
                map_id=np.int32(-1 if batch.map_id is None else int(batch.map_id[0])),
                maps=np.array(list(cfg.dataset.maps)),
                clip_seed=np.int32(clip_seed),
            )
            meta = {
                "clip": name,
                "condition": condition,
                "checkpoint": str(checkpoint),
                "rank": settings.rank,
                "world_size": settings.world_size,
                "n_seeds": args.n_seeds,
                "n_context_states": t_ctx,
                "state_fps": state_fps,
                "noise_level": args.noise_level,
                "state_noise_level": args.state_noise_level,
            }
            (cond_dir / f"{name}.json").write_text(json.dumps(meta | summary, indent=2) + "\n")
            # The pixels the read-out saw, one frame per state frame (the first video frame of
            # each latent, the frame `latent_rate` keeps).
            frames = batch.video[0, ::td].permute(0, 2, 3, 1).cpu().numpy()
            encode_mp4(frames, cond_dir / f"{name}_video.mp4", state_fps)

    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
