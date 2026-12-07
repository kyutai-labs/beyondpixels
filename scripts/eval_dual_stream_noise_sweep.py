"""Rollout metrics of one dual-stream checkpoint over a grid of (noise_level, state_noise_level).

Runs the training-time rollout pass (`train_dual_stream.rollout_metrics`, whose image metrics
and state errors are `neural_renderer.metrics.RolloutImageMetrics` and
`training.validation.state_metrics`) once per grid point, under the protocol every video model's
eval shares (`neural_renderer.metrics.eval_config`: the release renderer config's data and
metrics sections, `--metrics` overrides on top) and on its fixed clip list (`--clips`: `test`,
the paper's 240 test windows, or `val`, the held-out windows the cache re-noise level is chosen
on). The run's own config must agree with the protocol on the data (asserted); its rollout
settings are replaced by the protocol's. Sampling is seeded per global batch of the clip list
(`neural_renderer.metrics.RecordedClips`), afresh at every point, so every point sees the same
clips and the same noise, at any world size that divides the batches. Appends one JSON line per (mode, point)
to `--output`, with the seed and the clips scored. Points already in the file are skipped, so a
killed job can be resubmitted as is.

    torchrun --nproc_per_node=8 scripts/eval_dual_stream_noise_sweep.py \
        --checkpoint <run>/checkpoint-150000/checkpoint.pth --output <file>.jsonl
"""

import argparse
import itertools
import json
import logging
from pathlib import Path

import torch
from omegaconf import OmegaConf
from rich.logging import RichHandler
from train_dual_stream import rollout_metrics, trained_modes

from data.batch import Batch
from data.physical_states import PhysicalStateSpec
from dual_stream.data import canonical_states
from dual_stream.model import DualStreamModel, _find_config
from neural_renderer.metrics import (
    RecordedClips,
    check_protocol,
    create_metrics_dataloader,
    eval_config,
)
from training.checkpoints import resolve_checkpoint
from training.distributed_utils import set_up_distributed

logging.basicConfig(format="%(message)s", datefmt="[%X]", handlers=[RichHandler()])
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--noise-levels", nargs="+", default=["0.0", "0.3", "0.6", "0.9"])
    parser.add_argument("--state-noise-levels", nargs="+", default=None)
    parser.add_argument("--clips", default="test", help="clip list: test, val or a JSON path")
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="sampling seed; global batch b samples under batch_seed(seed, b)",
    )
    parser.add_argument(
        "--metrics", nargs="+", default=[], help="overrides of the protocol's metrics, k=v"
    )
    parser.add_argument("--n-steps", type=int, default=None, help="Denoising steps per frame")
    parser.add_argument("--cfg-scale", type=float, default=None, help="State guidance scale")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument(
        "--decoder-checkpoint", default=None, help="Decode with this codec checkpoint's decoder"
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="hydra override of the eval protocol (repeat it), e.g. dataset=vizdoom_v1: "
        "sweeps/vizdoom/_vizdoom.py PROTOCOL",
    )
    args = parser.parse_args()
    # A launcher may hand the overrides over as one quoted string.
    args.metrics = [kv for item in args.metrics for kv in item.split()]
    args.noise_levels = _levels(args.noise_levels)
    args.state_noise_levels = args.state_noise_levels and _levels(args.state_noise_levels)
    # A checkpoint directory (or a run dir) as well as a checkpoint.pth.
    args.checkpoint = str(resolve_checkpoint(args.checkpoint))
    state_noise_levels = args.state_noise_levels or args.noise_levels

    settings = set_up_distributed()
    device = settings.device
    logging.getLogger().setLevel(logging.INFO if settings.is_main_process else logging.WARNING)

    config_path = _find_config(args.checkpoint)
    assert config_path is not None, f"no run config above {args.checkpoint}"
    cfg = OmegaConf.load(config_path)
    protocol = eval_config(args.clips, [f"metrics.{kv}" for kv in args.metrics] + args.override)
    check_protocol(protocol, cfg)
    cfg.metrics = OmegaConf.merge(cfg.metrics, protocol.metrics)
    architecture = cfg.model.architecture.config
    conditioned = architecture.get("action_conditioning", "none") != "none"
    quat_groups = PhysicalStateSpec(
        tuple(architecture.exclude_physical_states), schema=architecture.get("state_schema")
    ).quaternion_index_groups()

    model = DualStreamModel.load_from_checkpoint(
        args.checkpoint, device=torch.device("cuda", torch.cuda.current_device())
    )
    if args.decoder_checkpoint:
        from fid_diag_sampling import swap_decoder

        swap_decoder(model.codec, args.decoder_checkpoint)
    model.eval()
    if args.n_steps is not None:
        model.config.n_sampling_steps = args.n_steps
    if args.cfg_scale is not None:
        model.config.cfg_scale = args.cfg_scale
    if not args.no_compile:
        model.codec.encode = torch.compile(model.codec.encode)
        model.backbone.forward_streaming = torch.compile(
            model.backbone.forward_streaming, dynamic=True
        )

    metrics_dataloader = create_metrics_dataloader(
        protocol,
        architecture.fps,
        architecture.exclude_physical_states,
        (architecture.actions if conditioned else protocol.dataset.actions).valid_keys,
    )

    def as_trained(batch: Batch) -> Batch:
        """The clip in the model's training conventions: canonical quaternion tracks, and the
        ego actions only for a model that reads them (`dual_stream.data.ClipLoader`)."""
        batch.physical_states = canonical_states(batch.physical_states, quat_groups)
        batch.actions = batch.actions if conditioned else None
        return batch

    output = Path(args.output)
    done = set()
    if output.exists():
        for line in output.read_text().splitlines():
            row = json.loads(line)
            done.add((row["mode"], row["noise_level"], row["state_noise_level"]))
    # A sweep over sampler settings writes one file per setting (its own run dir), so the done
    # set above, keyed on the noise point only, never mixes two settings.

    meta = {
        "checkpoint": str(args.checkpoint),
        "step": model.info_from_checkpoint.get("iter_num"),
        "wandb_run_id": (config_path.parent / "wandb_run_id.txt").read_text().strip()
        if (config_path.parent / "wandb_run_id.txt").exists()
        else None,
        "wandb_name": cfg.wandb.name,
        "world_size": settings.world_size,
        "seed": args.seed,
        "decoder": args.decoder_checkpoint,
        "n_sampling_steps": model.config.n_sampling_steps,
        "cfg_scale": model.config.cfg_scale,
        "protocol": OmegaConf.to_container(protocol.metrics, resolve=True),
    }
    for mode in trained_modes(cfg, cfg.metrics.rollout_modes):
        assert mode != "predict_video", "the state noise level does nothing under predict_video"
        for noise_level, state_noise_level in itertools.product(
            args.noise_levels, state_noise_levels
        ):
            if (mode, noise_level, state_noise_level) in done:
                logger.info(f"Skipping {mode} ({noise_level}, {state_noise_level}): already done")
                continue
            model.config.noise_level = noise_level
            model.config.state_noise_level = state_noise_level
            # Same clips (fresh dataloader iterator) and same sampling noise at every grid point.
            clips = RecordedClips(metrics_dataloader, args.seed)
            batches = (as_trained(batch) for batch, _ in clips)
            metrics = rollout_metrics(cfg, device, model, batches, mode)
            scored = clips.gathered()
            if settings.is_main_process:
                row = (
                    meta
                    | {
                        "mode": mode,
                        "noise_level": noise_level,
                        "state_noise_level": state_noise_level,
                        "clips": scored,
                    }
                    | metrics
                )
                logger.info(json.dumps(row))
                with output.open("a") as f:
                    f.write(json.dumps(row) + "\n")
            torch.distributed.barrier()

    torch.distributed.destroy_process_group()


def _levels(items: list[str]) -> list[float | None]:
    """Noise levels from `--x 0 0.3` or `--x "0 0.3"` alike. `reuse` (None) caches the
    sampler's last step as it is instead of re-noising the finished frame; it only takes
    effect when both streams ask for it."""
    return [
        None if v.lower() in ("reuse", "none") else float(v) for item in items for v in item.split()
    ]


if __name__ == "__main__":
    main()
