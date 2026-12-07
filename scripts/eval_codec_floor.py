"""The visual-quality floor every Table 1 model shares: the frozen codec's own reconstruction of
the real test clips, scored exactly like a rollout (`RolloutImageMetrics` on the generated span,
frames rollout_context: of the protocol's 240 test clips). A model whose gFID sits close to this
is limited by the codec's decoder, not by its generator.

Two decodes: `whole` (the clip encoded and decoded in one call, the best the codec can do) and
`window` (each frame decoded from the last `decoder_context` latents only, the streamed decode
every rollout serves with). Any DualStreamModel checkpoint provides the codec (they all share it).

    torchrun --nproc_per_node=8 scripts/eval_codec_floor.py --checkpoint <dswm run> --output <file>.jsonl
"""

import argparse
import json
import logging
from pathlib import Path

import torch
import tqdm
from omegaconf import OmegaConf
from rich.logging import RichHandler
from train_dual_stream import _decoder_context

from dual_stream.model import DualStreamModel, _find_config
from neural_renderer.metrics import (
    RecordedClips,
    RolloutImageMetrics,
    create_metrics_dataloader,
    eval_config,
    metrics_batches,
)
from training.checkpoints import resolve_checkpoint
from training.distributed_utils import set_up_distributed

logging.basicConfig(format="%(message)s", datefmt="[%X]", handlers=[RichHandler()])
logger = logging.getLogger(__name__)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--decode", choices=("whole", "window"), default="whole")
    ap.add_argument(
        "--override",
        action="append",
        default=[],
        help="hydra override of the eval protocol (repeat it), e.g. dataset=vizdoom_v1: "
        "sweeps/vizdoom/_vizdoom.py PROTOCOL",
    )
    ap.add_argument("--clips", default="test", help="clip list: test, val or a JSON path")
    ap.add_argument("--decoder-context", type=int, default=None, help="Window length, latents")
    ap.add_argument("--decoder-checkpoint", default=None, help="Decode with this codec's decoder")
    ap.add_argument("--dump-dir", default=None, help="Save per-frame metric features here")
    args = ap.parse_args()
    args.checkpoint = str(resolve_checkpoint(args.checkpoint))
    if args.dump_dir is not None:
        import neural_renderer.metrics as metrics_module

        metrics_module.DUMP_DIR = Path(args.dump_dir)
    settings = set_up_distributed()
    device = settings.device
    logging.getLogger().setLevel(logging.INFO if settings.is_main_process else logging.WARNING)

    cfg = OmegaConf.load(_find_config(args.checkpoint))
    protocol = eval_config(args.clips, args.override)
    cfg.metrics = OmegaConf.merge(cfg.metrics, protocol.metrics)
    arch = cfg.model.architecture.config
    model = DualStreamModel.load_from_checkpoint(
        args.checkpoint, device=torch.device("cuda", torch.cuda.current_device())
    )
    if args.decoder_checkpoint:
        from fid_diag_sampling import swap_decoder

        swap_decoder(model.codec, args.decoder_checkpoint)
    model.eval()
    loader = create_metrics_dataloader(
        protocol, arch.fps, arch.exclude_physical_states, protocol.dataset.actions.valid_keys
    )
    n_ctx = int(cfg.metrics.rollout_context)
    ctx = args.decoder_context or _decoder_context(cfg) or 16
    td = model.temporal_downsampling
    metrics = RolloutImageMetrics(device)
    clips = RecordedClips(loader, 0)
    for _ in tqdm.trange(
        metrics_batches(cfg, settings.world_size), disable=not settings.is_main_process
    ):
        batch, _ = next(clips)
        batch = model.preprocess_batch(batch.to(device))
        recs = []
        with torch.no_grad():
            for i in range(batch.video.shape[0]):
                z = model.encode_frames(batch.video[i : i + 1])
                if args.decode == "whole":
                    recs.append(model._decode_latents(z))
                else:
                    frames = [model._decode_latents(z[:, : n_ctx // td])]
                    for t in range(n_ctx // td, z.shape[1]):
                        frames.append(
                            model._decode_latents(z[:, max(0, t + 1 - ctx) : t + 1])[:, -td:]
                        )
                    recs.append(torch.cat(frames, dim=1))
        rec = torch.cat(recs)[:, : batch.video.shape[1]]
        metrics.update(rec[:, n_ctx:].float(), (batch.video[:, n_ctx:].float() / 255.0).to(device))
    result = metrics.compute()
    scored = clips.gathered()
    if settings.is_main_process:
        row = {
            "checkpoint": args.checkpoint,
            "decode": args.decode,
            "clips": args.clips,
            "decoder": args.decoder_checkpoint,
            "decoder_context": ctx,
            "n_clips": len(scored),
        } | {k: float(v) for k, v in result.items()}
        logger.info(json.dumps(row))
        with Path(args.output).open("a") as f:
            f.write(json.dumps(row) + "\n")
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
