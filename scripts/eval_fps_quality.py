"""Appendix H.2: one frame-rate arm's open-loop state quality at matched SECONDS.

    torchrun --nproc_per_node=8 scripts/eval_fps_quality.py --checkpoint <arm>/checkpoint-50000 \\
        --arm f60_ctx4s --clip-index <fps10 mix>/test_index.json \\
        --drift-stats <fps10 mix>/physical_state_stats.safetensors \\
        --output-json <dir>/fps_quality.json

Every arm of sweeps/paper/appf2_fps.py is handed the SAME clip list, built from the 10 fps test
index (physical_world_model.fps_quality): a clip is a match and the 10 fps index j0 of its first
generated frame. This arm reads the same match out of its own rate's test split, prompts with its
own trained context ending at that instant (`metrics.rollout_context` frames: 4 s for the main
arms, 1.33 s / 12 s for the two context controls), rolls out `--horizon-seconds` of play with all
four seats replaying their recorded keys while only the ego car's are conditioned (the serving
setting, as in eval_physical_wm_metrics.py), and decimates the rollout back to 10 fps.

Scored on the decimated frames, so every arm is measured at the same instants against
byte-identical ground truth, at the 1 s window ending at each of 1 / 5 / 10 / 30 s:

    l2_drift          the old table's metric, in ONE drift space for every arm (--drift-stats)
    state_error_metrics (physical_world_model.renderer_eval): position error of the ego car, the
                      others and the ball (uu), RMSE per state family, discrete-flag accuracy

The one-step error at the arm's own step is written alongside, labelled with its step: it is
not a cross-rate quantity (one step is 100 ms at 10 fps and 17 ms at 60).

Writes per-clip values (keyed by clip identity, so scripts/figures/appf2_fps.py can pair arms
clip by clip) and their bootstrap means.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from physical_world_model import fps_quality as fq
from physical_world_model.model import PhysicalWorldModel, _find_config
from physical_world_model.renderer_eval import state_error_metrics
from training.checkpoints import resolve_checkpoint
from training.distributed_utils import set_up_distributed

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("eval_fps_quality")


def score_clip(gen, gt, wm, ego_slot: int, space, base_offsets) -> dict[str, dict[str, float]]:
    """{metric: {horizon: value}} for one clip; gen/gt (H, D) raw at the arm's native rate."""
    gen_b, gt_b = gen[base_offsets], gt[base_offsets]  # (H_10fps, D), on the model's device
    drift = fq.l2_drift(gen_b.double().cpu().numpy(), gt_b.double().cpu().numpy(), space)
    out: dict[str, dict[str, float]] = {"l2_drift": {}}
    slot = torch.tensor([ego_slot])
    for h in fq.HORIZONS_S:
        window = fq.horizon_window(h)
        key = f"{h:g}s"
        out["l2_drift"][key] = float(drift[window].mean())
        metrics = state_error_metrics(gen_b[None, window], gt_b[None, window], wm, slot)
        for name, value in metrics.items():
            out.setdefault(name, {})[key] = float(value)
    out["l2_drift"]["cumulative"] = float(drift.mean())
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--clip-index", required=True, help="The 10 fps test index the clips come from")
    ap.add_argument("--drift-stats", required=True, help="The ONE stats file of the drift space")
    ap.add_argument("--index", default=None, help="This arm's test index (default: its own)")
    ap.add_argument("--n-clips", type=int, default=64)
    ap.add_argument("--horizon-seconds", type=float, default=30.0)
    ap.add_argument("--max-context-seconds", type=float, default=12.0,
                    help="The longest prompt of any arm compared: the clips leave room for it")  # fmt: skip
    ap.add_argument("--clip-seed", type=int, default=20260926)
    ap.add_argument("--batch-clips", type=int, default=4)
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()

    if torch.cuda.is_available():
        settings = set_up_distributed()
        rank, world = settings.rank, settings.world_size
        device = torch.device("cuda", settings.device)
    else:  # a CPU smoke test: one process, no process group
        rank, world, device = 0, 1, torch.device("cpu")

    path = resolve_checkpoint(args.checkpoint)
    wm = PhysicalWorldModel.load_from_checkpoint(path, device=device).eval()
    config_path = _find_config(path)
    assert config_path is not None, f"no training config next to {path}"
    cfg = OmegaConf.load(config_path)
    fps = int(wm.config.fps)
    context = int(cfg.metrics.rollout_context)
    horizon = fq.frames_for(args.horizon_seconds, fps)
    assert context / fps <= args.max_context_seconds + 1e-9, (
        f"{args.arm}: a {context / fps:.2f} s prompt does not fit clips built for "
        f"{args.max_context_seconds} s"
    )
    valid_keys = list(cfg.dataset.actions.valid_keys)
    index = args.index or str(cfg.dataset.test_webdataset_index)
    matches = fq.index_matches(index)
    if rank == 0:
        logger.info(f"{args.arm}: {fps} fps, prompt {context} f ({context / fps:.2f} s), "
                    f"horizon {horizon} f ({args.horizon_seconds} s), index {index}")  # fmt: skip

    clips = fq.build_clip_list(
        args.clip_index,
        args.n_clips,
        args.horizon_seconds,
        args.max_context_seconds,
        args.clip_seed,
    )
    mine = clips[rank::world]
    flag_mask = wm.flag_mask.cpu().numpy()
    space = fq.drift_space(args.drift_stats, wm.model_spec.field_names, flag_mask)

    results: dict[str, dict] = {}
    checksums: dict[str, float] = {}
    positions = torch.tensor(
        sorted(c for group in wm.position_groups for c in group), device=device
    )
    for start in range(0, len(mine), args.batch_clips):
        group = mine[start : start + args.batch_clips]
        states, presses, offsets = [], [], []
        for clip in group:
            match = matches[(clip.source, clip.match_id)]
            s, p = fq.read_match(index, match, valid_keys, wm.config.exclude_physical_states)
            g0 = clip.start_frame(fps)
            begin, end = g0 - context, g0 + horizon
            assert begin >= 0 and end <= s.shape[0], (clip, begin, end, s.shape[0])
            states.append(s[begin:end])
            presses.append(p[:, begin:end])
            offsets.append(fq.decimation_offsets(g0, horizon, fps))
        assert all(np.array_equal(o, offsets[0]) for o in offsets)
        raw, valid, actions, conditioned = fq.model_inputs(
            wm, torch.stack(states).to(device), torch.stack(presses).to(device)
        )
        assert valid.all(), f"NaN frames in {[c.as_dict() for c in group]}"
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            pred = wm.rollout_states(raw, valid, actions, context, conditioned=conditioned)
        gen, gt = pred[:, context:].float(), raw[:, context:].float()
        ego = conditioned.float().argmax(-1).cpu()  # the conditioned car is the ego
        base = torch.from_numpy(offsets[0]).to(device)
        for i, clip in enumerate(group):
            scored = score_clip(gen[i], gt[i], wm, int(ego[i]), space, base)
            first = (gen[i, 0].double().cpu().numpy(), gt[i, 0].double().cpu().numpy())
            one_step = fq.l2_drift(*first, space)
            scored["one_step_l2_drift"] = {"native": float(one_step)}
            results[fq.clip_id(clip.as_dict())] = scored
            # The decimated ground truth must be the same numbers for every arm (the gate in
            # scripts/figures/appf2_fps.py): positions are copied, never re-signed.
            truth = gt[i][base][:, positions].double().abs().sum()
            checksums[fq.clip_id(clip.as_dict())] = float(truth)
        logger.info(f"rank {rank}: {start + len(group)}/{len(mine)} clips")

    gathered: list = [None] * world
    if dist.is_initialized():
        dist.all_gather_object(gathered, (results, checksums))
    else:
        gathered = [(results, checksums)]
    if rank == 0:
        per_clip = {k: v for part, _ in gathered for k, v in part.items()}
        gt_checksum = {k: v for _, part in gathered for k, v in part.items()}
        assert len(per_clip) == len(clips), (len(per_clip), len(clips))
        summary: dict[str, dict] = {}
        for metric in next(iter(per_clip.values())):
            for key in next(iter(per_clip.values()))[metric]:
                mean, lo, hi = fq.bootstrap_ci([per_clip[c][metric][key] for c in per_clip])
                summary.setdefault(metric, {})[key] = {"mean": mean, "ci_lo": lo, "ci_hi": hi}
        out = {
            "arm": args.arm,
            "checkpoint": str(path),
            "fps": fps,
            "context_frames": context,
            "context_seconds": context / fps,
            "horizon_seconds": args.horizon_seconds,
            "base_rate": fq.BASE_RATE,
            "horizons_s": list(fq.HORIZONS_S),
            "one_step_ms": 1000.0 / fps,
            "test_index": index,
            "clip_index": args.clip_index,
            "drift_stats": args.drift_stats,
            "n_clips": len(per_clip),
            "summary": summary,
            "per_clip": per_clip,
            "gt_position_checksum": gt_checksum,
        }
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(out, indent=1, sort_keys=True))
        logger.info(f"wrote {args.output_json}")
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
