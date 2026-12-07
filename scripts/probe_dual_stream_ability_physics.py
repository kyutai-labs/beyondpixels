"""App. H.3: did the mix arms learn MAGNET and HOVER *correctly*, and does it reach the video?

`probe_dual_stream_abilities.py` shows a model moves when the key is deleted. This asks whether
it moves the right way, with `_ability_physics.readouts` (ball pulled toward the ego car; ego car
held up in the air), and has two modes:

`--mode rolesynth`: the probe's protocol (held-out RoLeSynth duel windows, 2 s context, 2 s
  state-only rollout, video absent) at several sampling seeds. Each readout is computed on the
  engine's ground truth and on the model's rollout of the same window, with the key, with the
  key deleted from the generated span, and on control windows. Correct = the keyed rollout's
  readout matches the engine's; the key-deleted one matches the no-ability physics.

`--mode video`: Table 1's paired test clips (Rocket Science, which never shows either ability)
  in joint mode (video and states generated together, state re-noise 0.3, frame re-noise 0).
  4 s of context, 2 s generated, rolled out three times under the same noise: the recorded keys
  (`none`), plus MagnetKey held for the first 1 s of the generated span (`magnet`, one engine
  activation), plus HoverKey held for the whole 2 s (`hover`, under one 2.5 s activation). The
  state stream gets the readouts; the pixels get the ball detector (`_ball_tracker.py`, weakly
  trained on the ego ball-cam projection of the recorded ball): where the tracker puts the ball
  in the generated frames, against where the model's own states project it. MAGNET in the video
  = the tracked ball moves the way the state stream's pull says it should. HOVER has no cheap
  pixel readout here (the ball cam follows the car), so it is read from the states only.

    torchrun --nproc_per_node=8 scripts/probe_dual_stream_ability_physics.py --mode video \\
        --checkpoint <arm>/checkpoint-200000 --label paired_states --seed 0 --output-dir out/
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import logging
import os
from pathlib import Path

import _ability_physics as ap
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from _ball_tracker import BallNet, detect, project_ball
from _ball_tracker import H as TRACK_H
from _ball_tracker import W as TRACK_W
from omegaconf import OmegaConf
from probe_dual_stream_abilities import collect_windows, load, seeded, zero_key

from data.actions import stack_action_tensors
from data.physical_states import N_CARS
from dual_stream.data import canonical_states, create_clip_dataloader
from dual_stream.model import _find_config
from neural_renderer.metrics import (
    RecordedClips,
    amp_context,
    check_protocol,
    create_metrics_dataloader,
    eval_config,
)
from training.checkpoints import resolve_checkpoint
from training.distributed_utils import set_up_distributed
from training.hub import resolve_path

logging.basicConfig(format="%(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)

#: The released engine-v7 prompt duels: rolesynth/ability_{magnet,hover}_duel (magnet_duel /
#: hover_duel profiles, as the App. H.3 models trained on, though those used the older v2 data).
MIXES = f"{os.environ.get('DATA_ROOT', 'data')}/rolesynth"
ABILITIES = {"magnet": "MagnetKey", "hover": "HoverKey"}
#: The released pixel ball detector (training.hub: $CKPT_ROOT, else downloaded from the Hub).
TRACKER = "hf:ball_tracker.pt"
READOUTS = ("magnet_cos", "approach_speed", "dist_change", "ego_z", "ego_abs_vz")
#: The engine only pulls a ball within `magnet_range_uu` of the car.
MAGNET_RANGE = 1600.0


def gathered(local: list) -> list:
    if not dist.is_initialized():
        return list(local)
    buckets: list = [None] * dist.get_world_size()
    dist.all_gather_object(buckets, local)
    return [x for bucket in buckets for x in bucket]


def gather_arrays(local: dict[str, list[np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate(gathered(v)) for k, v in local.items()}


# --- rolesynth -------------------------------------------------------------------------------


@torch.no_grad()
def rollout_states(loaded, windows, actions, n_ctx_latent, chunk, seed, device) -> np.ndarray:
    """`probe_dual_stream_abilities.rollout_errors`' state-only rollout, returning the states."""
    model, backbone = loaded.model, loaded.model.backbone
    out = []
    for start in range(0, len(windows), chunk):
        part = windows[start : start + chunk]
        states = model.latent_rate(torch.cat([w.physical_states for w in part]).to(device))
        slot = torch.cat([w.slot for w in part]).to(device)
        map_id = torch.cat([w.map_id for w in part]).to(device)
        acts = stack_action_tensors(actions[start : start + chunk]).to(device)
        z = torch.zeros(len(part), states.shape[1], backbone.n_tokens, backbone.latent_dim)
        with seeded(seed), torch.autocast("cuda", dtype=torch.bfloat16):
            _, pred = backbone.sample_streaming(
                slot,
                z.to(device),
                states,
                n_ctx_latent,
                teacher_video=False,
                teacher_state=False,
                map_id=map_id,
                actions=acts,
                absent_video=True,
                **model._stream_kwargs(None),
            )
        out.append(pred.float().cpu().numpy())
    return np.concatenate(out)


def run_rolesynth(args, settings, device) -> dict:
    loaded = load(args.checkpoint, device, "none")
    maps = list(loaded.cfg.dataset.maps)
    td = loaded.model.temporal_downsampling
    fps = loaded.fps
    n_context, window = 2 * fps, 4 * fps
    n_ctx_latent = n_context // td
    hz = fps / td
    names = loaded.field_names
    report = {}
    for ability, key in ABILITIES.items():
        col = loaded.key_column(key)
        loader = create_clip_dataloader(
            index_path=f"{MIXES}/ability_{ability}_duel/test.json",
            batch_size=8,
            seed=1234 + 7 * settings.rank,
            clip_length=window,
            clips_per_recording=8,
            exclude_physical_states=list(
                loaded.cfg.model.architecture.config.exclude_physical_states
            ),
            omit_replays=False,
            action_keys=loaded.valid_keys,
            target_fps=fps,
            shuffle_buffer_size=16,
            max_concurrent_threads=1,
            num_workers=4,
            modality="state_only",
        )
        per_rank = -(-args.n_per_class // settings.world_size)
        abil, ctrl = collect_windows(loader, col, n_context, per_rank, 2000, maps.index("rlsynth"))
        n = min(len(abil), len(ctrl))
        abil, ctrl = abil[:n], ctrl[:n]  # equal per rank, so every rank runs the same chunks
        held = ap.held_at_rate(
            torch.cat([w.actions.key_presses[..., col] for w in abil]).numpy(), td
        )
        truth_a = torch.cat([w.physical_states for w in abil])[:, ::td].numpy()
        truth_c = torch.cat([w.physical_states for w in ctrl])[:, ::td].numpy()
        slot_a = torch.cat([w.slot for w in abil]).numpy()
        slot_c = torch.cat([w.slot for w in ctrl]).numpy()
        local: dict[str, list] = {
            "held": [held],
            "slot_a": [slot_a],
            "slot_c": [slot_c],
            "truth_a": [truth_a],
            "truth_c": [truth_c],
        }
        acts = [w.actions for w in abil]
        for seed in args.seeds:
            local[f"key_s{seed}"] = [
                rollout_states(loaded, abil, acts, n_ctx_latent, 8, seed, device)
            ]
            zeroed = [zero_key(a, col, n_context) for a in acts]
            local[f"zeroed_s{seed}"] = [
                rollout_states(loaded, abil, zeroed, n_ctx_latent, 8, seed, device)
            ]
            local[f"control_s{seed}"] = [
                rollout_states(
                    loaded, ctrl, [w.actions for w in ctrl], n_ctx_latent, 8, seed, device
                )
            ]
        arrays = gather_arrays(local)
        if not settings.is_main_process:
            continue

        def read(states, slot, mask):
            return ap.readouts(states, slot, mask, n_ctx_latent, hz, names, N_CARS)

        def err(pred, truth):
            b_i, c_i = ap.indices(names, N_CARS)
            t = np.nan_to_num(truth)
            ball = np.linalg.norm(
                pred[:, n_ctx_latent:, b_i] - t[:, n_ctx_latent:, b_i], axis=-1
            ).mean(-1)
            return ball

        held, sa, sc = arrays["held"], arrays["slot_a"], arrays["slot_c"]
        gt = read(arrays["truth_a"], sa, held)
        gt_c = read(arrays["truth_c"], sc, np.ones(arrays["truth_c"].shape[:2], bool))
        entry = {
            "n_windows": int(len(sa)),
            "gt": {k: ap.stats(gt[k]) for k in READOUTS},
            "gt_control": {k: ap.stats(gt_c[k]) for k in READOUTS},
            "seeds": {},
        }
        for seed in args.seeds:
            key_r = read(arrays[f"key_s{seed}"], sa, held)
            zero_r = read(arrays[f"zeroed_s{seed}"], sa, held)
            ctrl_r = read(
                arrays[f"control_s{seed}"], sc, np.ones(arrays[f"control_s{seed}"].shape[:2], bool)
            )
            entry["seeds"][seed] = {
                "key": {k: ap.stats(key_r[k]) for k in READOUTS},
                "zeroed": {k: ap.stats(zero_r[k]) for k in READOUTS},
                "control": {k: ap.stats(ctrl_r[k]) for k in READOUTS},
                # Correct: key - GT ~ 0. Learned as an action: key - zeroed in GT's direction.
                "key_minus_gt": {k: ap.paired(key_r[k], gt[k]) for k in READOUTS},
                "key_minus_zeroed": {k: ap.paired(key_r[k], zero_r[k]) for k in READOUTS},
                "per_window_corr_with_gt": {k: _corr(key_r[k], gt[k]) for k in READOUTS},
                "ball_err_key": ap.stats(err(arrays[f"key_s{seed}"], arrays["truth_a"])),
                "ball_err_control": ap.stats(err(arrays[f"control_s{seed}"], arrays["truth_c"])),
            }
        report[ability] = entry
        logger.info(f"[{args.label}] {ability}: GT " + _fmt(entry["gt"]))
        for seed, e in entry["seeds"].items():
            logger.info(f"   seed {seed} key    " + _fmt(e["key"]))
            logger.info(f"   seed {seed} zeroed " + _fmt(e["zeroed"]))
    return report


def _corr(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else float("nan")


def _fmt(s: dict) -> str:
    return "  ".join(f"{k} {v['mean']:8.2f}" for k, v in s.items())


# --- video -----------------------------------------------------------------------------------


def to_uint8(video: torch.Tensor) -> torch.Tensor:
    """A decoded rollout (b, t, 3, H, W) in [0, 1] -> the uint8 frames the tracker trained on."""
    if video.dtype == torch.uint8:
        return video
    return (video.float().clamp(0, 1) * 255).round().to(torch.uint8)


def track(tracker, video: torch.Tensor) -> np.ndarray:
    """(b, t, 3, H, W) uint8 -> (b, t, 3) = tracked x, y, score in 512x288 pixels."""
    b, t = video.shape[:2]
    frames = video.flatten(0, 1).float()
    if frames.shape[-2:] != (TRACK_H, TRACK_W):
        frames = F.interpolate(
            frames, size=(TRACK_H, TRACK_W), mode="bilinear", align_corners=False
        )
    out = []
    for i in range(0, frames.shape[0], 64):
        x, y, s = detect(tracker, frames[i : i + 64])
        out.append(torch.stack([x, y, s], -1))
    return torch.cat(out).view(b, t, 3).float().cpu().numpy()


def run_video(args, settings, device) -> dict:
    checkpoint = resolve_checkpoint(args.checkpoint)
    loaded = load(args.checkpoint, device, "checkpoint")
    model = loaded.model
    model.config.noise_level, model.config.state_noise_level = 0.0, args.state_noise_level
    td = model.temporal_downsampling
    fps = loaded.fps
    hz = fps / td
    names = loaded.field_names
    cfg = eval_config("test")
    check_protocol(cfg, OmegaConf.load(_find_config(checkpoint)))
    n_context = int(cfg.metrics.rollout_context)
    n_gen = round(args.generate_seconds * fps)
    quat = model.backbone.spec.quaternion_index_groups()
    tracker = BallNet().to(device)
    tracker.load_state_dict(torch.load(resolve_path(TRACKER), map_location=device)["state_dict"])
    tracker.eval()
    cols = {a: loaded.key_column(k) for a, k in ABILITIES.items()}
    press = {
        "none": None,
        "magnet": (cols["magnet"], round(1.0 * fps)),
        "hover": (cols["hover"], n_gen),
    }

    exclude = list(cfg.model.architecture.config.exclude_physical_states)
    clips = RecordedClips(
        create_metrics_dataloader(cfg, fps, exclude, loaded.valid_keys), args.seed
    )
    n_batches = 240 // int(cfg.metrics.batch_size) // settings.world_size
    if args.max_batches:
        n_batches = min(n_batches, args.max_batches)
    local: dict[str, list] = {"truth": [], "slot": []}
    for cond in press:
        local[f"states_{cond}"], local[f"track_{cond}"] = [], []
    for k in range(n_batches):
        batch, _ = next(clips)
        rng_state = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        batch = batch.to(device)
        batch = batch.slice_time(0, n_context + n_gen)
        gb = dataclasses.replace(
            batch, physical_states=canonical_states(batch.physical_states, quat)
        )
        gb = model.preprocess_batch(gb)
        for cond, spec in press.items():
            acts = gb.actions
            if spec is not None:
                col, length = spec
                acts = copy.copy(acts)
                presses = gb.actions.key_presses.clone()
                presses[:, n_context : n_context + length, col] = 1
                acts.key_presses = presses
            torch.set_rng_state(rng_state[0])
            torch.cuda.set_rng_state_all(rng_state[1])
            if args.absent_video:
                # The diagnostic: the same clips and keys, the video stream absent (the regime the
                # state-only data trained), so the corpus's initial states are the only change
                # from `--mode rolesynth`.
                lat = model.latent_rate(gb.physical_states)
                z = torch.zeros(
                    len(gb.slot),
                    lat.shape[1],
                    model.backbone.n_tokens,
                    model.backbone.latent_dim,
                    device=device,
                )
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    _, states = model.backbone.sample_streaming(
                        gb.slot,
                        z,
                        lat,
                        n_context // td,
                        teacher_video=False,
                        teacher_state=False,
                        map_id=gb.map_id,
                        actions=acts,
                        absent_video=True,
                        **model._stream_kwargs(None),
                    )
                local[f"states_{cond}"].append(states.float().cpu().numpy())
                local[f"track_{cond}"].append(np.full((len(gb.slot), n_gen, 3), np.nan, np.float32))
                continue
            with torch.no_grad(), amp_context():
                video, states = model.sample_rollout_streaming(
                    gb.video[:, :n_context],
                    gb.physical_states,
                    gb.slot,
                    mode="predict_joint",
                    decoder_context=int(cfg.metrics.decoder_context),
                    map_id=gb.map_id,
                    actions=acts,
                )
            local[f"states_{cond}"].append(states.float().cpu().numpy())
            local[f"track_{cond}"].append(track(tracker, to_uint8(video[:, n_context:])))
        local["truth"].append(model.latent_rate(gb.physical_states).float().cpu().numpy())
        local["slot"].append(gb.slot.cpu().numpy())
        logger.info(f"[{args.label}] seed {args.seed}: batch {k + 1}/{n_batches}")
    arrays = gather_arrays(local)
    if not settings.is_main_process:
        return {}

    np.savez_compressed(
        Path(args.output_dir) / f"{args.label}_video{_suffix(args)}_s{args.seed}.npz", **arrays
    )
    n_ctx_latent = n_context // td
    slot, truth = arrays["slot"], arrays["truth"]
    b_i, c_i = ap.indices(names, N_CARS)
    start_dist = np.linalg.norm(
        np.nan_to_num(truth[np.arange(len(slot)), n_ctx_latent - 1][:, b_i])
        - np.stack(
            [np.nan_to_num(truth[i, n_ctx_latent - 1, c_i[int(s)]]) for i, s in enumerate(slot)]
        ),
        axis=-1,
    )
    near = start_dist < MAGNET_RANGE
    report = {
        "n_clips": int(len(slot)),
        "n_near": int(near.sum()),
        "generate_frames": n_gen,
        "conditions": {},
    }
    reads, pixels = {}, {}
    for cond, spec in press.items():
        states = arrays[f"states_{cond}"]
        t_lat = states.shape[1]
        mask = np.zeros((len(slot), t_lat), bool)
        length = spec[1] if spec else n_gen
        mask[:, n_ctx_latent : n_ctx_latent + length // td] = True
        reads[cond] = ap.readouts(states, slot, mask, n_ctx_latent, hz, names, N_CARS)
        pixels[cond] = pixel_readouts(
            arrays[f"track_{cond}"], states[:, n_ctx_latent:], slot, td, names
        )
    for cond in press:
        report["conditions"][cond] = {
            "states_all": {k: ap.stats(reads[cond][k]) for k in READOUTS},
            "states_near": {k: ap.stats(np.asarray(reads[cond][k])[near]) for k in READOUTS},
            "pixels_all": {k: ap.stats(v) for k, v in pixels[cond].items()},
            "pixels_near": {k: ap.stats(np.asarray(v)[near]) for k, v in pixels[cond].items()},
        }
    # The ability's effect, paired per clip under the same noise; and whether the pixels move
    # with the states (per-clip correlation of the two effects).
    for ability in ABILITIES:
        eff = {}
        for scope, sel in (("all", np.ones(len(slot), bool)), ("near", near)):
            eff[scope] = {
                "states": {
                    k: ap.paired(
                        np.asarray(reads[ability][k])[sel], np.asarray(reads["none"][k])[sel]
                    )
                    for k in READOUTS
                },
                "pixels": {
                    k: ap.paired(
                        np.asarray(pixels[ability][k])[sel], np.asarray(pixels["none"][k])[sel]
                    )
                    for k in pixels["none"]
                },
                "pixel_vs_state_effect_corr": _corr(
                    np.asarray(pixels[ability]["tracked_y_change"])[sel]
                    - np.asarray(pixels["none"]["tracked_y_change"])[sel],
                    np.asarray(pixels[ability]["projected_y_change"])[sel]
                    - np.asarray(pixels["none"]["projected_y_change"])[sel],
                ),
            }
        report[f"{ability}_effect"] = eff
        s, p = eff["near"]["states"], eff["near"]["pixels"]
        logger.info(
            f"[{args.label}] {ability} near: approach {s['approach_speed']['mean_diff']:+.1f} (d={s['approach_speed']['cohens_d']:.2f})"
            f"  ego_z {s['ego_z']['mean_diff']:+.1f} (d={s['ego_z']['cohens_d']:.2f})"
            f"  tracked dy {p['tracked_y_change']['mean_diff']:+.1f}px  projected dy {p['projected_y_change']['mean_diff']:+.1f}px"
            f"  corr {eff['near']['pixel_vs_state_effect_corr']:.2f}"
        )
    return report


def _suffix(args) -> str:
    return "_absent" if args.absent_video else ""


def pixel_readouts(
    tracked: np.ndarray, states: np.ndarray, slot: np.ndarray, td: int, names: list[str]
) -> dict[str, list[float]]:
    """tracked (B, T_video_gen, 3) and the model's own generated states (B, T_latent_gen, D):
    the ball where the tracker sees it vs where the states project it (ego ball cam), on the
    video frames a latent state stands for (every td-th).

        agree_px            median |tracked - projected| over frames with the ball in view
        tracked_y_change    tracked ball y, last 0.5 s minus first 0.5 s of the span (px, + = down)
        projected_y_change  the same from the states' projection
        tracked_score       mean detector logit (ball in view)
    """
    ball_i, car_i = ap.indices(names, N_CARS)
    out = {k: [] for k in ("agree_px", "tracked_y_change", "projected_y_change", "tracked_score")}
    for i in range(len(slot)):
        tr = tracked[i, ::td][: states.shape[1]]
        s = np.nan_to_num(states[i, : len(tr)])
        x, y, rad, depth = project_ball(s[:, car_i[int(slot[i])]], s[:, ball_i])
        seen = (depth > 0) & (x >= 0) & (x < TRACK_W) & (y >= 0) & (y < TRACK_H) & (tr[:, 2] > 0)
        dist = np.hypot(tr[:, 0] - x, tr[:, 1] - y)
        out["agree_px"].append(float(np.median(dist[seen])) if seen.any() else float("nan"))
        q = max(1, len(tr) // 4)
        ok_t = tr[:, 2] > 0
        a, b = ok_t[:q], ok_t[-q:]
        out["tracked_y_change"].append(
            float(tr[-q:, 1][b].mean() - tr[:q, 1][a].mean())
            if a.any() and b.any()
            else float("nan")
        )
        inview = depth > 0
        a, b = inview[:q], inview[-q:]
        out["projected_y_change"].append(
            float(y[-q:][b].mean() - y[:q][a].mean()) if a.any() and b.any() else float("nan")
        )
        out["tracked_score"].append(float(tr[:, 2].mean()))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("rolesynth", "video"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[0, 1, 2], help="rolesynth: sampling seeds"
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="video: the sampling seed (Table 1's per-batch seeding)"
    )
    parser.add_argument("--n-per-class", type=int, default=512)
    parser.add_argument("--generate-seconds", type=float, default=2.0)
    parser.add_argument("--state-noise-level", type=float, default=0.3)
    parser.add_argument("--max-batches", type=int, default=None, help="video: per rank (smoke)")
    parser.add_argument(
        "--absent-video",
        nargs="?",
        const=True,
        default=False,
        type=lambda v: str(v).lower() in ("1", "true", "yes"),
        help="video: roll the clips out state-only (diagnostic)",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    settings = set_up_distributed()
    device = torch.device("cuda", settings.device)
    logging.getLogger().setLevel(logging.INFO if settings.is_main_process else logging.WARNING)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = (
        run_rolesynth(args, settings, device)
        if args.mode == "rolesynth"
        else run_video(args, settings, device)
    )
    if settings.is_main_process:
        name = (
            f"{args.label}_rolesynth.json"
            if args.mode == "rolesynth"
            else f"{args.label}_video{_suffix(args)}_s{args.seed}.json"
        )
        payload = {
            "mode": args.mode,
            "label": args.label,
            "checkpoint": args.checkpoint,
            "args": {k: str(v) for k, v in vars(args).items()},
            "report": report,
        }
        (args.output_dir / name).write_text(json.dumps(payload, indent=1, default=float) + "\n")
        logger.info(f"wrote {args.output_dir / name}")
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
