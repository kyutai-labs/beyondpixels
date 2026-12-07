"""Score a saved renderer, or a saved video world model, with the renderer's generation
metrics - `neural_renderer.metrics.run_generation_metrics` under the protocol of
`neural_renderer.metrics.eval_config` (the release renderer config's data and metrics
sections) on a fixed clip list (`--clips`, default `test`: the paper's 240 test windows,
whatever the world size), the same rollout protocol, gFID/gFDD/gFVD/gPSNR/drift computation and
rollout panels as during training. Sampling is seeded per global batch of 3 clips
(`neural_renderer.metrics.RecordedClips`), as the DSWM's eval (eval_dual_stream_noise_sweep.py)
is, so the clips, their batching and their noise are the same at any world size that divides the
80 batches (8 or 16 GPUs). results.json records the seed and the clips scored.

A renderer runs on the clips' ground-truth states (the control), or on the states held at a
lower rate (--states-fps 10: the last state of each group of video frames stands for all of
them, what a world model running at 10 fps would feed), or on a physical world model's autoregressive
rollout past the video prompt (--wm-checkpoint). A video world model (--video-wm) runs on
the clips' actions instead, with its own training config's sampler. The physical WM rolls out
from the ground-truth context states and, with --actions ego, the ego player's key presses;
the other cars' action streams are all-zero ("no keys pressed"). The WM's own state errors
are logged under metrics_wm/. Results go to one fresh W&B run in the renderer's project, logged
at the renderer checkpoint's step so panels align with training runs.

The metrics pass uses collectives, so launch with torchrun even on one GPU:

    torchrun --nproc_per_node=8 scripts/eval_physical_wm_renderer.py \
        <renderer run dir, checkpoint or W&B URL> \
        --wm-checkpoint <physical WM run dir, checkpoint or W&B URL>
    torchrun --nproc_per_node=8 scripts/eval_physical_wm_renderer.py --video-wm \
        <video world model run dir, checkpoint or W&B URL>
"""

import argparse
import json
import logging
import os
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist
import wandb
from fid_diag_sampling import renderer_rollout as diag_renderer_rollout
from fid_diag_sampling import swap_decoder, vwm_rollout
from omegaconf import OmegaConf, open_dict
from rich.logging import RichHandler

from data.unified_dataset import dataset_kwargs
from neural_renderer.metrics import (
    RecordedClips,
    ScoredRollout,
    check_protocol,
    compile_rollout,
    create_metrics_dataloader,
    eval_config,
    renderer_rollout,
    run_generation_metrics,
)
from neural_renderer.video_model import VideoNeuralRenderer, hold_states
from physical_world_model.model import PhysicalWorldModel, _find_config
from physical_world_model.renderer_eval import make_predict_states
from training.checkpoints import checkpoint_name, checkpoint_step, find_config, resolve_checkpoint
from training.distributed_utils import set_up_distributed
from training.validation.distributed_metric import DistributedMetric
from world_model.latent_world_model import LatentWorldModel, WorldModelInferenceConfig
from world_model.renderer_metrics import world_model_rollout

logging.basicConfig(format="%(message)s", datefmt="[%X]", handlers=[RichHandler()])
logger = logging.getLogger(__name__)


def _sampler_overrides(args, steps_key: str) -> dict:
    """The sampler flags given on the command line, under the model's own config keys."""
    out = {}
    if args.n_steps is not None:
        out[steps_key] = args.n_steps
    if args.noise_level is not None:
        out["noise_level"] = (
            None if str(args.noise_level).lower() == "none" else float(args.noise_level)
        )
    if args.schedule is not None:
        out["schedule_type"] = args.schedule
    return out


def load_raw_weights(model: torch.nn.Module, checkpoint: Path, device) -> None:
    """Replace the (EMA) weights of checkpoint.pth with the raw ones of training_state.pth."""
    state = torch.load(
        checkpoint.parent / "training_state.pth", map_location="cpu", mmap=True, weights_only=False
    )["model"]
    state = {k.replace("_orig_mod.", "").removeprefix("module."): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, unexpected[:5]
    assert all(k.startswith("codec.") for k in missing), missing[:5]
    logger.info(
        f"Loaded raw (non-EMA) weights, {len(state)} tensors, {len(missing)} codec ones kept"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoint", nargs="?", help="Run dir, checkpoint-{step} dir or W&B URL")
    parser.add_argument(
        "--checkpoint", dest="checkpoint_flag", default=None, help="Same, as a flag"
    )
    parser.add_argument(
        "--video-wm",
        nargs="?",
        const=True,
        default=False,
        type=lambda v: str(v).lower() in ("1", "true", "yes"),
        help="The checkpoint is a video world model's; the clips' actions drive it",
    )
    parser.add_argument(
        "--wm-checkpoint",
        default=None,
        help="Physical world model checkpoint (same forms); omit for the GT-states control",
    )
    parser.add_argument("--actions", choices=("ego", "zero"), default="ego")
    parser.add_argument(
        "--states-fps",
        type=int,
        default=None,
        help="Hold the ground-truth states at this rate (a divisor of the renderer's fps)",
    )
    parser.add_argument(
        "--clips",
        default="test",
        help="The clip list scored: a name under neural_renderer/eval_clips/ or a JSON path. "
        "'none' draws them at random instead, which ties the clips to the paper's geometry "
        "(16 GPUs, batch 3; asserted), for a horizon no list covers",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Sampling seed; global batch b samples under batch_seed(seed, b)",
    )
    parser.add_argument(
        "--n-frames", type=int, default=None, help="Override metrics.n_frames (drawn clips only)"
    )
    parser.add_argument(
        "--rollout-generate",
        type=int,
        default=None,
        help="Override metrics.rollout_generate: 240 is the paper's 12 s, 600 its 30 s horizon",
    )
    parser.add_argument(
        "--wm-stride",
        type=int,
        default=None,
        help="Renderer frames per world-model step; default renderer fps / WM fps (2 for the "
        "paper's 10 fps transition model). 1 steps the WM on every 20 fps frame",
    )
    parser.add_argument(
        "--gfid-slice-frames",
        type=int,
        default=None,
        help="Also report gFID/gFDD per window of this many generated frames (gfid_at_<end>): "
        "the curve against horizon. Off by default; the pooled metrics are unchanged",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Write results.json and the W&B files here instead of into the checkpoint's run dir",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compile the renderer's streaming forward and the codec decode",
    )
    # Sampler overrides (renderer or video WM): the defaults are each checkpoint's own settings.
    parser.add_argument("--n-steps", type=int, default=None, help="Denoising steps per frame")
    parser.add_argument("--cfg-scale", type=float, default=None, help="Renderer guidance scale")
    parser.add_argument(
        "--noise-level",
        default=None,
        help="Cache re-noise level of a finished frame (a float, or 'none': reuse the last step)",
    )
    parser.add_argument(
        "--schedule", default=None, help="Sampling schedule: linear, linear_quadratic"
    )
    # Diagnostics (fid_bottleneck study, scripts/fid_diag_sampling.py).
    parser.add_argument(
        "--teacher-forced",
        nargs="?",
        const=True,
        default=False,
        type=lambda v: str(v).lower() in ("1", "true", "yes"),
        help="One-step teacher forcing: every frame is sampled from the clip's REAL past (the "
        "kv-cache and the decoder window hold real latents)",
    )
    parser.add_argument("--temperature", type=float, default=1.0, help="Initial-noise scale")
    parser.add_argument(
        "--no-ema",
        nargs="?",
        const=True,
        default=False,
        type=lambda v: str(v).lower() in ("1", "true", "yes"),
        help="Score the raw weights (training_state.pth), not the EMA",
    )
    parser.add_argument(
        "--decoder-checkpoint", default=None, help="Decode with this codec checkpoint's decoder"
    )
    parser.add_argument(
        "--dump-dir", default=None, help="Save every batch's per-frame metric features here"
    )
    parser.add_argument("--wandb-group", default="physical_wm_renderer_eval")
    parser.add_argument("--wandb-mode", default=os.environ.get("WANDB_MODE", "offline"))
    parser.add_argument("--wandb-name", default=None)
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="hydra override of the eval protocol (repeat it), e.g. dataset=vizdoom_v1: "
        "sweeps/vizdoom/_vizdoom.py PROTOCOL",
    )
    args = parser.parse_args()
    args.checkpoint = args.checkpoint or args.checkpoint_flag
    assert args.checkpoint, "give the checkpoint, positionally or as --checkpoint"
    if args.output_dir is not None:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    if args.dump_dir is not None:
        import neural_renderer.metrics as metrics_module

        metrics_module.DUMP_DIR = Path(args.dump_dir)
    diag = args.teacher_forced or args.temperature != 1.0 or args.cfg_scale is not None

    distributed_settings = set_up_distributed()
    device = torch.device("cuda", distributed_settings.device)
    logging.getLogger().setLevel(
        logging.INFO if distributed_settings.is_main_process else logging.WARNING
    )

    cfg = eval_config(
        clips=None if args.clips.lower() == "none" else args.clips, overrides=args.override
    )
    if not cfg.metrics.clips:
        assert (distributed_settings.world_size, cfg.metrics.batch_size) == (16, 3), (
            "drawn clips depend on the geometry: run the paper's, 16 GPUs at batch 3"
        )
    if args.n_frames is not None:
        cfg.metrics.n_frames = args.n_frames
    if args.rollout_generate is not None:
        cfg.metrics.rollout_generate = args.rollout_generate
    if args.gfid_slice_frames is not None:
        with open_dict(cfg):
            cfg.metrics.gfid_slice_frames = args.gfid_slice_frames
    n_context = int(cfg.metrics.rollout_context)

    checkpoint = resolve_checkpoint(args.checkpoint)
    # A released checkpoint (a directory named by its key) has no step in its path: 0.
    step = checkpoint_step(checkpoint) or 0
    exclude_physical_states = list(cfg.model.architecture.config.exclude_physical_states)
    scored: ScoredRollout
    if args.video_wm:
        assert args.wm_checkpoint is None and args.states_fps is None
        wm = LatentWorldModel.load_from_checkpoint(checkpoint, device=device).eval()
        wm_cfg = OmegaConf.load(find_config(checkpoint, LatentWorldModel.CONFIG_FILENAME))
        check_protocol(cfg, wm_cfg)
        if args.compile:
            wm.world_model.compile()
            wm.decode_to_video = torch.compile(wm.decode_to_video)
        inference = dict(wm_cfg.eval.world_model_metrics.inference)
        inference |= _sampler_overrides(args, steps_key="n_diffusion_steps")
        assert args.cfg_scale is None, "the video world model has no guidance"
        if args.no_ema:
            load_raw_weights(wm, checkpoint, device)
        if args.decoder_checkpoint:
            swap_decoder(wm.codec, args.decoder_checkpoint)
        sampler = inference | {
            "teacher_forced": args.teacher_forced,
            "temperature": args.temperature,
            "ema": not args.no_ema,
            "decoder": args.decoder_checkpoint,
        }
        scored = world_model_rollout(
            wm,
            cfg.metrics,
            WorldModelInferenceConfig(**inference),
            exclude_physical_states,
            state_schema=dataset_kwargs(cfg.dataset).get("state_schema"),
        )
        if diag:
            infer = WorldModelInferenceConfig(**inference)

            def _vwm(batch, states, wm=wm, infer=infer):
                return vwm_rollout(
                    wm,
                    batch,
                    n_context,
                    int(cfg.metrics.decoder_context),
                    infer,
                    teacher=args.teacher_forced,
                    temperature=args.temperature,
                )

            scored = ScoredRollout(_vwm, scored.fps, scored.field_names, scored.n_players)
        logger.info(f"Loaded video world model {checkpoint}")
    else:
        model = VideoNeuralRenderer.load_from_checkpoint(checkpoint, device=device)
        if args.no_ema:
            load_raw_weights(model, checkpoint, device)
        if args.decoder_checkpoint:
            swap_decoder(model.codec, args.decoder_checkpoint)
        model.eval()
        exclude_physical_states = list(model.config.exclude_physical_states)
        renderer_cfg = find_config(checkpoint, VideoNeuralRenderer.CONFIG_FILENAME)
        check_protocol(cfg, OmegaConf.load(renderer_cfg))
        overrides = _sampler_overrides(args, steps_key="n_sampling_steps")
        if args.cfg_scale is not None:
            overrides["cfg_scale"] = args.cfg_scale
        for key, value in overrides.items():
            setattr(model.config, key, value)
        sampler = {
            k: getattr(model.config, k)
            for k in ("n_sampling_steps", "cfg_scale", "noise_level", "schedule_type")
        }
        # The protocol's rollout pins guidance to 1 whatever the config says: report that.
        sampler |= {
            "cfg_scale_applied": args.cfg_scale if args.cfg_scale is not None else 1.0,
            "teacher_forced": args.teacher_forced,
            "temperature": args.temperature,
            "ema": not args.no_ema,
            "decoder": args.decoder_checkpoint,
        }
        if args.compile:
            compile_rollout(model)
        scored = renderer_rollout(model, cfg)
        if diag:
            assert not (args.teacher_forced and args.wm_checkpoint), (
                "teacher forcing scores GT states"
            )

            def _renderer(batch, states, model=model):
                return diag_renderer_rollout(
                    model,
                    batch.video,
                    n_context,
                    states,
                    batch.slot,
                    batch.map_id,
                    int(cfg.metrics.decoder_context),
                    cfg_scale=args.cfg_scale if args.cfg_scale is not None else 1.0,
                    teacher=args.teacher_forced,
                    temperature=args.temperature,
                )

            scored = ScoredRollout(_renderer, scored.fps, scored.field_names, scored.n_players)
        logger.info(f"Loaded renderer {checkpoint}")
    logger.info(f"{distributed_settings.world_size} rank(s)")

    predict_states = None
    valid_keys = list(cfg.dataset.actions.valid_keys)
    trackers: dict[str, DistributedMetric] = {}
    kind = "video-wm" if args.video_wm else "gt-states"
    name = f"eval-{kind}-{checkpoint_name(checkpoint)}-{step // 1000}k"
    if args.states_fps is not None:
        assert args.wm_checkpoint is None, "--states-fps holds the ground-truth states, not a WM's"
        hold, remainder = divmod(int(model.config.fps), args.states_fps)
        assert remainder == 0, (
            f"{args.states_fps} fps does not divide the renderer's {model.config.fps}"
        )
        predict_states = lambda batch: hold_states(batch.physical_states, hold)
        name = f"eval-states{args.states_fps}fps-{checkpoint_name(checkpoint)}-{step // 1000}k"
    if args.wm_checkpoint is not None:
        wm_checkpoint = resolve_checkpoint(args.wm_checkpoint)
        wm = PhysicalWorldModel.load_from_checkpoint(wm_checkpoint, device=device)
        wm.eval()
        wm_config_path = _find_config(wm_checkpoint)
        assert wm_config_path is not None
        wm_cfg = OmegaConf.load(wm_config_path)
        logger.info(f"Loaded physical world model {wm_checkpoint}")

        # The WM predicts in the renderer's exact state layout. A prompt longer than the
        # WM's context_length is fine: the sliding window simply keeps its tail.
        assert model.backbone.spec.field_names == wm.model_spec.field_names, (
            "renderer and physical world model disagree on the state columns"
        )
        valid_keys = list(wm_cfg.dataset.actions.valid_keys)
        assert len(valid_keys) == wm.config.action_dim
        trackers = defaultdict(lambda: DistributedMetric(device=device))
        # A world model slower than the renderer (the paper's 10 fps transition model under
        # the 20 fps renderer) steps on its own clock: it reads every `stride`-th frame and
        # each prediction is held over its group, as eval_physical_wm_video.py does. The
        # horizons here are renderer frames, so the WM's prompt is n_context / stride.
        stride, remainder = divmod(int(model.config.fps), int(wm.config.fps))
        if args.wm_stride is not None:
            # Only to reproduce an eval that stepped the WM on every renderer frame.
            stride, remainder = args.wm_stride, 0
        assert remainder == 0 and n_context % stride == 0, (
            f"renderer at {model.config.fps} fps, world model at {wm.config.fps}, "
            f"prompt of {n_context} frames"
        )
        predict_states = make_predict_states(
            wm, args.actions, n_context // stride, trackers, stride=stride
        )
        name = f"eval-wm-{checkpoint_name(wm_checkpoint)}-{args.actions}-{step // 1000}k"

    clips = RecordedClips(
        create_metrics_dataloader(cfg, scored.fps, exclude_physical_states, valid_keys), args.seed
    )

    if distributed_settings.is_main_process:
        wandb.init(
            entity=cfg.wandb.entity,
            project=cfg.wandb.project,
            name=args.wandb_name or name,
            group=args.wandb_group,
            config={
                "checkpoint": str(checkpoint),
                "video_wm": args.video_wm,
                "wm_checkpoint": str(args.wm_checkpoint),
                "actions": args.actions,
                "states_fps": args.states_fps,
                "metrics": OmegaConf.to_container(cfg.metrics, resolve=True),
                "world_size": distributed_settings.world_size,
                "seed": args.seed,
            },
            mode=args.wandb_mode,
            # Next to a run's checkpoints, never into the Hugging Face cache.
            dir=args.output_dir
            or (str(checkpoint.parents[1]) if checkpoint_step(checkpoint) is not None else "."),
        )

    video_metrics = run_generation_metrics(
        cfg=cfg,
        device=device,
        scored=scored,
        iter_dataloader=clips,
        iter_num=step,
        predict_states=predict_states,
    )

    wm_metrics = {key: tracker.compute_and_reset().item() for key, tracker in trackers.items()}
    scored_clips = clips.gathered()
    if distributed_settings.is_main_process and wm_metrics:
        logger.info("WM state metrics: " + ", ".join(f"{k}={v:.4f}" for k, v in wm_metrics.items()))
        wandb.log({f"metrics_wm/{k}": v for k, v in wm_metrics.items()}, step=step)

    if distributed_settings.is_main_process:
        if args.output_dir is not None:
            summary = {
                k: v for k, v in dict(wandb.run.summary).items() if isinstance(v, (int, float))
            }
            results = {
                "checkpoint": str(checkpoint),
                "wandb_name": args.wandb_name or name,
                "wm_checkpoint": args.wm_checkpoint,
                "video_wm": args.video_wm,
                "actions": args.actions,
                "metrics": OmegaConf.to_container(cfg.metrics, resolve=True),
                "world_size": distributed_settings.world_size,
                "seed": args.seed,
                "clips": scored_clips,
                "summary": summary,
                # Straight from the metrics pass, so they do not depend on the W&B mode.
                "metrics_video": {k: float(v) for k, v in video_metrics.items()},
                "metrics_wm": wm_metrics,
                "sampler": sampler,
            }
            path = Path(args.output_dir) / "results.json"
            path.write_text(json.dumps(results, indent=1, sort_keys=True))
            logger.info(f"Wrote {path}")
        wandb.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
