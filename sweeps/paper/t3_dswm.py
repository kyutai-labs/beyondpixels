"""Table 1 (DSWM) and Table 3: trains the dual-stream world model, 4 state encodings.

Inputs:  the corpus latents and states, the codec.
Outputs: <run>/checkpoint-250000/ per arm (rel_rope released as `dswm_rel_rope`).
Compute: ~1350 GPU-h per arm (2 nodes).

The video stream (hidden 1600 x 16 layers) and the state stream (512 wide, one block per
video layer) denoise jointly, with an independent flow time per stream, and read each other
through cross-attention within a frame. 1.22B in total, matched to the 1.19B VWM. Same codec,
latents, clip geometry and budget as the VWM: 80 video frames (40 latents), batch 3 x 16
GPUs, 250k steps; 2 nodes for ~3.5 days each.

The arms are Table 3's rows:

    abs        absolute state, the clean previous state as anchor (dropped half the time)
    abs_rope   ... and the ego car's and ball's anchor positions as RoPE phases on the
               state keys of the video's cross-attention
    rel        the state stream carries s_t - s_{t-1}, always anchored on the clean s_{t-1}
    rel_rope   relative + RoPE                              <- the paper's DSWM (Table 1)

Score them with t1_dswm_eval.py (cache re-noised to 0 for frames, 0.3 for states).
"""

from _paper import CFG, CODEC, DATASET, LATENT_LOADER, STATS_DSWM, TRAIN_LATENTS, grid, torchrun

ROLLOUT_CONTEXT, ROLLOUT_GENERATE, ROLLOUT_CLIPS = 78, 120, 2048


def _state(name: str, representation: str, anchor_dropout: float, rope: bool) -> dict:
    return {
        "wandb.name": f"paper-dswm-{name}",
        f"{CFG}.state_representation": representation,
        f"{CFG}.state_anchor": True,
        f"{CFG}.state_anchor_dropout": anchor_dropout,
        f"{CFG}.state_anchor_position_rope": rope,
    }


sweep = {
    "run.output_dir": "{{launcheon.exp.log_dir}}",
    "dataset": DATASET,
    # Goal replays have no matching physics; cut them (the dataset default, made explicit).
    "dataset.omit_replays": True,
    "dataset.train_latents_dir": TRAIN_LATENTS,
    f"{CFG}.codec_checkpoint": CODEC,
    f"{CFG}.stats_path": STATS_DSWM,
    "arm": {
        "abs": _state("abs", "absolute", 0.5, False),
        "abs_rope": _state("abs_rope", "absolute", 0.5, True),
        "rel": _state("rel", "relative", 0.0, False),
        "rel_rope": _state("rel_rope", "relative", 0.0, True),
    },
    # --- 1.22B: the video stream shrunk to 1600 so the whole model matches the VWM ---
    f"{CFG}.hidden_dim": 1600,
    f"{CFG}.n_layers": 16,
    f"{CFG}.n_head": 16,
    f"{CFG}.n_kv_head": 4,
    f"{CFG}.attention_gating": True,
    f"{CFG}.state_hidden_dim": 512,
    f"{CFG}.state_n_head": 16,
    # --- Geometry and data, matched to the VWM: the model's frame is the 10 fps latent, so
    # the state stream runs at 10 fps and the 20 fps actions are mean-pooled per latent. ---
    f"{CFG}.fps": 20,
    "dataloader.clip_length": 80,
    f"{CFG}.attention_context": 40,
    "run.batch_size": 3,
    f"{CFG}.action_conditioning": "ego",
    f"{CFG}.dropout_action_prob": 0.1,
    **LATENT_LOADER,
    "dataloader.max_concurrent_threads": 4,
    "optim.optimizer.lr": 1e-4,
    "optim.optimizer.betas": "[0.9,0.99]",
    "optim.optimizer.weight_decay": 0.1,
    "optim.model_ema_decay": 0.9999,
    "optim.scheduler.warmup_steps": 1_000,
    "optim.scheduler.constant_steps": 0,
    "optim.scheduler.decay_steps": 0,
    "run.steps": 250_001,
    "run.checkpoint_every": "10%",
    "run.checkpoint_keep_permanent_every": "25%",
    "run.log_every": "0.5%",
    "validation.val_every": "1%",
    "validation.val_n_batches": 32,
    f"{CFG}.normalization": "std",
    # Joint denoising only: the paper's three inference modes come from the per-stream flow
    # times, not from training the modes separately.
    f"{CFG}.mode_weights": "[0.0,0.0,1.0]",
    f"{CFG}.state_flow_clip": 4.0,
    f"{CFG}.state_loss_weight": 1.0,
    f"{CFG}.noise_level": 0.0,
    f"{CFG}.state_noise_level": 0.0,
    f"{CFG}.cfg_scale": 1.0,
    # In-training rollout metrics (the paper's numbers come from t1_dswm_eval.py): 2048 clips
    # prompted with 78 frames and unrolled 120, one clip per rank, whole-rollout decode.
    "metrics.decoder_context": None,
    "metrics.rollout_modes": "[predict_joint]",
    "metrics.metrics_every": "10%",
    "metrics.rollout_context": ROLLOUT_CONTEXT,
    "metrics.rollout_generate": ROLLOUT_GENERATE,
    "metrics.n_frames": ROLLOUT_CLIPS * ROLLOUT_GENERATE,
    "metrics.batch_size": 1,
    "metrics.viz_batch_size": 1,
    "wandb.group": "paper_t3_dswm",
}

EXPERIMENT_GRID = grid(__file__, torchrun("scripts/train_dual_stream.py"), sweep, num_nodes=2)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
