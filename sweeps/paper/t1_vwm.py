"""Table 1 (VWM): trains the 1.2B video world model.

Inputs:  the corpus latents and the codec.
Outputs: <run>/checkpoint-250000/ (released as `vwm`).
Compute: ~1150 GPU-h (2 nodes).

A flow-matching latent world model trained with diffusion forcing on the frozen DINOv3
codec's 10 fps latents: hidden 2048, 16 layers, 16 heads over 4 kv heads, temporal attention
every 4th layer (1189M trainable). Single-player: one camera, the ego car's actions, given
at 10 fps. 80 video frames (40 latents) per clip, batch 3 x 16 GPUs, 250k steps; 2 nodes for
~3 days. The renderer arms in t2_renderer.py share this budget, codec and data.
"""

from _paper import CFG, CODEC, DATASET, LATENT_LOADER, TRAIN_LATENTS, grid, torchrun

sweep = {
    "run.output_dir": "{{launcheon.exp.log_dir}}",
    "dataset": DATASET,
    "dataset.n_players": 1,
    "dataset.train_latents_dir": TRAIN_LATENTS,
    "model": "latent_world_model",
    f"{CFG}.codec_checkpoint": CODEC,
    f"{CFG}.video.fps": 20,
    f"{CFG}.actions_fps": 10,
    # 80 video frames = 40 latent frames; 39 latents of context, one generated.
    f"{CFG}.video.timesteps": 80,
    f"{CFG}.n_context_frames": 78,
    "arm": {"vwm_1b": {"wandb.name": "paper-vwm-1b", f"{CFG}.hidden_dim": 2048}},
    "run.batch_size": 3,
    "run.steps": 250_001,
    "run.checkpoint_every": "10%",
    "run.checkpoint_keep_permanent_every": "25%",
    "run.log_every": "0.5%",
    "validation.val_every": "1%",
    "validation.val_n_samples": 1536,
    f"{CFG}.use_clean_past": False,
    "optim.model_ema_decay": 0.9999,
    **LATENT_LOADER,
    "metrics.metrics_first": True,
    # In-training rollout metrics only (Table 1 comes from t1_eval.py). The paper run used 3;
    # if a rerun OOMs there (decoding 100 latents a clip through the 900M decoder next to the
    # 66 GiB training holds), 1 changes nothing but the speed of that pass.
    "eval.world_model_metrics.per_device_batch_size": 3,
    "eval.world_model_metrics.inference.schedule_type": "linear",
    "eval.world_model_metrics.inference.noise_level": 0.0,
    "wandb.group": "paper_t1_vwm",
}

EXPERIMENT_GRID = grid(__file__, torchrun("scripts/train_world_model.py"), sweep, num_nodes=2)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
