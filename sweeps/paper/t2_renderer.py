"""Table 1 (SCWM renderer) and Table 2 left: trains the neural renderer, 4 RoPE arms.

Inputs:  the corpus latents and states, the codec.
Outputs: <run>/checkpoint-250000/ per arm (ego_ball released as `renderer_ego_ball_rope`).
Compute: ~300 GPU-h per arm (2 nodes).

The renderer reads the state through cross-attention. Each arm decides which entities'
positions become rotary phases on their key tokens, instead of plain token content:

    no_rope      none
    ego_rope     the ego car (it drives the camera)
    ego_ball     the ego car and the ball (the camera points at it)   <- the paper's renderer
    all_rope     every car and the ball

All arms: the frozen DINOv3 codec's precomputed 10 fps latents, 40 latent frames (4 s) of
temporal context, states at 10 fps, batch 3 x 16 GPUs, 250k steps; 2 nodes for ~19 h each.
Table 2 (left) reads each run's own end-of-training metrics on ground-truth states
(`metrics_video/*` in its W&B summary); t1_eval.py re-scores them with the shared eval.
"""

from _paper import CFG, LATENT_LOADER, TRAIN_LATENTS, grid, torchrun

sweep = {
    "run.output_dir": "{{launcheon.exp.log_dir}}",
    "model": "video_neural_renderer_tdown",
    f"{CFG}.states_fps": 10,
    "arm": {
        "no_rope": {
            "wandb.name": "paper-renderer-no_rope",
            f"{CFG}.state_position_rope": False,
        },
        "ego_rope": {
            "wandb.name": "paper-renderer-ego_rope",
            f"{CFG}.state_position_rope_ego_only": True,
        },
        "ego_ball": {
            "wandb.name": "paper-renderer-ego_ball",
            f"{CFG}.state_position_rope_ego_only": True,
            f"{CFG}.state_position_rope_ball": True,
        },
        "all_rope": {"wandb.name": "paper-renderer-all_rope"},
    },
    "run.batch_size": 3,
    "run.steps": 250_001,
    # 80 video frames = the 40 latent frames the temporal attention spans.
    "dataloader.num_frames": 80,
    **LATENT_LOADER,
    "dataset.train_latents_dir": TRAIN_LATENTS,
    "metrics.metrics_first": True,
    "wandb.group": "paper_t2_renderer",
}

EXPERIMENT_GRID = grid(
    __file__, torchrun("scripts/train_video_neural_renderer.py"), sweep, num_nodes=2
)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
