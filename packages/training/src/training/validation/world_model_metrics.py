"""The `eval.world_model_metrics` block of a video world model's training config.

The world model is scored with the renderer's generation metrics (neural_renderer.metrics, via
world_model.renderer_metrics); this block carries the sampler they unroll it with
(`inference`), which train_world_model.py, eval_physical_wm_renderer.py and the efficiency bench
read. The other fields are kept so the config composes the one the paper's run saved.
"""

from training.validation.eval_pipeline import MetricConfig
from world_model.latent_world_model import WorldModelInferenceConfig


class WorldModelMetricsConfig(MetricConfig):
    per_device_batch_size: int
    num_samples: int
    num_unrolled_frames: int
    drift_metric_frames: int
    fdd_slice_frames: int = 20
    eval_temporal_downsampling: int | None = None
    compile: bool = True
    dino_max_chunk_size: int | None = None
    num_viz_samples: int = 8
    # The sampler (n_diffusion_steps, noise_level, schedule_type) the metrics unroll with.
    inference: WorldModelInferenceConfig = WorldModelInferenceConfig()
