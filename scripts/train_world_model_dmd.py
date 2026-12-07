"""Self Forcing with distribution matching for the video world model: scripts/_dmd.py's loop
with world_model.self_forcing_dmd. Same config as train_world_model.py plus a `dmd` block
(parent, steps, min_prompt, lr_gen, lr_fake, fake_per_gen, clip, metrics_every); the sampler
is the eval's (eval.world_model_metrics.inference)."""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import _dmd
import _train
import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from train_world_model import create_all_dataloaders

from neural_renderer.metrics import RecordedClips, run_generation_metrics
from world_model.latent_world_model import WorldModelInferenceConfig
from world_model.renderer_metrics import world_model_rollout
from world_model.self_forcing_dmd import dmd_generator_loss, fake_score_loss, generator_rollout


@hydra.main(
    version_base=None, config_path="../packages/training/config", config_name="train_world_model"
)
def train(cfg: DictConfig):
    settings = _train.start(cfg)
    output_dir = _train.init_run(
        cfg,
        f"{os.environ.get('LOG_ROOT', 'runs')}/world_models",
        "world_model_config.yaml",
        eval_pipeline=True,
    )
    inference = cfg.eval.world_model_metrics.inference
    n_steps, schedule, noise = (
        int(inference.get("n_diffusion_steps", 10)),
        str(inference.schedule_type),
        float(inference.noise_level),
    )

    def prepare(gen, batch, p, k):
        z = gen.latents_from_batch(batch)
        off = gen.action_temporal_downsampling - 1
        held = gen._held(batch.actions.slice_time(off, gen.n_action_steps + off))
        return {"prompt": z[:, :p], "held": held, "n": p + k, "k": k}

    def actions(model, ctx):
        return model.action_encoder(ctx["held"])[:, : ctx["n"]]

    def rollout(gen, ctx, grad):
        return generator_rollout(
            gen, ctx["prompt"], actions(gen, ctx), ctx["k"], n_steps, schedule, noise, grad=grad
        )

    def dmd(teacher, fake, ctx, generated):
        a_fake = actions(fake, ctx).detach()
        with torch.no_grad():
            a_teacher = actions(teacher, ctx)
        return dmd_generator_loss(teacher, fake, ctx["prompt"], generated, a_teacher, a_fake)

    def fake_loss(fake, ctx, generated):
        return fake_score_loss(fake, ctx["prompt"], generated, actions(fake, ctx))

    train_dataloader, _, metrics_dataloader = create_all_dataloaders(cfg, model=None)

    def metrics(gen, iter_num):
        run_generation_metrics(
            cfg=cfg,
            device=settings.device,
            scored=world_model_rollout(
                gen,
                cfg.metrics,
                WorldModelInferenceConfig(**inference),
                cfg.metrics.exclude_physical_states,
            ),
            iter_dataloader=RecordedClips(metrics_dataloader, cfg.metrics.get("seed", 0))
            if cfg.metrics.get("clips")
            else iter(metrics_dataloader),
            iter_num=iter_num,
        )

    adapter = _dmd.Adapter(
        build=lambda: instantiate(cfg.model.architecture),
        prepare=prepare,
        window=lambda gen: cfg.model.architecture.config.video.timesteps
        // gen.temporal_downsampling,
        rollout=rollout,
        dmd=dmd,
        fake_loss=fake_loss,
        frozen_parts=lambda m: [m.codec],
        bf16_parts=lambda m: [m.world_model, m.action_encoder],
        metrics=metrics,
    )
    _dmd.run(cfg, settings, output_dir, adapter, train_dataloader)


if __name__ == "__main__":
    train()
