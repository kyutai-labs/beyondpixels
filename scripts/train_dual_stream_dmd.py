"""Self Forcing with distribution matching for the dual-stream model: scripts/_dmd.py's loop
with dual_stream.self_forcing_dmd. Same config as train_dual_stream.py plus a `dmd` block; the
rollout sampler is the model's own (n_sampling_steps, schedule) at Table 1's cache re-noise
levels unless dmd.noise_level / dmd.state_noise_level say otherwise."""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import _dmd
import _train
import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from train_dual_stream import create_dataloaders, run_rollout_metrics

from dual_stream.model import DualStreamModel
from dual_stream.self_forcing_dmd import dmd_generator_loss, fake_score_loss, generator_rollout


@hydra.main(
    version_base=None, config_path="../packages/training/config", config_name="train_dual_stream"
)
def train(cfg: DictConfig):
    settings = _train.start(cfg)
    output_dir = _train.init_run(
        cfg, _train.default_root("dual_stream"), DualStreamModel.CONFIG_FILENAME
    )
    d = cfg.dmd
    arch = cfg.model.architecture.config
    sampler = {
        "n_steps": int(arch.get("n_sampling_steps", 10)),
        "schedule_type": str(arch.get("schedule_type", "linear")),
        "noise_level": float(d.get("noise_level", 0.0)),
        "state_noise_level": float(d.get("state_noise_level", 0.3)),
    }

    def prepare(gen, batch, p, k):
        batch = gen.preprocess_batch(batch)
        z = (
            gen.normalize_latents(batch.latents)
            if batch.latents is not None
            else gen.encode_frames(batch.video)
        )
        raw = gen.latent_rate(batch.physical_states)
        td = gen.temporal_downsampling
        acts = None if batch.actions is None else batch.actions.slice_time(0, (p + k) * td)
        return {
            "z": z[:, :p],
            "raw": raw[:, :p],
            "slot": batch.slot,
            "map_id": batch.map_id,
            "actions": acts,
            "n": p + k,
            "k": k,
        }

    def encoded(model, ctx):
        was = model.training
        model.eval()  # the rollout's conditioning: no action dropout
        out = model.backbone.encode_actions(ctx["actions"], ctx["n"])
        model.train(was)
        return out

    def rollout(gen, ctx, grad):
        return generator_rollout(
            gen.backbone,
            ctx["z"],
            ctx["raw"],
            ctx["slot"],
            ctx["k"],
            sampler,
            map_id=ctx["map_id"],
            action_cond=encoded(gen, ctx),
            grad=grad,
        )

    def dmd(teacher, fake, ctx, generated):
        z_gen, s_gen, raw_gen = generated
        with torch.no_grad():
            a_t, a_f = encoded(teacher, ctx), encoded(fake, ctx)
        return dmd_generator_loss(
            teacher.backbone,
            fake.backbone,
            ctx["z"],
            ctx["raw"],
            z_gen,
            s_gen,
            raw_gen,
            ctx["slot"],
            ctx["map_id"],
            a_t,
            a_f,
        )

    def fake_loss(fake, ctx, generated):
        z_gen, s_gen, raw_gen = generated
        a_f = fake.backbone.encode_actions(ctx["actions"], ctx["n"])
        return fake_score_loss(
            fake.backbone,
            ctx["z"],
            ctx["raw"],
            z_gen,
            s_gen,
            raw_gen,
            ctx["slot"],
            ctx["map_id"],
            a_f,
        )

    train_dataloader, _, metrics_dataloader, _ = create_dataloaders(cfg)

    def metrics(gen, iter_num):
        run_rollout_metrics(
            cfg=cfg,
            device=settings.device,
            model=gen,
            iter_dataloader=iter(metrics_dataloader),
            iter_num=iter_num,
        )

    adapter = _dmd.Adapter(
        build=lambda: instantiate(cfg.model.architecture),
        prepare=prepare,
        window=lambda gen: int(cfg.dataloader.clip_length) // gen.temporal_downsampling,
        rollout=rollout,
        dmd=dmd,
        fake_loss=fake_loss,
        frozen_parts=lambda m: [m.codec],
        bf16_parts=lambda m: [m.backbone.blocks, m.backbone.state_blocks],
        metrics=metrics,
    )
    _dmd.run(cfg, settings, output_dir, adapter, train_dataloader)


if __name__ == "__main__":
    train()
