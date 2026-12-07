"""Self Forcing with distribution matching for the SCWM's transition model: scripts/_dmd.py's
loop with physical_world_model.self_forcing_dmd. Same config as train_physical_world_model.py
plus a `dmd` block. The model is small (197M), so all three copies stay in fp32 on the GPU; it
is scored afterwards through the paper renderer (t5_eval.py's protocol)."""

import _dmd
import _train
import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig
from train_physical_world_model import create_dataloaders

from physical_world_model.model import PhysicalWorldModel
from physical_world_model.self_forcing_dmd import (
    dmd_generator_loss,
    fake_score_loss,
    generator_rollout,
)


@hydra.main(
    version_base=None,
    config_path="../packages/training/config",
    config_name="train_physical_world_model",
)
def train(cfg: DictConfig):
    settings = _train.start(cfg)
    output_dir = _train.init_run(
        cfg, _train.default_root("physical_world_model"), PhysicalWorldModel.CONFIG_FILENAME
    )

    def prepare(gen, batch, p, k):
        raw, valid, actions = gen.prepare_batch(batch)
        n = p + k
        return {
            "raw": raw[:, :n],
            "valid": valid[:, :n],
            "actions": actions[:, :n],
            "cond": gen._ego_conditioned,
            "p": p,
            "k": k,
        }

    def rollout(gen, ctx, grad):
        return generator_rollout(
            gen,
            ctx["raw"],
            ctx["valid"],
            ctx["actions"],
            ctx["cond"],
            ctx["p"],
            ctx["k"],
            grad=grad,
        )

    def dmd(teacher, fake, ctx, generated):
        return dmd_generator_loss(
            teacher, fake, ctx["raw"], ctx["valid"], ctx["actions"], ctx["cond"], generated
        )

    def fake_loss(fake, ctx, generated):
        fake._ego_conditioned = ctx["cond"]
        return fake_score_loss(fake, ctx["raw"], ctx["valid"], ctx["actions"], generated)

    probe = instantiate(cfg.model.architecture)
    train_dataloader, _ = create_dataloaders(cfg, probe)
    window = int(probe.config.clip_length)
    del probe

    adapter = _dmd.Adapter(
        build=lambda: instantiate(cfg.model.architecture),
        prepare=prepare,
        window=lambda gen: window,
        rollout=rollout,
        dmd=dmd,
        fake_loss=fake_loss,
    )
    _dmd.run(cfg, settings, output_dir, adapter, train_dataloader)


if __name__ == "__main__":
    train()
