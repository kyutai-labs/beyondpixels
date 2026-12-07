"""The Self Forcing (distribution matching) training loop shared by the three world-model
types (scripts/train_{world_model,dual_stream,physical_world_model}_dmd.py). Each model type
supplies an `Adapter`; the loop owns everything else, so the three runs differ only in the
model, never in the procedure:

    per iteration   draw one prompt length for all ranks; the generator rolls out `dmd.steps`
                    frames after the real prompt (differentiable through each frame's last
                    sampler step on generator iterations); the fake score takes one
                    flow-matching step on the (detached) rollout
    every Nth       (N = dmd.fake_per_gen) the generator also takes a DMD step against the
                    frozen teacher and the fake score
    gradients       all-reduced by hand (the generator is idle N-1 iterations in N, which DDP
                    would see as unused parameters); clipped at dmd.clip
    precision       bf16 autocast with its weight-cast cache off (the no-grad sampler steps
                    would otherwise cache casts that the differentiable last step reuses)
    checkpoints     the generator's, with its EMA; the fake score and both optimizers are
                    registered for resuming. The result loads like any checkpoint of its type.
"""

from __future__ import annotations

import time  # noqa: F401
from dataclasses import dataclass
from typing import Any, Callable

import _train
import torch
import torch.distributed as dist
from omegaconf import DictConfig

from training.self_forcing import load_finetune_weights
from training.training_tracker import periodic_event


@dataclass
class Adapter:
    """What the loop needs from a model type. `ctx` is whatever `prepare` returns."""

    build: Callable[[], torch.nn.Module]  # a fresh model on CPU, from cfg.model
    prepare: Callable[[torch.nn.Module, Any, int, int], Any]  # (gen, batch, p, k) -> ctx
    window: Callable[[torch.nn.Module], int]  # frames in one training window
    rollout: Callable[[torch.nn.Module, Any, bool], Any]  # (gen, ctx, grad) -> generated
    dmd: Callable[
        [torch.nn.Module, torch.nn.Module, Any, Any], tuple
    ]  # (teacher, fake, ctx, gen) -> (loss, stats)
    fake_loss: Callable[[torch.nn.Module, Any, Any], torch.Tensor]  # (fake, ctx, gen) -> loss
    frozen_parts: Callable[[torch.nn.Module], list] = (
        lambda m: []
    )  # modules a copy never needs on GPU
    bf16_parts: Callable[[torch.nn.Module], list] = (
        lambda m: []
    )  # the teacher's weights it may hold in bf16
    metrics: Callable[..., None] | None = None  # (gen, iter_num) -> None, under the EMA


def _all_reduce_grads(model: torch.nn.Module) -> None:
    world = dist.get_world_size()
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad.div_(world)


def _broadcast(model: torch.nn.Module) -> None:
    for t in list(model.parameters()) + list(model.buffers()):
        if t.is_cuda:
            dist.broadcast(t.data, src=0)


def run(cfg: DictConfig, settings, output_dir: str, adapter: Adapter, train_dataloader) -> None:
    device = settings.device
    d = cfg.dmd

    def build(trainable: bool, offload: bool) -> torch.nn.Module:
        m = adapter.build()
        load_finetune_weights(m, d.parent)
        m.to(device)
        m.requires_grad_(False)
        if trainable:
            for prm in m.parameters():
                prm.requires_grad_(True)
            for part in adapter.frozen_parts(m):
                part.requires_grad_(False)
        if offload:
            for part in adapter.frozen_parts(m):
                part.to("cpu")
        return m

    gen = build(True, False)
    fake = build(True, True)
    teacher = build(False, True)
    # The teacher is frozen and only read under autocast: its big weights can live in bf16
    # (never its normalization statistics, which the adapter leaves out).
    for part in adapter.bf16_parts(teacher):
        part.to(torch.bfloat16)
    teacher.eval()
    for m in (gen, fake):
        _broadcast(m)
    if settings.is_main_process:
        _train.log_param_count(gen, "generator (x3: generator, fake score, teacher)")

    trainable = lambda m: [p for p in m.parameters() if p.requires_grad]  # noqa: E731
    opt_gen = torch.optim.AdamW(
        trainable(gen), lr=float(d.lr_gen), betas=(0.0, 0.999), weight_decay=0.0
    )
    opt_fake = torch.optim.AdamW(
        trainable(fake), lr=float(d.lr_fake), betas=(0.0, 0.999), weight_decay=0.0
    )
    tracker, manager = _train.tracker_and_checkpoints(
        cfg, gen, output_dir, device, opt_gen=opt_gen, opt_fake=opt_fake, fake=fake
    )
    start = _train.resume(manager, cfg, output_dir) or 0
    it = iter(train_dataloader)
    k, ratio = int(d.steps), int(d.fake_per_gen)
    rng = torch.Generator(device="cpu").manual_seed(int(cfg.run.seed))
    losses: dict = {}
    iter_num = start

    if adapter.metrics is not None and cfg.metrics.get("metrics_first", False) and start == 0:
        with manager.model_ema.average_parameters():
            adapter.metrics(gen, 0)

    for iter_num in range(start, int(cfg.run.steps)):
        t_wait = time.perf_counter()
        item = next(it)  # (batch, metadata) for most loaders, a bare batch for the DSWM's
        batch = (item[0] if isinstance(item, (tuple, list)) else item).to(device, non_blocking=True)
        tracker.on_data_wait(time.perf_counter() - t_wait)
        t_total = adapter.window(gen)
        # The same prompt length on every rank (one generator seed), so the rollouts match.
        p = int(torch.randint(int(d.min_prompt), t_total - k + 1, (1,), generator=rng))
        gen_step = iter_num % ratio == 0
        losses = {}
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            ctx = adapter.prepare(gen, batch, p, k)
            gen.eval()  # no dropout in the rollout; autograd still flows
            generated = adapter.rollout(gen, ctx, gen_step)
            gen.train()
            if gen_step:
                fake.eval()
                loss_g, stats = adapter.dmd(teacher, fake, ctx, generated)
                fake.train()
                opt_gen.zero_grad(set_to_none=True)
                loss_g.backward()
                _all_reduce_grads(gen)
                losses["grad_norm_gen"] = torch.nn.utils.clip_grad_norm_(
                    trainable(gen), float(d.clip)
                )
                opt_gen.step()
                manager.model_ema.step()
                losses |= {"loss_gen": loss_g.detach()} | stats
            detached = (
                tuple(g.detach() for g in generated)
                if isinstance(generated, tuple)
                else generated.detach()
            )
            loss_f = adapter.fake_loss(fake, ctx, detached)
        opt_fake.zero_grad(set_to_none=True)
        loss_f.backward()
        _all_reduce_grads(fake)
        losses["grad_norm_fake"] = torch.nn.utils.clip_grad_norm_(trainable(fake), float(d.clip))
        opt_fake.step()
        losses["loss_fake"] = loss_f.detach()
        losses["loss_total"] = losses["loss_fake"] + losses.get(
            "loss_gen", torch.zeros((), device=device)
        )
        losses["prompt_frames"] = torch.tensor(float(p), device=device)
        tracker.on_batch_processed(batch, losses)
        _train.log_step(cfg, iter_num, tracker, opt_gen, losses)
        _train.save_checkpoint(manager, iter_num, losses)
        if adapter.metrics is not None and periodic_event(
            iter_num, d.get("metrics_every", "10%"), cfg.run.steps, include_0=False
        ):
            gen.eval()
            with manager.model_ema.average_parameters():
                adapter.metrics(gen, iter_num)
            gen.train()

    _train.save_checkpoint(manager, iter_num, losses, final=True)
    _train.logger.info("Done training")
    dist.destroy_process_group()
