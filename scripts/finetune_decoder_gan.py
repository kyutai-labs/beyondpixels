"""Fine-tune the frozen-encoder codec's DECODER with an adversarial loss (fid_bottleneck study).

The paper codec (an RAE: frozen DINOv3 encoder + learned ViT decoder) was trained with L1 + LPIPS
+ DINO latent consistency and no adversarial term (loss_video_adversarial = 0), and its
reconstructions are the visual floor of every model (gFID ~5.4-5.9). Here only the decoder
trains, on the precomputed latents of the training split (so every world model's latent space is
untouched and the new decoder drops in for the old one), with

    L1 + w_lpips * LPIPS(VGG) + w_gan * hinge-GAN

against a discriminator made of a frozen DINOv3 ViT-S/16 and small trainable heads on four of
its layers (the StyleGAN-T / RAE recipe), with DiffAugment (colour, translation, cutout) on both
real and fake frames. Optionally the latents are noised (`--latent-noise`: sigma ~ U(0, max) in
units of the latent std, on half the clips) so the decoder also learns to map slightly
off-manifold latents - a generated latent is one - onto clean frames.

Checkpoints are whole codec checkpoints (encoder untouched), loadable by
`VideoCodec.load_from_checkpoint`; the evals take `--decoder-checkpoint`. Resumes from its own
latest `training_state.pth` (scavenge-safe; SIGTERM checkpoints and exits).

    torchrun --nproc_per_node=8 scripts/finetune_decoder_gan.py --out <dir> [--steps 10000]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.distributed as dist
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from codec.dino_loss import IMAGENET_MEAN, IMAGENET_STD, load_dinov3
from codec.video_codec import VideoCodec
from data.unified_dataset import create_unified_dataloader
from training.checkpoints import find_config, resolve_checkpoint
from training.distributed_utils import set_up_distributed

logging.basicConfig(format="%(asctime)s %(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)

#: The released codec (training.hub: $CKPT_ROOT/codec, else downloaded from the Hub).
CODEC = "hf:codec"
DATASETS = os.environ.get("DATA_ROOT", "data")
TRAIN_INDEX = f"{DATASETS}/role_multi_260605_576p_20fps_physics_train_label_v4/index.json"
TRAIN_LATENTS = f"{DATASETS}/role_multi_260605_576p_20fps_latents_train"
DINO_S = str(
    Path(os.environ.get("DINOV3_WEIGHTS_DIR", Path(torch.hub.get_dir()) / "checkpoints"))
    / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
)


# --- Discriminator ------------------------------------------------------------------------


def diff_augment(x: torch.Tensor) -> torch.Tensor:
    """DiffAugment (Zhao et al. 2020): colour, translation (1/8), cutout (1/4); x in [-1, 1]."""
    b = x.shape[0]
    dev = x.device
    x = x + (torch.rand(b, 1, 1, 1, device=dev) - 0.5)
    m = x.mean(dim=1, keepdim=True)
    x = (x - m) * (torch.rand(b, 1, 1, 1, device=dev) * 2) + m
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * (torch.rand(b, 1, 1, 1, device=dev) + 0.5) + m
    h, w = x.shape[-2:]
    sh, sw = h // 8, w // 8
    tx = torch.randint(-sh, sh + 1, (b, 1, 1), device=dev)
    ty = torch.randint(-sw, sw + 1, (b, 1, 1), device=dev)
    gy, gx = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    gy = (gy[None] + tx).clamp(0, h - 1)
    gx = (gx[None] + ty).clamp(0, w - 1)
    idx = (gy * w + gx).flatten(1)
    x = x.flatten(2).gather(2, idx[:, None].expand(-1, x.shape[1], -1)).view_as(x)
    ch, cw = h // 4, w // 4
    cy = torch.randint(0, h - ch + 1, (b, 1, 1), device=dev)
    cx = torch.randint(0, w - cw + 1, (b, 1, 1), device=dev)
    yy, xx = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    keep = ~(
        ((yy[None] - cy) >= 0)
        & ((yy[None] - cy) < ch)
        & ((xx[None] - cx) >= 0)
        & ((xx[None] - cx) < cw)
    )
    return x * keep[:, None].to(x.dtype)


class DinoDiscriminator(nn.Module):
    """Frozen DINOv3 ViT-S/16; trainable heads on the patch tokens of `layers`, each a 1x1 conv
    then a 3x3 conv to one logit per patch (plus one from the class token). Frames in [-1, 1]."""

    def __init__(self, layers=(2, 5, 8, 11), width: int = 256):
        super().__init__()
        self.dino = load_dinov3("dinov3_vits16", pretrained=False)
        self.dino.load_state_dict(torch.load(DINO_S, map_location="cpu"))
        self.dino.requires_grad_(False).eval()
        self.layers = layers
        d = self.dino.embed_dim
        self.heads = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(d, width, 1),
                nn.LeakyReLU(0.2),
                nn.Conv2d(width, width, 3, padding=1),
                nn.LeakyReLU(0.2),
                nn.Conv2d(width, 1, 1),
            )
            for _ in layers
        )
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        super().train(mode)
        self.dino.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = ((x * 0.5 + 0.5) - self.mean) / self.std
        feats = self.dino.get_intermediate_layers(x, n=list(self.layers), reshape=True)
        return torch.cat([head(f).flatten(1) for head, f in zip(self.heads, feats)], dim=1)


class PatchDiscriminator(nn.Module):
    """A VQGAN-style PatchGAN on pixels, trained from scratch (spectral norm, no BatchNorm):
    the fallback when a frozen-feature discriminator is fooled by imperceptible perturbations."""

    def __init__(self, ch: int = 64, n_layers: int = 4):
        super().__init__()
        sn = nn.utils.spectral_norm
        layers = [sn(nn.Conv2d(3, ch, 4, 2, 1)), nn.LeakyReLU(0.2)]
        c = ch
        for i in range(1, n_layers):
            c2 = min(ch * 2**i, 512)
            layers += [sn(nn.Conv2d(c, c2, 4, 2 if i < n_layers - 1 else 1, 1)), nn.LeakyReLU(0.2)]
            c = c2
        layers += [sn(nn.Conv2d(c, 1, 4, 1, 1))]
        self.net = nn.Sequential(*layers)
        self.heads = self.net  # what the loop treats as the trainable part

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(1)


# --- Training -----------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--codec", default=CODEC)
    ap.add_argument("--index", default=TRAIN_INDEX, help="train webdataset index")
    ap.add_argument("--latents", default=TRAIN_LATENTS, help="the codec's latent store for it")
    ap.add_argument("--nominal-fps", type=float, default=None, help="ViZDoom: read 17.5 fps as 20")
    ap.add_argument(
        "--omit-replays",
        type=int,
        default=1,
        help="cut goal replays (Rocket League; 0 for ViZDoom)",
    )
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--batch-size", type=int, default=2, help="clips per GPU")
    ap.add_argument("--num-frames", type=int, default=32, help="frames per clip (16 latents)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--disc-lr", type=float, default=2e-4)
    ap.add_argument("--w-lpips", type=float, default=1.0)
    ap.add_argument("--w-gan", type=float, default=0.1)
    ap.add_argument("--gan-frames", type=int, default=8, help="frames per clip the GAN terms see")
    ap.add_argument("--disc-warmup", type=int, default=500, help="steps of discriminator only")
    ap.add_argument("--disc", choices=("dino", "patch"), default="dino")
    ap.add_argument("--latent-noise", type=float, default=0.0, help="max sigma, x latent std")
    ap.add_argument("--checkpoint-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    settings = set_up_distributed()
    device = torch.device("cuda", settings.device)
    rank, world = dist.get_rank(), dist.get_world_size()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed + rank)

    codec = VideoCodec.load_from_checkpoint(resolve_checkpoint(args.codec), device=device)
    info = dict(codec.info_from_checkpoint)
    latent_std = float(info["latent_mean_std"][1])
    codec.encoder.requires_grad_(False)
    decoder = codec.decoder
    decoder.train()
    ddp_dec = DistributedDataParallel(decoder, device_ids=[settings.device])
    disc = (DinoDiscriminator() if args.disc == "dino" else PatchDiscriminator()).to(device)
    # No DDP wrapper on the discriminator: the generator's pass also runs through it, and DDP's
    # gradient hooks would fire on that pass too. Its (small) head gradients are averaged by hand.
    ddp_disc = disc
    disc_params = [p for p in disc.parameters() if p.requires_grad]
    import lpips

    lpips_fn = lpips.LPIPS(net="vgg", verbose=False).to(device).eval().requires_grad_(False)

    opt_g = torch.optim.AdamW(decoder.parameters(), lr=args.lr, betas=(0.5, 0.9), weight_decay=0.0)
    opt_d = torch.optim.AdamW(
        [p for p in disc.parameters() if p.requires_grad],
        lr=args.disc_lr,
        betas=(0.5, 0.9),
        weight_decay=0.0,
    )

    step = 0
    state_path = out / "training_state.pth"
    if state_path.is_file():
        st = torch.load(state_path, map_location=device)
        decoder.load_state_dict(st["decoder"])
        disc.load_state_dict(st["disc"], strict=False)
        opt_g.load_state_dict(st["opt_g"])
        opt_d.load_state_dict(st["opt_d"])
        step = st["step"]
        logger.info(f"Resumed at step {step}")

    loader = create_unified_dataloader(
        index_path=args.index,
        modalities=["video", "latents"] + (["states"] if args.omit_replays else []),
        num_frames=args.num_frames,
        target_fps=20,
        omit_replays=bool(args.omit_replays),
        latents_dir=args.latents,
        **({"nominal_fps": args.nominal_fps} if args.nominal_fps else {}),
        batch_size=args.batch_size,
        seed=args.seed * 1000 + step,
        num_workers=6,
        clips_per_recording=8,
        shuffle_buffer_size=64,
        infinite=True,
    )
    it = iter(loader)

    stop = False

    def on_term(signum, frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGUSR1, on_term)
    cpu_group = dist.new_group(backend="gloo")

    def save(final: bool = False) -> None:
        if rank == 0:
            tmp = out / "training_state.tmp"
            torch.save(
                {
                    "decoder": decoder.state_dict(),
                    "disc": {
                        k: v for k, v in disc.state_dict().items() if not k.startswith("dino.")
                    },
                    "opt_g": opt_g.state_dict(),
                    "opt_d": opt_d.state_dict(),
                    "step": step,
                },
                tmp,
            )
            tmp.replace(state_path)
            # VideoCodec.load_from_checkpoint finds codec_config.yaml next to the run
            src = find_config(resolve_checkpoint(args.codec), "codec_config.yaml")
            if not (out / "codec_config.yaml").exists():
                (out / "codec_config.yaml").write_text(src.read_text())
            ck = out / f"checkpoint-{step}"
            ck.mkdir(exist_ok=True)
            codec.save_checkpoint(ck / "checkpoint.pth", info)
            logger.info(f"Saved {ck}")
        dist.barrier()

    t0 = time.time()
    while step < args.steps:
        batch, _ = next(it)
        batch = batch.to(device, non_blocking=True)
        codec.preprocess_batch(batch)  # video to [0, 1] at the codec's size
        real = batch.video * 2 - 1  # (b, t, 3, H, W) in [-1, 1]
        z = batch.latents.to(torch.float32)[:, : args.num_frames // 2]
        if args.latent_noise > 0:
            sig = torch.rand(z.shape[0], 1, 1, 1, 1, device=device) * args.latent_noise * latent_std
            sig = sig * (torch.rand_like(sig) < 0.5)
            z = z + sig * torch.randn_like(z)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fake = ddp_dec(z)
        fake = fake.float()
        t = real.shape[1]
        gan_t = torch.randperm(t, device=device)[: args.gan_frames]
        real_f = rearrange(real[:, gan_t], "b t c h w -> (b t) c h w")
        fake_f = rearrange(fake[:, gan_t], "b t c h w -> (b t) c h w")

        # Discriminator: hinge.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d_real = ddp_disc(diff_augment(real_f))
            d_fake = ddp_disc(diff_augment(fake_f.detach()))
        loss_d = F.relu(1 - d_real.float()).mean() + F.relu(1 + d_fake.float()).mean()
        opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        for p in disc_params:
            dist.all_reduce(p.grad)
            p.grad /= world
        opt_d.step()

        # Decoder.
        loss_l1 = F.l1_loss(fake, real)
        lp_t = torch.randperm(t, device=device)[: max(1, t // 4)]
        loss_lp = lpips_fn(
            rearrange(fake[:, lp_t], "b t c h w -> (b t) c h w"),
            rearrange(real[:, lp_t], "b t c h w -> (b t) c h w"),
        ).mean()
        loss_g = loss_l1 + args.w_lpips * loss_lp
        loss_adv = torch.zeros((), device=device)
        if step >= args.disc_warmup and args.w_gan > 0:
            # The raw module, not DDP: its heads' grads from this pass are discarded (opt_d
            # zeroes them before its own backward).
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss_adv = -disc(diff_augment(fake_f)).float().mean()
            loss_g = loss_g + args.w_gan * loss_adv
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
        opt_g.step()
        step += 1

        if step % args.log_every == 0 and rank == 0:
            rate = args.log_every / (time.time() - t0)
            t0 = time.time()
            psnr = -10 * torch.log10(F.mse_loss(fake.detach() * 0.5 + 0.5, real * 0.5 + 0.5))
            row = {
                "step": step,
                "l1": loss_l1.item(),
                "lpips": loss_lp.item(),
                "adv": loss_adv.item(),
                "d": loss_d.item(),
                "d_real": d_real.float().mean().item(),
                "d_fake": d_fake.float().mean().item(),
                "psnr": psnr.item(),
                "gnorm": gnorm.item(),
                "it_s": rate,
            }
            logger.info(json.dumps(row))
            with (out / "log.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")

        flag = torch.tensor(int(stop))
        dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=cpu_group)
        if flag.item():
            save()
            logger.warning("SIGTERM: checkpointed, exiting")
            break
        if step % args.checkpoint_every == 0 or step == args.steps:
            save()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
