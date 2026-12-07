"""This script will generate videos and compare them to a given dataset to evaluate the following metrics
- FID (Frechet Inception Distance)
- FDD (Frechet DINO Distance — more semantically meaningful than pixel FID for video)
- FVD (FID for videos)
- PSNR
- SSIM
- LPIPS
- Temporal consistency (pixel space, relative difference)
"""

import itertools
import logging
import os
import shutil
from pathlib import Path

import hydra
import torch
import torch.distributed as dist
import wandb
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from tqdm import tqdm

from codec.video_codec import VideoCodec
from data.unified_dataset import create_unified_dataloader
from training.distributed_utils import set_up_distributed
from training.validation.eval_pipeline import VideoMetricsConfig
from training.validation.frechet import FrechetDinoDistanceMetric
from training.validation.image_metrics import (
    DistributedLPIPS,
    DistributedSSIM,
    DistributedTemporalConsistency,
    PSNRMetric,
)

logger = logging.getLogger(__name__)


class CodecEvaluator:
    def __init__(self, checkpoint_path: str, fid_batch_size: int = 64):
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.device = torch.device(f"cuda:{self.rank}" if torch.cuda.is_available() else "cpu")

        self.codec = VideoCodec.load_from_checkpoint(checkpoint_path, device=self.device).eval()
        self.codec.requires_grad_(False)

        self.psnr_evaluator = PSNRMetric(device=self.device)
        self.fdd_evaluator = FrechetDinoDistanceMetric().to(self.device)
        self.lpips_evaluator = DistributedLPIPS(device=self.device)
        self.ssim_evaluator = DistributedSSIM(device=self.device)
        self.temporal_evaluator = DistributedTemporalConsistency(device=self.device)
        self.fid_batch_size = fid_batch_size

        # Load the FVD model once, not per evaluate() call. Rank 0 downloads first so other
        # ranks always load from a fully-written cache.
        if self.rank != 0:
            dist.barrier()
        # Only used using evals where it's installed separately, so only import locally
        from cdfvd import fvd as _fvd_module

        self.fvd_evaluator = _fvd_module.cdfvd("i3d")
        if self.rank == 0:
            dist.barrier()

    @torch.no_grad()
    def evaluate(
        self,
        dataloader: torch.utils.data.DataLoader,
        output_dir: Path,
        num_batches: int,
        num_frames_for_fid: int = -1,
    ):
        out_metrics: dict | None = None
        gen_path, ref_path = output_dir / "tmp_gen", output_dir / "tmp_ref"

        if self.rank == 0:
            if gen_path.exists():
                shutil.rmtree(gen_path)
            if ref_path.exists():
                shutil.rmtree(ref_path)
            os.makedirs(gen_path, exist_ok=True)
            os.makedirs(ref_path, exist_ok=True)

        dist.barrier()

        # Only accumulate on rank 0 to avoid wasting memory on other ranks
        all_gen_vids: list[torch.Tensor] = []
        all_ref_vids: list[torch.Tensor] = []
        self.psnr_evaluator.reset()
        self.fdd_evaluator.reset()
        self.lpips_evaluator.reset()
        self.ssim_evaluator.reset()
        self.temporal_evaluator.reset()

        for i, (batch, _metadata) in tqdm(
            enumerate(dataloader), total=num_batches, disable=(self.rank != 0)
        ):
            batch = batch.to(self.device)

            # output_video is in [-1, 1]; convert to [0, 1] for all metrics
            generated = (self.codec(batch).output_video * 0.5 + 0.5).clamp(0, 1)
            # [0, 1] as it is preprocessed in-place when we call `self.codec(batch)`
            real = batch.video

            B, T = generated.shape[:2]

            self.psnr_evaluator.update(generated, real)
            self.fdd_evaluator.update(generated, real)
            self.lpips_evaluator.update(generated, real)
            self.ssim_evaluator.update(generated, real)
            self.temporal_evaluator.update(generated, real)

            # Save frames for FID (uint8 [0, 255])
            gen_u8 = (generated.cpu() * 255).to(torch.uint8)
            ref_u8 = (real.cpu() * 255).to(torch.uint8)

            for b in range(B):
                frame_stride = 1 if num_frames_for_fid < 0 else max(1, T // num_frames_for_fid)
                for t in range(0, T, frame_stride):
                    fn = f"v_{i}_b{b}_t{t}_{self.rank}.png"
                    self._save_tensor_as_img(gen_u8[b, t], os.path.join(gen_path, fn))
                    self._save_tensor_as_img(ref_u8[b, t], os.path.join(ref_path, fn))

            if self.rank == 0:
                all_gen_vids.append(gen_u8)
                all_ref_vids.append(ref_u8)

        dist.barrier()

        logger.info("Evaluating PSNR...")
        psnr_score = self.psnr_evaluator.compute_and_reset()
        logger.info("Evaluating FDD...")
        fdd_score = self.fdd_evaluator.compute()  # handles its own all_reduce internally
        lpips_score = self.lpips_evaluator.compute_and_reset().item()
        ssim_score = self.ssim_evaluator.compute_and_reset().item()
        temporal_score = self.temporal_evaluator.compute_and_reset().item()

        if self.rank == 0:
            # Only used using evals where it's installed separately, so only import locally
            from pytorch_fid.fid_score import calculate_fid_given_paths

            logger.info("Evaluating FID...")
            fid_score = calculate_fid_given_paths(
                [gen_path.as_posix(), ref_path.as_posix()], self.fid_batch_size, self.device, 2048
            )

            logger.info("Evaluating FVD...")
            # cat → (N, T, C, H, W) uint8 [0, 255]
            gen_tensor = torch.cat(all_gen_vids, dim=0)
            ref_tensor = torch.cat(all_ref_vids, dim=0)
            # add_real/fake_stats expect numpy (N, T, H, W, C) uint8 [0, 255]
            self.fvd_evaluator.add_real_stats(ref_tensor.permute(0, 1, 3, 4, 2).numpy())
            self.fvd_evaluator.add_fake_stats(gen_tensor.permute(0, 1, 3, 4, 2).numpy())
            fvd_score = self.fvd_evaluator.compute_fvd_from_stats()

            if gen_path.exists():
                shutil.rmtree(gen_path)
            if ref_path.exists():
                shutil.rmtree(ref_path)

            out_metrics = {
                "fid": fid_score,
                "fvd": fvd_score,
                "fdd": fdd_score.item(),
                "psnr": psnr_score,
                "lpips": lpips_score,
                "ssim": ssim_score,
                "temporal_consistency": temporal_score,
            }

        dist.barrier()
        return out_metrics

    def _save_tensor_as_img(self, tensor: torch.Tensor, path: str) -> None:
        img = Image.fromarray(tensor.permute(1, 2, 0).cpu().numpy())
        img.save(path)


@hydra.main(
    version_base=None,
    config_path="../../../config/eval/metrics/",
    config_name="video_metrics",
)
def eval(cfg: DictConfig):
    distributed_settings = set_up_distributed()
    is_main_process = distributed_settings.is_main_process
    logging.getLogger().setLevel(
        logging.INFO if distributed_settings.is_main_process else logging.WARNING
    )

    config: VideoMetricsConfig = instantiate(cfg)
    evaluator = CodecEvaluator(config.checkpoint)

    codec_cfg = OmegaConf.load(Path(config.checkpoint).parents[1] / "codec_config.yaml")
    webdataset_index = config.index_path or codec_cfg.dataset.test_webdataset_index

    dataloader = create_unified_dataloader(
        index_path=Path(webdataset_index),
        modalities=["video"],
        num_frames=evaluator.codec.config.encoder.video.timesteps,
        batch_size=config.per_device_batch_size,
        num_workers=8,
        target_fps=evaluator.codec.config.encoder.video.fps,
    )

    if config.max_num_samples > 0:
        num_batches = config.max_num_samples // (
            config.per_device_batch_size * dist.get_world_size()
        )
        dataloader = itertools.islice(dataloader, num_batches)
        logger.info(
            f"Using {config.max_num_samples=}, meaning {num_batches} batches "
            f"with batch size {config.per_device_batch_size} on {dist.get_world_size()} processes."
        )
    else:
        num_batches = len(dataloader)  # Already takes sharding into account
        logger.info(
            f"Using the whole dataset, roughly {num_batches} batches "
            "(exact number unknown because of sharding)."
        )

    logger.info(f"Evaluating video metrics on {webdataset_index}")

    metrics = evaluator.evaluate(
        dataloader,
        Path(config.output_dir),
        num_batches=num_batches,
        num_frames_for_fid=config.num_frames_for_fid,
    )

    if is_main_process:
        assert metrics is not None

        for k, v in metrics.items():
            logger.info(f"Final {k.upper()}: {v:.4f}")

        with wandb.init(
            entity=config.wandb_train_entity,
            project=config.wandb_train_project,
            id=str(config.wandb_train_id),
            group=str(config.wandb_train_group) if config.wandb_train_group is not None else "",
            dir=config.output_dir,  # Creates a wandb/ subdir in the output dir
            mode=config.wandb_mode,
            resume="must",
            # These settings ensure that we don't overwrite the W&B metadata of the training run,
            # e.g. the command that was used to launch the training
            settings=wandb.Settings(x_disable_stats=True, x_disable_meta=True),
        ) as train_run:
            train_run.log(
                {
                    "metrics/step": config.wandb_train_steps,
                    **{f"metrics/{k}": v for k, v in metrics.items()},
                },
            )

    dist.barrier()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    eval()
