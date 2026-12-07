"""Training-time visualizations: latents as RGB, captioned videos logged to W&B."""

import logging
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict
from sklearn.decomposition import PCA
from torch import Tensor


def embeddings_pca_to_rgb(
    embeddings: Tensor,
    output_height: int,
    output_width: int,
    n_fit_frames: int | None = None,
) -> Tensor:
    """Project high-dimensional embeddings to RGB via PCA for visualization.

    Args:
        embeddings: Tensor of shape (B, T, C, H, W).
        output_height: Target height for the output RGB images.
        output_width: Target width for the output RGB images.
        n_fit_frames: Number of frames to use when fitting PCA. None means all frames.
            Reducing this speeds up PCA fitting for high-dimensional features (e.g. raw DINO).

    Returns:
        Tensor of shape (B, T, 3, output_height, output_width), dtype uint8.
    """
    b, t, _c, h, w = embeddings.shape

    projected_batches = []
    for i in range(b):
        feats = embeddings[i]  # T, C, H, W
        feats_flat = rearrange(feats, "t c h w -> (t h w) c").float().cpu().numpy()

        if n_fit_frames is None or n_fit_frames >= t:
            fit_flat = feats_flat
        else:
            # Evenly sample n_fit_frames across the sequence for a representative fit.
            indices = torch.linspace(0, t - 1, n_fit_frames).long()
            fit_flat = rearrange(feats[indices], "t c h w -> (t h w) c").float().cpu().numpy()

        pca = PCA(n_components=3, whiten=True)
        pca.fit(fit_flat)

        projected = torch.from_numpy(pca.transform(feats_flat))
        projected = rearrange(projected, "(t h w) c -> t c h w", t=t, h=h, w=w)
        projected_batches.append(projected)

    projected_images = torch.stack(projected_batches, dim=0)  # B, T, 3, H, W

    # Color enhancement (as in DINO notebooks)
    projected_images = torch.nn.functional.sigmoid(projected_images.mul(2.0))

    # Upsample to output resolution
    projected_images = rearrange(projected_images, "b t c h w -> (b t) c h w")
    projected_images = F.interpolate(
        projected_images,
        size=(output_height, output_width),
        mode="bilinear",
        align_corners=False,
    )
    projected_images = rearrange(projected_images, "(b t) c h w -> b t c h w", b=b, t=t)

    return (255.0 * projected_images).clamp(0, 255).to(torch.uint8)


def video_to_uint8(video: torch.Tensor) -> torch.Tensor:
    # Note the shape doesn't really matter
    if video.dtype != torch.uint8:
        # should be a floating point type
        if not torch.is_floating_point(video):
            raise ValueError(
                f"Expected uint8 or floating point video tensor, got dtype {video.dtype}"
            )

        video = torch.clamp(video, 0, 1)
        video = (video * 255).to(torch.uint8)
    return video


def draw_text_on_first_frame(video: torch.Tensor, texts: list[str]) -> torch.Tensor:
    """Draw text labels on the first frame of each batch item.

    Args:
        video: (B, T, C, H, W) uint8 tensor.
        texts: list of length B with text to draw on each item's first frame.
    """
    video = video.clone()
    for i, text in enumerate(texts):
        frame = video[i, 0]  # (C, H, W)
        img = Image.fromarray(rearrange(frame.cpu().numpy(), "c h w -> h w c"))
        draw = ImageDraw.Draw(img, "RGBA")
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        except OSError:
            font = ImageFont.load_default()
        bbox = draw.textbbox((0, 0), text, font=font)
        text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        padding = 4
        draw.rectangle(
            [4, 4, 4 + text_w + 2 * padding, 4 + text_h + 2 * padding],
            fill=(0, 0, 0, 180),
        )
        draw.text((4 + padding, 4 + padding), text, fill="white", font=font)
        video[i, 0] = torch.from_numpy(rearrange(np.array(img)[..., :3], "h w c -> c h w"))
    return video


def write_video_ffmpeg(
    filename: str | Path, video_tensor: torch.Tensor, fps: float = 10, crf: int = 23
) -> None:
    """Write a (T, C, H, W) video with ffmpeg (libx264)."""
    video_np = video_to_uint8(video_tensor).permute(0, 2, 3, 1).detach().cpu().numpy()
    _, H, W, _ = video_np.shape
    cmd = [
        *("ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{W}x{H}"),
        *("-pix_fmt", "rgb24", "-r", str(fps), "-i", "-"),
        *("-vcodec", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p"),
        str(filename),
    ]
    res = subprocess.run(cmd, input=video_np.tobytes(), capture_output=True, timeout=120)
    if res.returncode:
        raise RuntimeError(f"ffmpeg failed ({res.returncode}):\n{res.stderr.decode()}")


class VideoForWandb(BaseModel):
    """A video (with an optional caption) to be logged to Weights & Biases."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    video: torch.Tensor
    caption: str | None = None


@contextmanager
def videos_for_wandb(videos: dict[str, VideoForWandb], fps: float = 10) -> Iterator[dict]:
    """Context manager that encodes video tensors to temp files and yields wandb.Video objects.

    This is a context manager so that temporary files are properly cleaned up after use.

    Creating wandb.Video from a video Tensor directly can hang in some cases (why??), crashing the
    training. Writing the video to a temporary file first and uploading that seems to work reliably.
    """
    import wandb

    tmp_files: list[tempfile._TemporaryFileWrapper] = []
    try:
        wandb_videos: dict[str, wandb.Video] = {}
        for key, value in videos.items():
            f = tempfile.NamedTemporaryFile(suffix=".mp4", delete=True)
            tmp_files.append(f)
            write_video_ffmpeg(f.name, videos_to_grid(value.video).cpu(), fps=fps)
            wandb_videos[key] = wandb.Video(f.name, format="mp4", caption=value.caption)

        yield wandb_videos
    finally:  # Clean up even if there is an exception
        for f in tmp_files:
            f.close()


def videos_to_grid(video: torch.Tensor) -> torch.Tensor:
    """Arrange a batch of videos into a grid. Ported from `wandb`."""
    if video.ndim < 4:
        raise ValueError("Video must be at least 4 dimensions: time, channels, height, width")
    if video.ndim == 4:
        video = video.unsqueeze(0)
    b, t, c, h, w = video.shape

    if video.dtype != torch.uint8:
        logging.warning("Converting video data to uint8")
        video = video.to(torch.uint8)

    def is_power2(num: int) -> bool:
        return num != 0 and ((num & (num - 1)) == 0)

    # pad to nearest power of 2, all at once
    if not is_power2(video.shape[0]):
        len_addition = int(2 ** video.shape[0].bit_length() - video.shape[0])
        video = torch.cat(
            (video, torch.zeros(len_addition, t, c, h, w, dtype=video.dtype, device=video.device)),
            dim=0,
        )

    n_rows = 2 ** ((b.bit_length() - 1) // 2)
    video = rearrange(video, "(n_rows n_cols) t c h w -> t c (n_rows h) (n_cols w)", n_rows=n_rows)

    return video
