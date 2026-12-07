"""Store the frozen codec's latents for every recording of a webdataset, once.

The renderer trains on a frozen RAE codec whose encoder (DINOv3 ViT-L) is 44% of a training
step's FLOPs and needs the full video decoded on the CPU. Its output is deterministic (no
bottleneck noise; a temporally downsampling encoder fuses fixed groups of consecutive frames
and nothing else), so it can be computed once and read back as the "latents" modality of
`data.unified_dataset`.

Output: `<output_dir>/<shard name>` with one `<key>.latents.safetensors` member per recording
(tensor "z", (n_frames // temporal_downsampling, c, h, w) bf16 - the codec's raw output,
normalized by the renderer; a trailing partial frame group is dropped), in the shard's own
recording order, plus `<output_dir>/manifest.json` naming the codec, the frame resolution and
the temporal downsampling the latents were computed with. Existing outputs are skipped, so a
requeued job resumes; each shard is written to a temporary name and renamed when complete.

    python scripts/precompute_renderer_latents.py --index .../index.json --output-dir ... \
        --codec-checkpoint <path or wandb url> --shards dataset_00.tar dataset_01.tar
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from queue import Queue

import safetensors.torch
import torch
from torchcodec.decoders import VideoDecoder

from codec.video_codec import VideoCodec
from data.unified_dataset import LATENTS_EXTENSION, split_member_name
from neural_renderer.metrics import RENDER_HEIGHT, RENDER_WIDTH
from training.checkpoints import resolve_checkpoint

logger = logging.getLogger("precompute_renderer_latents")

DECODE_CHUNK = 256  # default frames decoded at a time; --decode-chunk overrides
VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv")


def load_encoder(
    codec_checkpoint: str,
    device: torch.device,
    batch_frames: int,
    compile: bool = True,
    decode_chunk: int = DECODE_CHUNK,
    compile_mode: str | None = None,
    size: tuple[int, int] = (RENDER_HEIGHT, RENDER_WIDTH),
):
    codec = VideoCodec.load_from_checkpoint(resolve_checkpoint(codec_checkpoint), device=device)
    codec.requires_grad_(False).eval()
    td = codec.temporal_downsampling
    assert decode_chunk % td == 0 and batch_frames % td == 0, (
        f"chunks of {decode_chunk} and batches of {batch_frames} frames must hold whole groups"
    )
    # Every call is padded up to `batch_frames`, so a batch wider than the chunk it comes from
    # spends the difference encoding padding.
    assert batch_frames <= decode_chunk, (
        f"batch of {batch_frames} frames over chunks of {decode_chunk} is mostly padding"
    )
    encode = (
        torch.compile(codec.encode, dynamic=False, mode=compile_mode) if compile else codec.encode
    )

    @torch.no_grad()
    def encode_frames(frames: torch.Tensor) -> torch.Tensor:
        """(n <= batch_frames, 3, H, W) native-resolution uint8 -> (n // td, c, h, w) bf16 raw
        latents; frames past the last whole group are dropped. The resize to the codec's
        resolution happens on the GPU in float, as VideoCodec.preprocess_batch does in training.
        The encoder always sees `batch_frames` frames (the tail is padded with copies of its last
        group) so the compiled graph has one shape."""
        n = frames.shape[0] - frames.shape[0] % td
        frames = frames[:n]
        if n < batch_frames:
            pad = frames[-td:].repeat((batch_frames - n) // td, 1, 1, 1)
            frames = torch.cat([frames, pad])
        video = frames.to(device, non_blocking=True).float() / 255.0
        video = torch.nn.functional.interpolate(video, size, mode="bilinear", antialias=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, out = encode(video[None], trim_video=False)
        return out.z[0, : n // td].to(torch.bfloat16)

    return encode_frames, td


def video_members(tar: tarfile.TarFile):
    """(key, bytes) of the video members of an open tar, in order."""
    for member in tar:
        if not member.isfile():
            continue
        key, ext = split_member_name(os.path.basename(member.name))
        if ext.lower() not in VIDEO_EXTENSIONS:
            continue
        f_obj = tar.extractfile(member)
        assert f_obj is not None
        yield key, f_obj.read()


def decode_chunks(video_bytes: bytes, pin: bool = True, decode_chunk: int = DECODE_CHUNK):
    """Yield (start, n_chunks, frames uint8 (n, 3, H, W) at native resolution) over a recording,
    one chunk at a time - a whole 576p recording is several GB."""
    decoder = VideoDecoder(video_bytes, device="cpu", num_ffmpeg_threads=1)
    n_frames = decoder.metadata.num_frames
    n_chunks = -(-n_frames // decode_chunk)
    for start in range(0, n_frames, decode_chunk):
        stop = min(start + decode_chunk, n_frames)
        frames = decoder.get_frames_in_range(start, stop).data
        yield start, n_chunks, frames.pin_memory() if pin else frames


def encode_shard(
    shard_path: Path,
    out_path: Path,
    encode_frames,
    td: int,
    decode_threads: int,
    batch_frames: int,
    pin: bool = True,
    max_recordings: int | None = None,
    decode_chunk: int = DECODE_CHUNK,
) -> int:
    """Encode every recording of one video shard into `out_path`; returns the frame count.

    Decoding is the CPU cost, so recordings are decoded on `decode_threads` threads, chunk by
    chunk, into a bounded queue; the caller's thread encodes chunks on the GPU as they land
    and writes each recording when all its chunks are done."""
    # Decoded chunks are pinned host memory (450 MB each at 576p): a short queue bounds that
    # while still buffering seconds of encoder work.
    queue: Queue = Queue(maxsize=8)
    end = object()

    def decode_recording(key: str, video_bytes: bytes) -> None:
        try:
            for start, n_chunks, frames in decode_chunks(video_bytes, pin, decode_chunk):
                queue.put((key, start, frames, n_chunks))
        except Exception as e:  # noqa: BLE001 - surfaced in the encoding thread
            queue.put((key, e))

    def read_videos(pool: ThreadPoolExecutor) -> None:
        with tarfile.open(shard_path, "r|*") as tar:
            for i, (key, video_bytes) in enumerate(video_members(tar)):
                if max_recordings is not None and i >= max_recordings:
                    break
                pool.submit(decode_recording, key, video_bytes)
        pool.shutdown(wait=True)
        queue.put(end)

    pending: dict[str, list] = {}  # key -> latent chunks in decode order
    n_frames = 0
    t_wait = 0.0  # time the encoder spent waiting for decoded frames
    tmp_path = out_path.with_suffix(".tmp")
    with ThreadPoolExecutor(max_workers=decode_threads) as pool:
        # The tar read + submissions run beside the encoder so the pool never idles.
        threading.Thread(target=read_videos, args=(pool,), daemon=True).start()
        with tarfile.open(tmp_path, "w") as out_tar:
            while True:
                t0 = time.time()
                item = queue.get()
                t_wait += time.time() - t0
                if item is end:
                    break
                if isinstance(item[1], Exception):
                    raise RuntimeError(f"decoding {item[0]} failed") from item[1]  # noqa: TRY004
                key, start, frames, n_chunks = item
                # A split shorter than one frame group holds no whole group to encode.
                pieces = [f for f in frames.split(batch_frames) if f.shape[0] >= td]
                latents = torch.cat([encode_frames(f) for f in pieces]).cpu() if pieces else None
                pending.setdefault(key, []).append((start, latents))
                if len(pending[key]) < n_chunks:
                    continue
                z = torch.cat([lat for _, lat in sorted(pending.pop(key)) if lat is not None])
                payload = safetensors.torch.save({"z": z})
                info = tarfile.TarInfo(f"{key}{LATENTS_EXTENSION}")
                info.size = len(payload)
                out_tar.addfile(info, io.BytesIO(payload))
                n_frames += z.shape[0]
    assert not pending, f"recordings with missing chunks: {list(pending)}"
    logger.info(f"{shard_path.name}: encoder waited for decoded frames {t_wait / 60:.1f} min")
    tmp_path.rename(out_path)
    return n_frames


def check_chunk_independence(encode_frames, frames: torch.Tensor, td: int) -> None:
    """The stored latents come from arbitrary (group-aligned) chunk boundaries: the encoder must
    not mix frames across groups. Batch-size-dependent kernel choices leave bf16-rounding-level
    differences, so the comparison carries a tolerance rather than demanding equality."""
    joint = encode_frames(frames).float()
    half = td * (frames.shape[0] // (2 * td))
    split = torch.cat([encode_frames(f) for f in frames.split(half)]).float()
    deviation = (joint - split).norm() / joint.norm()
    logger.info(f"chunk-boundary deviation of the latents: {deviation:.2e} (relative RMS)")
    assert deviation < 0.02, "encoder output depends on the batch it is encoded with"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True, help="the dataset's index.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--codec-checkpoint", required=True, help="path or W&B run URL")
    parser.add_argument("--shards", nargs="*", help="shard file names; default: all in the index")
    parser.add_argument("--decode-threads", type=int, default=16)
    parser.add_argument("--batch-frames", type=int, default=256, help="frames per encoder call")
    parser.add_argument(
        "--decode-chunk", type=int, default=DECODE_CHUNK, help="frames decoded at a time"
    )
    parser.add_argument("--compile-mode", default=None, help="torch.compile mode for the encoder")
    parser.add_argument("--no-compile", action="store_true")
    # The codec resolution frames are resized to (dataset.render_height / render_width); the
    # default is the Rocket League codec's.
    parser.add_argument("--height", type=int, default=RENDER_HEIGHT)
    parser.add_argument("--width", type=int, default=RENDER_WIDTH)
    parser.add_argument("--no-pin", action="store_true", help="don't pin decoded frames")
    # Profiling a pipeline variant: encode only the first recordings of each shard and write a
    # chrome trace of the encoder loop.
    parser.add_argument("--max-recordings", type=int, default=None)
    parser.add_argument("--profile", type=Path, default=None, help="chrome-trace output path")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(2)  # the decode threads carry the CPU work

    with open(args.index) as f:
        entries = json.load(f)["entries"]
    shards = args.shards or sorted({e["shard"] for e in entries})
    # Under torchrun every rank takes every WORLD_SIZE-th shard on its own GPU; no process
    # group, so one rank failing does not hang the others. Finished shards are skipped.
    rank, world_size = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    shards = shards[rank::world_size]
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    encode_frames, td = load_encoder(
        args.codec_checkpoint,
        device,
        args.batch_frames,
        compile=not args.no_compile,
        decode_chunk=args.decode_chunk,
        compile_mode=args.compile_mode,
        size=(args.height, args.width),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    manifest = {
        "codec_checkpoint": str(resolve_checkpoint(args.codec_checkpoint)),
        "height": args.height,
        "width": args.width,
        "dtype": "bfloat16",
        "temporal_downsampling": td,
        "layout": "(n_frames // temporal_downsampling, c, h, w), raw codec output",
    }
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == manifest, f"{manifest_path} differs"
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    for shard in shards:
        out_path = args.output_dir / shard
        if out_path.exists():
            logger.info(f"{shard}: already done, skipping")
            continue
        shard_path = args.index.parent / shard
        t0 = time.time()
        with tarfile.open(shard_path, "r|*") as tar:
            _, first_video = next(video_members(tar))
        first_chunk = next(decode_chunks(first_video, decode_chunk=args.decode_chunk))[2]
        check_chunk_independence(encode_frames, first_chunk[: 8 * td], td)
        profiler = (
            torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CUDA,
                    torch.profiler.ProfilerActivity.CPU,
                ]
            )
            if args.profile
            else nullcontext()
        )
        with profiler as prof:
            n_frames = encode_shard(
                shard_path,
                out_path,
                encode_frames,
                td,
                args.decode_threads,
                args.batch_frames,
                pin=not args.no_pin,
                max_recordings=args.max_recordings,
                decode_chunk=args.decode_chunk,
            )
        if args.profile:
            prof.export_chrome_trace(str(args.profile))
            logger.info(f"trace written to {args.profile}")
        dt = time.time() - t0
        logger.info(f"{shard}: {n_frames} frames in {dt / 60:.1f} min ({n_frames / dt:.0f} fps)")


if __name__ == "__main__":
    main()
