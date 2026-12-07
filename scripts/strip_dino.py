"""Write a release copy of a checkpoint without Meta's DINOv3 weights.

Every codec and video-model checkpoint embeds the frozen DINOv3 encoder. Its weights are Meta's,
under the DINOv3 licence, so the release leaves them out and the loaders take them from the
user's own download (DINOV3_WEIGHTS_DIR, see training.checkpoints.load_state).

    cd <repo> && uv run python scripts/strip_dino.py <run dir>/checkpoint-250000 <out dir> --verify

Writes <out dir>/checkpoint.pth (the state dict without `*.dino_model.*` keys, plus the
checkpoint's other entries) and copies the run's *_config.yaml next to it. --verify first checks
that the removed tensors equal Meta's weights (the backbone was frozen), so loading the stripped
file with the user's DINOv3 gives back the same model.
"""

import argparse
import shutil
from pathlib import Path

import torch

from codec.dino_loss import DINO_WEIGHTS

DINO_MARKERS = ("rae_dino.dino_model.", "dino_encoder.dino_model.")


def dino_suffix(key: str) -> str | None:
    """The DINOv3 parameter name of a checkpoint key, or None if it is not a DINOv3 weight."""
    for marker in DINO_MARKERS:
        if marker in key:
            return key.split(marker, 1)[1]
    return None


def verify(dino: dict, variant: str) -> float:
    """Max abs difference between the checkpoint's DINOv3 tensors and Meta's weights."""
    meta = torch.load(DINO_WEIGHTS[variant], map_location="cpu", weights_only=True)
    assert set(dino) == set(meta), sorted(set(dino) ^ set(meta))[:5]
    return max((dino[k].float() - meta[k].float()).abs().max().item() for k in dino)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint", type=Path, help="a checkpoint-<step> dir or its checkpoint.pth")
    ap.add_argument("out", type=Path, help="output dir")
    ap.add_argument("--verify", action="store_true", help="compare the stripped tensors to Meta's")
    ap.add_argument("--variant", default="dinov3_vitl16", choices=sorted(DINO_WEIGHTS))
    args = ap.parse_args()

    src = (
        args.checkpoint if args.checkpoint.suffix == ".pth" else args.checkpoint / "checkpoint.pth"
    )
    ckpt = torch.load(src, map_location="cpu", mmap=True, weights_only=False)
    state = ckpt["state_dict"]
    dino = {dino_suffix(k): v for k, v in state.items() if dino_suffix(k) is not None}
    if not dino:
        raise SystemExit(f"{src} holds no DINOv3 weights")
    if args.verify:
        diff = verify(dino, args.variant)
        print(f"DINOv3 tensors vs Meta's {args.variant}: max abs diff {diff:g}")
        if diff > 0:
            raise SystemExit("the checkpoint's DINOv3 differs from Meta's: not stripping")

    ckpt["state_dict"] = {k: v for k, v in state.items() if dino_suffix(k) is None}
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.out / "checkpoint.pth")
    for config in sorted(src.parent.parent.glob("*_config.yaml")):
        shutil.copy2(config, args.out / config.name)
    n = sum(v.numel() for v in dino.values())
    size = (args.out / "checkpoint.pth").stat().st_size
    print(
        f"{src}: removed {len(dino)} DINOv3 tensors ({n / 1e6:.0f}M params) -> {size / 1e9:.2f} GB"
    )


if __name__ == "__main__":
    main()
