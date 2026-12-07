import logging
import re
from pathlib import Path

import torch
from omegaconf import OmegaConf

_WANDB_URL_RE = re.compile(r"https://wandb\.ai/([^/]+)/([^/]+)/runs/([^/]+)")

logger = logging.getLogger(__name__)


def wandb_run_id_from_url(checkpoint: str | Path) -> str | None:
    """Return the W&B run id if `checkpoint` is a W&B run URL, else None.

    Used to re-attach training to the original W&B run when resuming/continuing from it,
    so its history stays in one continuous run.
    """
    match = _WANDB_URL_RE.match(str(checkpoint))
    return match.group(3) if match else None


def resume_wandb_run_id(continue_from: str | Path | None, output_dir: str | Path) -> str | None:
    """W&B run id to re-attach to when resuming into ``output_dir``, or None to start fresh.

    So crash recovery / auto-resume continues the *same* W&B run rather than opening a new one:
    - a W&B-URL ``continue_from`` carries the id directly;
    - a local ``continue_from`` reads the ``wandb_run_id.txt`` sidecar in the source run's dir;
    - otherwise (auto-resume into the same output_dir), read the sidecar there.

    Keying off the sidecar means a *crashed fine-tune* (which wrote one on its first launch)
    re-attaches on resubmit, while a brand-new run (no sidecar yet) gets a fresh run.
    """
    if continue_from:
        run_id = wandb_run_id_from_url(continue_from)
        if run_id is not None:
            return run_id
        try:
            source_output_dir = resolve_checkpoint(continue_from).parent.parent
        except (FileNotFoundError, ValueError):
            source_output_dir = None
        if source_output_dir is not None:
            sidecar = source_output_dir / "wandb_run_id.txt"
            if sidecar.is_file():
                return sidecar.read_text().strip()

    sidecar = Path(output_dir) / "wandb_run_id.txt"
    if sidecar.is_file():
        return sidecar.read_text().strip()
    return None


def _find_latest_checkpoint(output_dir: Path) -> Path:
    """Find the latest checkpoint-{step}/checkpoint.pth in an output directory."""
    checkpoint_dirs = sorted(
        output_dir.glob("checkpoint-*/checkpoint.pth"),
        key=lambda p: int(p.parent.name.split("-")[1]),
    )
    if not checkpoint_dirs:
        raise FileNotFoundError(f"No checkpoints found in {output_dir}")
    checkpoint_path = checkpoint_dirs[-1]
    logger.info(f"Resolved to latest checkpoint: {checkpoint_path}")
    return checkpoint_path


def resolve_checkpoint(checkpoint: str | Path) -> Path:
    """Resolve a checkpoint path from a local path or W&B run URL.

    Accepts:
    - A direct path to a checkpoint.pth file
    - A checkpoint directory (checkpoint-{step}/) containing checkpoint.pth
    - An output directory containing checkpoint-{step}/ subdirectories (picks latest)
    - A W&B run URL like https://wandb.ai/entity/project/runs/run_id/overview
    - A released checkpoint, `hf:<key>` (or a missing `checkpoints/<key>`, `$CKPT_ROOT/<key>`):
      downloaded from the Hugging Face Hub on first use (training.hub)
    """
    from training import hub

    if hub.release_ref(checkpoint) is not None:
        checkpoint = hub.resolve_path(checkpoint)
    if not isinstance(checkpoint, Path):
        # First check if it's a W&B URL; if so, resolve to the run's output_dir
        match = _WANDB_URL_RE.match(checkpoint)
        if match:
            entity, project, run_id = match.groups()

            import wandb

            api = wandb.Api()
            run = api.run(f"{entity}/{project}/{run_id}")
            output_dir = Path(run.config["run"]["output_dir"])
            logger.info(f"W&B run output_dir for {checkpoint}: {output_dir}")
            return _find_latest_checkpoint(output_dir)

    path = Path(checkpoint)

    # Direct path to a .pth file
    if path.suffix == ".pth":
        return path

    # A checkpoint-{step} dir containing checkpoint.pth
    if (path / "checkpoint.pth").is_file():
        return path / "checkpoint.pth"

    # An output dir containing checkpoint-{step}/ subdirectories
    return _find_latest_checkpoint(path)


def checkpoint_step(checkpoint_path: str | Path) -> int | None:
    """The training step a checkpoint was saved at, from its `checkpoint-<step>` directory; None
    for a released checkpoint (a directory named by its key)."""
    match = re.fullmatch(r"checkpoint-(\d+)", Path(checkpoint_path).parent.name)
    return int(match.group(1)) if match else None


def checkpoint_name(checkpoint_path: str | Path) -> str:
    """A short name for a checkpoint: its run's directory, or a released checkpoint's own."""
    path = Path(checkpoint_path)
    return path.parents[2].name if checkpoint_step(path) is not None else path.parent.name


def find_config(checkpoint_path: str | Path, filename: str) -> Path:
    """The run config `filename` a training run saved in a parent directory of its checkpoint."""
    for parent in Path(checkpoint_path).parents:
        if (parent / filename).exists():
            return parent / filename
    raise FileNotFoundError(
        f"Could not find '{filename}' in parent directories of {checkpoint_path}. "
        "Save the config file alongside the checkpoint."
    )


def save_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    config_filename: str,
    extra_data: dict | None = None,
) -> None:
    """Save `model`'s state dict, plus `extra_data`, next to its run config."""
    find_config(checkpoint_path, config_filename)
    extra_data = extra_data or {}
    assert "state_dict" not in extra_data, "extra_data cannot overwrite the state dict"
    torch.save({"state_dict": model.state_dict(), **extra_data}, checkpoint_path)


def load_architecture_config(checkpoint_path: str | Path, filename: str) -> dict:
    """`model.architecture.config` of the run config next to a checkpoint, resolved."""
    config = OmegaConf.to_container(
        OmegaConf.load(find_config(checkpoint_path, filename)).model.architecture.config,
        resolve=True,
    )
    assert isinstance(config, dict)
    return config


#: State-dict keys of the frozen DINOv3 backbone. Released checkpoints ship without them (Meta's
#: DINOv3 licence); scripts/strip_dino.py removes them.
DINO_KEY = "rae_dino.dino_model."


def load_state(model: torch.nn.Module, state_dict: dict) -> None:
    """`model.load_state_dict(state_dict)`, strict except that DINOv3 backbone keys may be absent:
    the model then keeps the pretrained DINOv3 it was built with (DINOV3_WEIGHTS_DIR)."""
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    other = [k for k in missing if DINO_KEY not in k]
    if unexpected or other:
        raise RuntimeError(f"state dict mismatch: missing {other[:5]}, unexpected {unexpected[:5]}")
    if missing and not all(
        getattr(m, "pretrained", True) for m in model.modules() if hasattr(m, "dino_model")
    ):
        import os

        where = (
            f"DINOV3_WEIGHTS_DIR={os.environ['DINOV3_WEIGHTS_DIR']} does not hold them"
            if os.environ.get("DINOV3_WEIGHTS_DIR")
            else "DINOV3_WEIGHTS_DIR is unset and the torch hub checkpoints dir does not hold them"
        )
        raise FileNotFoundError(
            f"this checkpoint ships without the DINOv3 weights ({where}): download "
            "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth from Meta "
            "(https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/, DINOv3 "
            "licence) and export DINOV3_WEIGHTS_DIR=<the directory holding it>"
        )


def load_weights(model, checkpoint_path: str | Path, device=None, drop_prefix: str | None = None):
    """Load a save_checkpoint checkpoint into `model` (strictly, minus any state-dict key
    starting with `drop_prefix`); the rest of the checkpoint becomes `info_from_checkpoint`."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state_dict = checkpoint["state_dict"]
    if drop_prefix is not None:
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith(drop_prefix)}
    load_state(model, state_dict)
    model.info_from_checkpoint = {k: v for k, v in checkpoint.items() if k != "state_dict"}
    return model
