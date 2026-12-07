from pathlib import Path

import pytest

from training.checkpoints import resume_wandb_run_id, wandb_run_id_from_url

WANDB_URL = "https://wandb.ai/some-entity/world_model/runs/iydatrdk"


@pytest.fixture
def temp_dir(tmp_path: Path) -> Path:
    return tmp_path


def test_wandb_run_id_from_url():
    assert wandb_run_id_from_url(WANDB_URL) == "iydatrdk"
    assert wandb_run_id_from_url(WANDB_URL + "/overview") == "iydatrdk"
    assert wandb_run_id_from_url("/data/foo/checkpoint-10/checkpoint.pth") is None
    assert wandb_run_id_from_url(Path("/data/foo")) is None


def test_resume_wandb_run_id_from_url(temp_dir: Path):
    """A W&B-URL continue_from carries the run id directly (no sidecar needed)."""
    assert resume_wandb_run_id(WANDB_URL, temp_dir) == "iydatrdk"


def test_resume_wandb_run_id_from_output_dir_sidecar(temp_dir: Path):
    """Auto-resume into the same output_dir re-uses the run id stored there."""
    assert resume_wandb_run_id(None, temp_dir) is None  # fresh run: no sidecar yet
    (temp_dir / "wandb_run_id.txt").write_text("run123\n")
    assert resume_wandb_run_id(None, temp_dir) == "run123"


def test_resume_wandb_run_id_from_local_continue_from_sidecar(temp_dir: Path):
    """A local continue_from reads the sidecar saved in the source run's output_dir."""
    source = temp_dir / "source_run"
    ckpt_dir = source / "checkpoint-100"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "checkpoint.pth").write_bytes(b"x")  # resolve_checkpoint targets checkpoint.pth
    (source / "wandb_run_id.txt").write_text("srcrun")
    # continue_from given the checkpoint dir -> resolve to its output_dir sidecar.
    assert resume_wandb_run_id(ckpt_dir, temp_dir / "new_out") == "srcrun"


def test_resume_wandb_run_id_none_when_nothing(temp_dir: Path):
    """No URL, no sidecar anywhere -> start a fresh run."""
    assert resume_wandb_run_id(None, temp_dir / "missing") is None
