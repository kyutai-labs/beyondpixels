from pathlib import Path

import pytest
import torch

from training.checkpoint_manager import CheckpointManager


class MockModel(torch.nn.Module):
    """Simple mock model for testing checkpointing"""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(10, 10)

    def save_checkpoint(self, path: Path, extra_data: dict):
        """Mock save_checkpoint, matching the real {"state_dict": ..., **extra} format."""
        torch.save({"state_dict": self.state_dict(), **extra_data}, path)


class Counter:
    """Minimal stateful component (state_dict / load_state_dict) for registry tests."""

    def __init__(self, value: int = 0):
        self.value = value

    def state_dict(self) -> dict:
        return {"value": self.value}

    def load_state_dict(self, state_dict: dict) -> None:
        self.value = state_dict["value"]


def _make_manager(model: MockModel, checkpoint_dir, **kwargs) -> CheckpointManager:
    """Build a manager and register an optimizer, matching real training usage."""
    manager = CheckpointManager(model, checkpoint_dir=checkpoint_dir, **kwargs)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    manager.register({"optimizer": optimizer})
    return manager


@pytest.fixture
def temp_checkpoint_dir(tmp_path: Path) -> Path:
    return tmp_path


def assert_checkpoints(checkpoint_dir: Path, expected_steps: list[int]):
    """Helper to verify which checkpoints exist and which don't

    Args:
        checkpoint_dir: Directory containing checkpoints
        expected_steps: List of steps that should exist
    """
    existing_checkpoints = sorted(
        (p.name for p in checkpoint_dir.glob("checkpoint-*")),
        key=lambda name: int(name.removeprefix("checkpoint-")),
    )
    assert existing_checkpoints == [f"checkpoint-{step}" for step in expected_steps], (
        f"Mismatch in existing checkpoints, {existing_checkpoints=} {expected_steps=}"
    )

    for step in expected_steps:
        ckpt_path = checkpoint_dir / f"checkpoint-{step}"
        assert ckpt_path.exists(), f"Checkpoint {step} should exist"
        assert (ckpt_path / "checkpoint.pth").exists(), f"checkpoint.pth missing for step {step}"
        assert (ckpt_path / "training_state.pth").exists(), (
            f"training_state.pth missing for step {step}"
        )


@pytest.mark.parametrize("final_step", [300, 350])
def test_final_checkpoint_cleans_up(temp_checkpoint_dir: Path, final_step: int):
    """The final checkpoint, at the last regular one's step or later, is the one kept."""
    manager = _make_manager(
        MockModel(), checkpoint_dir=temp_checkpoint_dir, save_every=100, keep_recent=2
    )
    for step in (100, 200, 300):
        manager.maybe_save_checkpoint(step, {"epoch": 1})
    assert_checkpoints(temp_checkpoint_dir, expected_steps=[200, 300])

    manager.maybe_save_checkpoint(final_step, {"epoch": 1}, final=True)
    assert_checkpoints(temp_checkpoint_dir, expected_steps=[final_step])


def test_permanent_checkpoints_are_kept(temp_checkpoint_dir: Path):
    """Test that permanent checkpoints are not deleted while temporary ones are"""
    model = MockModel()
    manager = _make_manager(
        model,
        checkpoint_dir=str(temp_checkpoint_dir),
        save_every=100,
        keep_recent=2,
        keep_permanent_every=500,
    )

    extra_data = {}

    # Save checkpoints including permanent ones
    manager.maybe_save_checkpoint(100, extra_data)
    manager.maybe_save_checkpoint(200, extra_data)
    manager.maybe_save_checkpoint(300, extra_data)
    manager.maybe_save_checkpoint(400, extra_data)
    manager.maybe_save_checkpoint(500, extra_data)  # Permanent

    # At this point: 500 is permanent, 300 and 400 are recent
    assert_checkpoints(temp_checkpoint_dir, expected_steps=[300, 400, 500])

    # Continue saving more checkpoints
    manager.maybe_save_checkpoint(600, extra_data)
    manager.maybe_save_checkpoint(700, extra_data)

    # Permanent 500 should still exist, along with recent 600 and 700
    assert_checkpoints(temp_checkpoint_dir, expected_steps=[500, 600, 700])

    # Save another permanent checkpoint
    manager.maybe_save_checkpoint(800, extra_data)
    manager.maybe_save_checkpoint(900, extra_data)
    manager.maybe_save_checkpoint(1000, extra_data)  # Permanent

    # Both permanent checkpoints should exist along with recent temporary ones
    assert_checkpoints(temp_checkpoint_dir, expected_steps=[500, 800, 900, 1000])

    # Same step as last permanent checkpoint
    manager.maybe_save_checkpoint(1000, extra_data, final=True)

    assert_checkpoints(temp_checkpoint_dir, expected_steps=[500, 1000])


def test_save_then_resume_round_trip(temp_checkpoint_dir: Path):
    """A fresh manager restores every registered component from a saved checkpoint."""
    model = MockModel()
    manager = CheckpointManager(model, checkpoint_dir=temp_checkpoint_dir, save_every=1)
    manager.register({"counter": Counter(42)})
    manager.maybe_save_checkpoint(5, {"epoch": 1}, final=True)

    # New run resuming from the saved checkpoint dir (latest checkpoint is picked).
    fresh_counter = Counter(0)
    fresh_manager = CheckpointManager(MockModel(), checkpoint_dir=temp_checkpoint_dir)
    fresh_manager.register({"counter": fresh_counter})

    start_step = fresh_manager.continue_from(temp_checkpoint_dir)

    assert start_step == 6  # saved_step + 1
    assert fresh_counter.value == 42


def test_resume_restores_model_ema(temp_checkpoint_dir: Path):
    """The model-weights EMA (shadow params + bias-correction count) survives a resume."""
    model = MockModel()
    manager = CheckpointManager(
        model, checkpoint_dir=temp_checkpoint_dir, save_every=1, model_ema_decay=0.9
    )
    # Drive the EMA away from the initial weights so restoring it is meaningful.
    for value in (1.0, 2.0, 3.0):
        with torch.no_grad():
            model.linear.weight.fill_(value)
        manager.model_ema.step()
    manager.maybe_save_checkpoint(4, final=True)

    saved_count = manager.model_ema.count
    saved_shadow = manager.model_ema.state["linear.weight"].clone()
    assert saved_count > 0.0

    # A fresh run restores the EMA through the registry, count included.
    fresh_manager = CheckpointManager(
        MockModel(), checkpoint_dir=temp_checkpoint_dir, model_ema_decay=0.9
    )
    fresh_manager.continue_from(temp_checkpoint_dir)

    assert fresh_manager.model_ema.count == saved_count
    assert torch.allclose(fresh_manager.model_ema.state["linear.weight"], saved_shadow)


def test_finetune_from_restores_only_model(temp_checkpoint_dir: Path):
    """Fine-tune path loads model weights from checkpoint.pth but no other state."""
    model = MockModel()
    with torch.no_grad():
        model.linear.weight.fill_(1.234)
    manager = CheckpointManager(model, checkpoint_dir=temp_checkpoint_dir, save_every=1)
    manager.register({"counter": Counter(99)})
    manager.maybe_save_checkpoint(7, {"latent_mean_std": [0.5, 2.0]}, final=True)

    # Fresh run: model weights come from the checkpoint, the counter must NOT.
    fresh_model = MockModel()
    fresh_counter = Counter(0)
    fresh_manager = CheckpointManager(fresh_model, checkpoint_dir=temp_checkpoint_dir)
    fresh_manager.register({"counter": fresh_counter})

    extra = fresh_manager.finetune_from(temp_checkpoint_dir)

    assert torch.allclose(
        fresh_model.linear.weight, torch.full_like(fresh_model.linear.weight, 1.234)
    )
    assert fresh_counter.value == 0  # optimizer / other components untouched
    assert extra["latent_mean_std"] == [0.5, 2.0]


def test_latest_checkpoint_discovered_for_auto_resume(temp_checkpoint_dir: Path):
    """A fresh manager over an existing output_dir discovers the latest checkpoint.

    This is what the train scripts rely on to auto-resume a crashed run with no path.
    """
    manager = _make_manager(model=MockModel(), checkpoint_dir=temp_checkpoint_dir, save_every=1)
    manager.register({"counter": Counter(11)})
    manager.maybe_save_checkpoint(3, {"epoch": 1})
    manager.maybe_save_checkpoint(8, {"epoch": 2}, final=True)

    # No path passed: a brand-new manager finds the latest checkpoint on disk.
    fresh_counter = Counter(0)
    fresh_manager = _make_manager(model=MockModel(), checkpoint_dir=temp_checkpoint_dir)
    fresh_manager.register({"counter": fresh_counter})

    assert (
        fresh_manager.latest_checkpoint == temp_checkpoint_dir / "checkpoint-8" / "checkpoint.pth"
    )
    start_step = fresh_manager.continue_from(fresh_manager.latest_checkpoint)
    assert start_step == 9  # saved_step + 1
    assert fresh_counter.value == 11
