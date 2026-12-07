"""training.checkpoints.load_state: released checkpoints may leave the DINOv3 backbone out."""

import pytest
import torch
from torch import nn

from training.checkpoints import load_state


class FakeDino(nn.Module):
    def __init__(self, pretrained: bool):
        super().__init__()
        self.pretrained = pretrained
        self.dino_model = nn.Linear(2, 2)


class Model(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.rae_dino = FakeDino(pretrained)
        self.head = nn.Linear(2, 2)


def stripped(model: nn.Module) -> dict:
    return {k: v for k, v in model.state_dict().items() if "rae_dino.dino_model." not in k}


def test_stripped_checkpoint_keeps_the_pretrained_backbone():
    src, dst = Model(), Model()
    backbone = dst.encoder.rae_dino.dino_model.weight.clone()
    load_state(dst, stripped(src))
    assert torch.equal(dst.head.weight, src.head.weight)
    assert torch.equal(dst.encoder.rae_dino.dino_model.weight, backbone)


def test_stripped_checkpoint_needs_the_dinov3_download():
    with pytest.raises(FileNotFoundError, match="DINOV3_WEIGHTS_DIR"):
        load_state(Model(pretrained=False), stripped(Model()))


def test_other_missing_keys_still_fail():
    state = stripped(Model())
    del state["head.weight"]
    with pytest.raises(RuntimeError, match="head.weight"):
        load_state(Model(), state)
