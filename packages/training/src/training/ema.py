from contextlib import contextmanager
from typing import Any

import torch
from torch import nn


class ModelEMA:
    """Exponential Moving Average over model parameters.

    Only tracks floating-point parameters with requires_grad=True.
    Supports bias correction (unbias=True) for early training stability.

    Can be disabled with decay=0.0, which is useful so that you don't have to add extra `if`s
    in the training loop when you want to turn off EMA.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9998, unbias: bool = True):
        self.decay = decay
        self.unbias = unbias
        self.model = model
        self.state: dict[str, torch.Tensor] = {}
        self.count: float = 0.0
        for name, param in model.named_parameters():
            if param.requires_grad and param.is_floating_point():
                self.state[name] = param.data.detach().clone()
        # Parameters are updated in place for the model's whole life, so the pairing is fixed.
        self._params = [param for name, param in model.named_parameters() if name in self.state]
        self._shadows = [
            self.state[name] for name, _ in model.named_parameters() if name in self.state
        ]

    @torch.no_grad()
    def step(self) -> None:
        if self.decay == 0.0:  # No EMA, so just return without updating
            return

        if self.unbias:
            self.count = self.count * self.decay + 1
            w = 1.0 / self.count
        else:
            w = 1.0 - self.decay

        torch._foreach_mul_(self._shadows, 1 - w)
        torch._foreach_add_(self._shadows, self._params, alpha=w)

    @contextmanager
    def average_parameters(self):
        """Temporarily swap model parameters with EMA values."""
        if self.decay == 0.0:  # No EMA, so just yield without swapping
            yield
            return

        original: dict[str, torch.Tensor] = {}
        try:
            for name, param in self.model.named_parameters():
                if name in self.state:
                    original[name] = param.data.detach().clone()
                    param.data.copy_(self.state[name])
            yield
        finally:
            for name, param in self.model.named_parameters():
                if name in original:
                    param.data.copy_(original[name])

    def state_dict(self) -> dict[str, Any]:
        return {"state": self.state, "count": self.count}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.count = state_dict["count"]
        for name, val in state_dict["state"].items():
            if name in self.state:
                self.state[name].copy_(val)
