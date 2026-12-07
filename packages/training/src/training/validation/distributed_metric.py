import torch
import torch.distributed as dist
from torch import Tensor, nn


class DistributedEMA(nn.Module):
    """Exponential moving average of a scalar, averaged across distributed ranks on compute()."""

    _ema: Tensor

    def __init__(
        self, decay: float, initial_value: float = 0.0, device: str | int | torch.device = "cpu"
    ):
        super().__init__()
        self.decay = decay
        self.register_buffer("_ema", torch.tensor(initial_value, dtype=torch.double, device=device))

    def update(self, values: Tensor) -> None:
        """Update EMA with the mean of `values` (local to this rank)."""
        batch_mean = values.detach().to(dtype=torch.double).mean()
        self._ema = self.decay * self._ema + (1 - self.decay) * batch_mean

    def all_reduce(self) -> None:
        """Average the EMA in-place across ranks."""
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(self._ema, op=dist.ReduceOp.AVG)

    def compute(self) -> float:
        """Average the EMA across ranks and return the value."""
        self.all_reduce()
        return self._ema.item()

    @property
    def value(self) -> float:
        return self._ema.item()


class DistributedMetric(nn.Module):
    """Accumulates a scalar metric (sum / count) across steps and distributed ranks."""

    _sum: Tensor
    _n: Tensor

    def __init__(self, device: str | int | torch.device = "cpu"):
        super().__init__()
        self.register_buffer("_sum", torch.zeros((), dtype=torch.double, device=device))
        self.register_buffer("_n", torch.zeros((), dtype=torch.long, device=device))

    def reset(self) -> None:
        self._sum.zero_()
        self._n.zero_()

    def update(self, values: Tensor) -> None:
        """Accumulate all elements of `values`."""
        self._sum += values.detach().sum().to(dtype=torch.double)
        self._n += values.numel()

    def all_reduce(self) -> None:
        if not (dist.is_available() and dist.is_initialized()):
            return
        dist.all_reduce(self._sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(self._n, op=dist.ReduceOp.SUM)

    def compute(self) -> Tensor:
        """Return mean across all accumulated values (and ranks)."""
        self.all_reduce()
        return self._sum / self._n

    def compute_and_reset(self) -> Tensor:
        """Return mean across all accumulated values (and ranks), then reset."""
        output = self.compute()
        self.reset()
        return output
