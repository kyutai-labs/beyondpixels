import itertools

import numpy as np
import torch
import torch.distributed as dist
from scipy.linalg import sqrtm
from torch import Tensor, nn

from training.validation.image_metrics import DinoForMetrics


def frechet_distance(mean1: Tensor, cov1: Tensor, mean2: Tensor, cov2: Tensor) -> np.ndarray:
    # Convert to numpy because it's not easy to do sqrtm in Torch
    mean1_np, mean2_np = mean1.cpu().numpy(), mean2.cpu().numpy()
    cov1_np, cov2_np = cov1.cpu().numpy(), cov2.cpu().numpy()

    diff = mean1_np - mean2_np
    cov_prod = sqrtm(cov1_np.dot(cov2_np))
    cov_prod = np.asarray(cov_prod)
    if np.iscomplexobj(cov_prod):
        cov_prod = np.real(cov_prod)

    distance = diff.dot(diff) + np.trace(cov1_np + cov2_np - 2 * cov_prod)
    return distance


class OnlineGaussian(nn.Module):
    sum_x: Tensor
    sum_xxT: Tensor
    n: Tensor

    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("sum_x", torch.zeros((dim,), dtype=torch.double))
        self.register_buffer("sum_xxT", torch.zeros((dim, dim), dtype=torch.double))
        self.register_buffer("n", torch.zeros((), dtype=torch.long))

    def reset(self):
        self.sum_x.zero_()
        self.sum_xxT.zero_()
        self.n.zero_()

    def update(self, x: Tensor) -> None:
        # x must have shape (b, dim)
        x = x.to(dtype=torch.double)
        b = x.shape[0]
        self.n += b
        self.sum_x += x.sum(dim=0)
        self.sum_xxT += x.T @ x

    def all_reduce(self):
        if not (dist.is_available() and dist.is_initialized()):
            return
        dist.all_reduce(self.sum_x, op=dist.ReduceOp.SUM)
        dist.all_reduce(self.sum_xxT, op=dist.ReduceOp.SUM)
        dist.all_reduce(self.n, op=dist.ReduceOp.SUM)

    def compute(self, unbiased: bool = True, eps: float = 1e-6) -> tuple[Tensor, Tensor]:
        self.all_reduce()
        assert self.n > 1, "Need atleast 2 samples to compute statistics."
        n = self.n.to(dtype=torch.double)
        mean = self.sum_x / n

        cov_num = self.sum_xxT - n * torch.outer(mean, mean)
        denom = (n - 1.0) if unbiased else n
        cov = cov_num / denom
        if eps > 0:
            cov = cov + eps * torch.eye(cov.shape[0], dtype=cov.dtype, device=cov.device)
        return mean, cov


def _pool(gaussians: list[OnlineGaussian]) -> OnlineGaussian:
    """Sum per-slice sufficient statistics into one Gaussian over all slices' frames."""
    pooled = OnlineGaussian(dim=gaussians[0].sum_x.shape[0]).to(gaussians[0].sum_x.device)
    for g in gaussians:
        pooled.sum_x += g.sum_x
        pooled.sum_xxT += g.sum_xxT
        pooled.n += g.n
    return pooled


def _frechet(target: OnlineGaussian, pred: OnlineGaussian) -> float:
    t_mean, t_cov = target.compute()
    p_mean, p_cov = pred.compute()
    return float(frechet_distance(t_mean, t_cov, p_mean, p_cov).item())


class SlicedFrechetMetric(torch.nn.Module):
    """Frechet distance between a target and a predicted feature distribution, split into
    per-slice windows of the unrolled prediction plus the aggregate over all slices.

    Holds one OnlineGaussian per slice for both target and prediction. ``update``
    accumulates one slice's features; ``compute`` returns ``(aggregate, per_slice_curve)``.
    """

    def __init__(self, dim: int, num_slices: int):
        super().__init__()
        self.target = torch.nn.ModuleList(OnlineGaussian(dim) for _ in range(num_slices))
        self.pred = torch.nn.ModuleList(OnlineGaussian(dim) for _ in range(num_slices))

    def reset(self) -> None:
        for g in itertools.chain(self.target, self.pred):
            g.reset()

    def update(self, slice_idx: int, target_feats: torch.Tensor, pred_feats: torch.Tensor) -> None:
        self.target[slice_idx].update(target_feats)
        self.pred[slice_idx].update(pred_feats)

    def compute(self) -> tuple[float, list[float]]:
        """Return (aggregate over all slices, per-slice curve). Must run on all ranks.

        Pools the per-slice stats BEFORE the per-slice compute() calls: OnlineGaussian
        .compute() all_reduces its buffers in place, so pooling afterwards would
        double-count across ranks.
        """
        aggregate = _frechet(_pool(list(self.target)), _pool(list(self.pred)))
        per_slice = [_frechet(t, p) for t, p in zip(self.target, self.pred)]
        return aggregate, per_slice


class FrechetDinoDistanceMetric(DinoForMetrics):
    """Convenience wrapper that both computes Dino embeddings and computes Frechet distance"""

    def __init__(self):
        super().__init__()
        self.real_gaussian = OnlineGaussian(self.dino_dim)
        self.fake_gaussian = OnlineGaussian(self.dino_dim)

    def reset(self):
        self.real_gaussian.reset()
        self.fake_gaussian.reset()

    def update(self, pred: Tensor, target: Tensor) -> None:
        dino_target_features = (
            self.dino_forward(target).mean(dim=(-1, -2)).flatten(0, 1)
        )  # (B, T, C, H, W) -> (B * T, C)
        dino_pred_features = self.dino_forward(pred).mean(dim=(-1, -2)).flatten(0, 1)

        self.real_gaussian.update(dino_target_features)
        self.fake_gaussian.update(dino_pred_features)

    def compute(self) -> Tensor:
        self.real_gaussian.all_reduce()
        self.fake_gaussian.all_reduce()

        real_mean, real_cov = self.real_gaussian.compute()
        fake_mean, fake_cov = self.fake_gaussian.compute()

        numpy_fdd = frechet_distance(real_mean, real_cov, fake_mean, fake_cov)
        output = torch.tensor(numpy_fdd, device=real_mean.device, dtype=torch.double)

        self.reset()
        return output
