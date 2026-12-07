from unittest.mock import patch

import torch

from training.validation.distributed_metric import DistributedMetric


def test_distributed_metric_accumulates_and_resets():
    m = DistributedMetric()
    m.update(torch.tensor([1.0, 2.0]))
    m.update(torch.tensor([3.0, 4.0]))
    torch.testing.assert_close(m.compute_and_reset(), torch.tensor(2.5, dtype=torch.double))
    assert m._sum == 0 and m._n == 0


def test_distributed_metric_means_over_ranks():
    """Rank 0 holds [10, 20], the other rank [30, 40]: the mean is over all four values."""
    m = DistributedMetric()
    m.update(torch.tensor([10.0, 20.0]))
    other = iter([torch.tensor(70.0, dtype=torch.double), torch.tensor(2)])

    def all_reduce(tensor, op):
        tensor += next(other)

    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.all_reduce", side_effect=all_reduce),
    ):
        torch.testing.assert_close(m.compute_and_reset(), torch.tensor(25.0, dtype=torch.double))
