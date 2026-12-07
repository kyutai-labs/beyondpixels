import torch

from training.validation.image_metrics import PSNRMetric


def test_psnr():
    """MSE=0.01 on every pixel -> PSNR=20 dB; the metric resets after compute."""
    metric = PSNRMetric()
    metric.update(torch.full((2, 4, 3, 8, 8), 0.9), torch.ones(2, 4, 3, 8, 8))
    torch.testing.assert_close(metric.compute_and_reset(), torch.tensor(20.0, dtype=torch.double))
    assert metric._sum == 0 and metric._n == 0
