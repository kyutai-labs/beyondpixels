import pytest
import torch

from world_model.utils import build_inference_schedule


@pytest.mark.parametrize("name", ["linear", "linear_quadratic", "shift3", "shift0.5"])
def test_schedule_runs_noise_to_data_monotonically(name):
    t = build_inference_schedule(10, "cpu", name)
    assert t.shape == (11,)
    assert t[0].item() == pytest.approx(0.0) and t[-1].item() == pytest.approx(1.0)
    assert bool((t[1:] > t[:-1]).all())


def test_shift_spends_more_steps_at_high_noise():
    lin = build_inference_schedule(10, "cpu", "linear")
    shifted = build_inference_schedule(10, "cpu", "shift3")
    # tau is the data fraction: a shift > 1 keeps tau lower (noisier) at every inner step.
    assert bool((shifted[1:-1] < lin[1:-1]).all())
    assert torch.allclose(build_inference_schedule(10, "cpu", "shift1"), lin)
