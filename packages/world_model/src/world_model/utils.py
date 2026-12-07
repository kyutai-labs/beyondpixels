import torch


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log(1 + torch.abs(x))


def symlog_normalize(value: torch.Tensor, scale: float, max_value: float) -> torch.Tensor:
    """
    Normalize a tensor using a symmetric log transform.

    Note:
        - `max_value` is the expected maximum absolute value (before scaling) and determines the normalization range.
        - `scale` is a linear multiplier applied before the symlog transform. It controls the "squashing" strength.
    """

    max_value = torch.tensor(max_value, device=value.device)

    value = symlog(scale * value)
    norm_constant = symlog(scale * max_value)

    result = value / norm_constant

    return result


def linear_quadratic_schedule(n_steps, device, threshold_noise=0.1, n_linear_steps=None):
    if n_linear_steps is None:
        n_linear_steps = n_steps // 2
    if n_steps < 2:
        return torch.tensor([0.0, 1.0], device=device)
    n_quadratic_steps = n_steps - n_linear_steps

    linear_timesteps = torch.linspace(0, threshold_noise, n_linear_steps + 1, device=device)
    start_value = torch.sqrt(linear_timesteps[-1])
    quadratic_timesteps = (
        torch.linspace(start_value, 1.0, n_quadratic_steps + 1, device=device) ** 2
    )

    timesteps = torch.cat([linear_timesteps[:-1], quadratic_timesteps])
    return timesteps


def linear_schedule(n_steps, device):
    """Simple uniformly-spaced sampling schedule from 0 to 1 (no threshold / knee).

    Returns n_steps + 1 evenly-spaced points, i.e. n_steps integration deltas of
    equal size. Empirically matches or beats the tuned linear_quadratic schedule on
    Frechet DINO while having no hyperparameters.
    """
    if n_steps < 1:
        return torch.tensor([0.0, 1.0], device=device)
    return torch.linspace(0, 1.0, n_steps + 1, device=device)


def build_inference_schedule(n_steps, device, schedule_type="linear_quadratic"):
    """Dispatch to a sampling schedule by name.

    Returns timesteps in [0, 1] with n_steps integration deltas (n_steps + 1
    points), ending at 1.0.
    """
    if schedule_type == "linear":
        return linear_schedule(n_steps, device)
    elif schedule_type == "linear_quadratic":
        return linear_quadratic_schedule(n_steps, device)
    elif schedule_type.startswith("shift"):
        # SD3-style timestep shift of the uniform schedule: noise level sigma = 1 - tau is mapped
        # to s * sigma / (1 + (s - 1) * sigma), so s > 1 spends more steps at high noise.
        s = float(schedule_type[len("shift") :])
        sigma = 1.0 - linear_schedule(n_steps, device)
        return 1.0 - s * sigma / (1 + (s - 1) * sigma)
    else:
        raise ValueError(f"Unknown schedule_type: {schedule_type!r}")
