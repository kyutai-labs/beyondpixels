"""Muon: MomentUm Orthogonalized by Newton-Schulz, with an embedded AdamW group.

Muon treats each 2D hidden weight as a matrix: its update is the approximately
orthogonalized momentum (5 Newton-Schulz iterations on the Nesterov-averaged gradient),
scaled by 0.2 * sqrt(max(m, n)) so the update RMS matches AdamW's (Moonlight's rule,
Liu et al. 2025) - the AdamW lr and weight decay transfer directly and both groups share
one schedule. Non-matrix parameters (biases, gains, 1D states) and any matrices the
caller routes away (e.g. the output head) stay on the embedded AdamW.

Motivation here: matrix-preconditioned optimizers keep their per-step advantage at batch
sizes where AdamW's coordinate-wise second moments miscalibrate (NVIDIA 2607.20548), and
the advantage holds for diffusion transformers specifically (Meta 2608.20818).
"""

import math

import torch

_NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


def orthogonalize(m: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Newton-Schulz approximation of the polar factor of a 2D matrix (Jordan et al. 2024).

    Runs in bf16 like the reference implementation; the iteration is stable as long as the
    input's spectral norm is below sqrt(3), guaranteed by the Frobenius normalization.
    """
    assert m.ndim == 2
    a, b, c = _NS_COEFFICIENTS
    x = m.to(torch.bfloat16)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.mT
    x = x / x.norm().clamp_min(1e-7)
    for _ in range(steps):
        gram = x @ x.mT
        x = a * x + (b * gram + c * gram @ gram) @ x
    if transposed:
        x = x.mT
    return x.to(m.dtype)


class Muon(torch.optim.Optimizer):
    """Muon for the param groups flagged `use_muon`, decoupled AdamW for the rest.

    Groups are built by `muon_param_groups`. lr, weight_decay and betas mean exactly what
    they mean for AdamW; `momentum` only affects the Muon groups.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.0,
        eps: float = 1e-8,
        momentum: float = 0.95,
        ns_steps: int = 5,
    ):
        defaults = dict(
            lr=lr,
            betas=tuple(betas),
            weight_decay=weight_decay,
            eps=eps,
            momentum=momentum,
            ns_steps=ns_steps,
            use_muon=False,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is None
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            if group["use_muon"]:
                mu = group["momentum"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf = state["momentum_buffer"]
                    buf.mul_(mu).add_(p.grad)
                    update = orthogonalize(p.grad + mu * buf, steps=group["ns_steps"])
                    scale = 0.2 * math.sqrt(max(p.shape))
                    p.mul_(1 - lr * wd)
                    p.add_(update, alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if "exp_avg" not in state:
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                        state["step"] = 0
                    state["step"] += 1
                    t = state["step"]
                    exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                    exp_avg.lerp_(p.grad, 1 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(p.grad, p.grad, value=1 - beta2)
                    scale = math.sqrt(1 - beta2**t) / (1 - beta1**t)
                    p.mul_(1 - lr * wd)
                    p.addcdiv_(exp_avg, exp_avg_sq.sqrt().add_(eps / scale), value=-lr * scale)


def muon_param_groups(
    model: torch.nn.Module, adamw_names: tuple[str, ...] = ("head",)
) -> list[dict]:
    """Route 2D weight matrices to Muon and everything else - plus the matrices whose name
    contains one of `adamw_names` (the output head, embedding-like tables) - to AdamW."""
    muon, adamw = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and not any(key in name for key in adamw_names):
            muon.append(p)
        else:
            adamw.append(p)
    assert muon, "no 2D matrices routed to Muon - is this the right model?"
    return [
        {"params": muon, "use_muon": True},
        {"params": adamw, "use_muon": False},
    ]
