"""Rectified-flow (flow-matching) utilities.

We parameterise the path as ``x_t = (1 - t) * x_0 + t * noise`` with ``t``
going from 0 (data) to 1 (noise), and train the network to predict the
velocity ``v = noise - x_0``. Sampling integrates the ODE from t=1 to t=0.
"""

from __future__ import annotations

import torch


def sample_timesteps(
    batch: int,
    device: torch.device,
    logit_normal: bool = True,
    mean: float = 0.0,
    std: float = 1.0,
) -> torch.Tensor:
    if logit_normal:
        return torch.sigmoid(torch.randn(batch, device=device) * std + mean)
    return torch.rand(batch, device=device)


def flow_targets(
    x0: torch.Tensor,
    t: torch.Tensor,
    noise: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (x_t, velocity target) for data ``x0`` and timesteps ``t``."""
    if noise is None:
        noise = torch.randn_like(x0)
    tt = t.view(-1, 1, 1, 1)
    xt = (1.0 - tt) * x0 + tt * noise
    return xt, noise - x0


@torch.no_grad()
def euler_ode(
    model_fn,
    shape: tuple[int, ...],
    steps: int = 50,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Integrate ``dx/dt = model_fn(x, t)`` from t=1 down to t=0."""
    device = torch.device(device)
    x = torch.randn(shape, device=device, generator=generator)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=device)
    for i in range(steps):
        t = ts[i].expand(shape[0])
        v = model_fn(x, t)
        x = x - (ts[i] - ts[i + 1]) * v
    return x
