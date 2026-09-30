"""Device-native source draws for the synthetic inverse laser example."""

from __future__ import annotations

import torch

from centrex_trajectories.source_generation import sample_normal, sample_uniform


SOURCE_SIGMAS_M = {"severe": 0.008, "mild": 0.001}


def make_torch_source(
    count: int,
    seed: int,
    severity: str,
    dtype: torch.dtype,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Generate ``(x, y, z, vx, vy, vz)`` directly on the requested device.

    The draws follow the inverse example's source distributions. A device-local
    generator makes calls repeatable for the same device, dtype, and seed;
    Torch's sequence is not intended to match the legacy NumPy source rows.
    """
    if severity not in SOURCE_SIGMAS_M:
        raise ValueError(f"unknown source severity {severity!r}; expected 'severe' or 'mild'")
    if count < 0:
        raise ValueError("source particle count must be nonnegative")

    device = torch.device(device)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    xy = sample_normal(
        (count, 2), std=SOURCE_SIGMAS_M[severity], dtype=dtype,
        device=device, generator=generator,
    )
    zero_z = torch.zeros((count, 1), dtype=dtype, device=device)
    transverse_velocity = sample_normal(
        (count, 2), std=0.50, dtype=dtype, device=device, generator=generator,
    )
    forward_velocity = sample_uniform(
        (count, 1), low=120.0, high=180.0, dtype=dtype,
        device=device, generator=generator,
    )
    return torch.cat((xy, zero_z, transverse_velocity, forward_velocity), dim=1)
