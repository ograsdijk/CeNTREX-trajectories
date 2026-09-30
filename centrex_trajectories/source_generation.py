"""Device-native random sampling primitives for initial-state generation."""

from __future__ import annotations

from numbers import Real
from typing import Sequence

import torch


def _resolved_device(device: torch.device) -> torch.device:
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _sampling_arguments(
    shape: int | Sequence[int],
    dtype: torch.dtype,
    device: str | torch.device,
    generator: torch.Generator | None,
) -> tuple[tuple[int, ...], torch.device]:
    if isinstance(shape, int):
        shape = (shape,)
    normalized_shape = tuple(shape)
    if any(not isinstance(size, int) or isinstance(size, bool) or size < 0 for size in normalized_shape):
        raise ValueError("shape dimensions must be nonnegative integers")
    if not dtype.is_floating_point:
        raise TypeError("sampling dtype must be floating point")
    normalized_device = torch.device(device)
    if (
        generator is not None
        and _resolved_device(torch.device(generator.device)) != _resolved_device(normalized_device)
    ):
        raise ValueError(
            f"generator is on {generator.device}, but requested device is {normalized_device}"
        )
    return normalized_shape, normalized_device


def _parameter(
    name: str,
    value: float | torch.Tensor,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if (
        isinstance(value, torch.Tensor)
        and _resolved_device(value.device) != _resolved_device(device)
    ):
        raise ValueError(f"{name} tensor is on {value.device}, expected {device}")
    parameter = torch.as_tensor(value, dtype=dtype, device=device)
    try:
        broadcast_shape = torch.broadcast_shapes(shape, tuple(parameter.shape))
    except RuntimeError as exc:
        raise ValueError(f"{name} shape {tuple(parameter.shape)} cannot broadcast to {shape}") from exc
    if broadcast_shape != shape:
        raise ValueError(f"{name} shape {tuple(parameter.shape)} would expand sample shape {shape}")
    return parameter


def _validate_scalar_bound(name: str, value: float | torch.Tensor, *, minimum: float) -> None:
    """Check static scalar bounds without synchronizing device tensors to CPU."""
    if isinstance(value, Real) and value < minimum:
        relation = "nonnegative" if minimum == 0 else f"at least {minimum:g}"
        raise ValueError(f"{name} must be {relation}")


def sample_normal(
    shape: int | Sequence[int],
    *,
    mean: float | torch.Tensor = 0.0,
    std: float | torch.Tensor = 1.0,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw normal samples on ``device`` using ``mean + std * randn``.

    Tensor parameters must be on the requested device and broadcast to
    ``shape``. They remain in the computation graph, so gradients can pass
    through the reparameterized sample. Scalar ``std`` values are checked to
    be nonnegative; tensor bounds are the caller's responsibility.
    """
    normalized_shape, normalized_device = _sampling_arguments(shape, dtype, device, generator)
    _validate_scalar_bound("std", std, minimum=0.0)
    mean_tensor = _parameter("mean", mean, normalized_shape, dtype, normalized_device)
    std_tensor = _parameter("std", std, normalized_shape, dtype, normalized_device)
    noise = torch.randn(
        normalized_shape, dtype=dtype, device=normalized_device, generator=generator
    )
    return mean_tensor + std_tensor * noise


def sample_uniform(
    shape: int | Sequence[int],
    *,
    low: float | torch.Tensor = 0.0,
    high: float | torch.Tensor = 1.0,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw uniform samples on ``device`` over ``[low, high)``.

    Tensor bounds must be on the requested device and broadcast to ``shape``.
    Since the draw is reparameterized as ``low + (high - low) * rand``,
    gradients can pass through tensor bounds. Scalar bounds are checked for
    ``high >= low``; tensor bounds are the caller's responsibility.
    """
    normalized_shape, normalized_device = _sampling_arguments(shape, dtype, device, generator)
    low_tensor = _parameter("low", low, normalized_shape, dtype, normalized_device)
    high_tensor = _parameter("high", high, normalized_shape, dtype, normalized_device)
    if isinstance(low, Real) and isinstance(high, Real) and high < low:
        raise ValueError("uniform high bound must be greater than or equal to low bound")
    unit = torch.rand(
        normalized_shape, dtype=dtype, device=normalized_device, generator=generator
    )
    return low_tensor + (high_tensor - low_tensor) * unit
