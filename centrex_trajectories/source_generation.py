"""Device-native random sampling primitives for initial-state generation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from numbers import Real
from typing import Sequence

import numpy as np
import torch

# Values drawn from one random stream. Changing it changes the samples for a given seed.
_BLOCK = 65_536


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


def _standard_samples(
    kind: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Draw from the standard normal distribution, or uniformly over ``[0, 1)``.

    PyTorch draws on one CPU thread. On the CPU, NumPy fills blocks on all PyTorch
    threads instead. Each block has its own random stream, so the samples do not
    depend on the number of threads. ``generator`` supplies the seed.
    """
    if device.type != "cpu" or dtype not in (torch.float32, torch.float64):
        draw = torch.randn if kind == "standard_normal" else torch.rand
        return draw(shape, dtype=dtype, device=device, generator=generator)
    seed = int(torch.randint(2**63 - 1, (), generator=generator, device=device))
    samples = torch.empty(shape, dtype=dtype, device=device)
    values = samples.numpy().reshape(-1)

    def fill(block: int) -> None:
        stream = np.random.SeedSequence(seed, spawn_key=(block,))
        random = np.random.Generator(np.random.SFC64(stream))
        part = values[block * _BLOCK : (block + 1) * _BLOCK]
        getattr(random, kind)(dtype=values.dtype, out=part)

    blocks = range(-(-values.size // _BLOCK))
    threads = min(torch.get_num_threads(), len(blocks))
    if threads > 1:
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(fill, blocks))
    else:
        for block in blocks:
            fill(block)
    return samples


def sample_normal(
    shape: int | Sequence[int],
    *,
    mean: float | torch.Tensor = 0.0,
    std: float | torch.Tensor = 1.0,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw normal samples on ``device`` as ``mean + std * noise``.

    Tensor parameters must be on the requested device and broadcast to
    ``shape``. They remain in the computation graph, so gradients can pass
    through the reparameterized sample. Scalar ``std`` values are checked to
    be nonnegative; tensor bounds are the caller's responsibility.
    """
    normalized_shape, normalized_device = _sampling_arguments(shape, dtype, device, generator)
    _validate_scalar_bound("std", std, minimum=0.0)
    mean_tensor = _parameter("mean", mean, normalized_shape, dtype, normalized_device)
    std_tensor = _parameter("std", std, normalized_shape, dtype, normalized_device)
    noise = _standard_samples(
        "standard_normal", normalized_shape, dtype, normalized_device, generator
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
    Since the draw is reparameterized as ``low + (high - low) * unit``,
    gradients can pass through tensor bounds. Scalar bounds are checked for
    ``high >= low``; tensor bounds are the caller's responsibility.
    """
    normalized_shape, normalized_device = _sampling_arguments(shape, dtype, device, generator)
    low_tensor = _parameter("low", low, normalized_shape, dtype, normalized_device)
    high_tensor = _parameter("high", high, normalized_shape, dtype, normalized_device)
    if isinstance(low, Real) and isinstance(high, Real) and high < low:
        raise ValueError("uniform high bound must be greater than or equal to low bound")
    unit = _standard_samples("random", normalized_shape, dtype, normalized_device, generator)
    return low_tensor + (high_tensor - low_tensor) * unit
