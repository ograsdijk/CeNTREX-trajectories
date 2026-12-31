"""Two-pass inverse fitting for additive laser traces with small batches.

The first pass builds the total trace without retaining propagation graphs. The
second pass recomputes each deterministic particle chunk and accumulates the
trace-adjoint gradients, keeping only one chunk's propagation graph at a time.
Run from the repository root with ``python Examples/inverse/chunked_laser_fit.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

from centrex_trajectories.differentiable import Gravity, propagate_z
try:  # Supports both direct-script and package-style execution.
    from .laser_scan_adapter import laser_height_traces
except ImportError:  # pragma: no cover - exercised by direct script execution
    from laser_scan_adapter import laser_height_traces


@dataclass
class ChunkedObjective:
    loss: torch.Tensor
    prediction: torch.Tensor
    gradients: tuple[torch.Tensor, ...]


def two_pass_additive_objective(
    chunks: Sequence[Any],
    predict_chunk: Callable[[Any], torch.Tensor],
    loss_from_total: Callable[[torch.Tensor], torch.Tensor],
    parameters: Sequence[torch.Tensor],
) -> ChunkedObjective:
    """Evaluate an additive objective and exact parameter gradients in two passes.

    ``predict_chunk`` must be deterministic and return tensors with identical
    shape. ``loss_from_total`` must depend on trainable values only through its
    argument. ``parameters`` are the simulator tensors to differentiate. The
    function does not call ``backward`` or mutate ``.grad`` fields.
    """
    if not chunks:
        raise ValueError("chunks must not be empty")
    if not parameters or any(not parameter.requires_grad for parameter in parameters):
        raise ValueError("parameters must be a nonempty sequence requiring gradients")

    total = None
    with torch.no_grad():
        for chunk in chunks:
            contribution = predict_chunk(chunk)
            total = contribution.clone() if total is None else total + contribution
    assert total is not None
    proxy = total.detach().requires_grad_(True)
    loss = loss_from_total(proxy)
    if loss.ndim != 0:
        raise ValueError("loss_from_total must return a scalar tensor")
    (trace_adjoint,) = torch.autograd.grad(loss, proxy)

    accumulated = [torch.zeros_like(parameter) for parameter in parameters]
    for chunk in chunks:
        with torch.enable_grad():
            contribution = predict_chunk(chunk)
            if contribution.shape != total.shape:
                raise ValueError("predict_chunk returned inconsistent output shapes")
            if contribution.requires_grad:
                chunk_gradients = torch.autograd.grad(
                    contribution,
                    parameters,
                    grad_outputs=trace_adjoint,
                    allow_unused=True,
                )
            else:
                chunk_gradients = (None,) * len(parameters)
        for index, gradient in enumerate(chunk_gradients):
            if gradient is not None:
                accumulated[index] = accumulated[index] + gradient.detach()

    return ChunkedObjective(loss.detach(), total.detach(), tuple(accumulated))


class TransverseAcceleration:
    def __init__(self, acceleration_x: torch.Tensor) -> None:
        self.acceleration_x = acceleration_x

    def acceleration(self, time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        del time
        ax = self.acceleration_x.expand(state.shape[0])
        zero = torch.zeros_like(ax)
        return torch.stack((ax, zero, zero), dim=1)


def _trace_for_chunk(source: torch.Tensor, acceleration_x: torch.Tensor) -> torch.Tensor:
    propagated = propagate_z(
        source,
        1.0,
        steps_per_m=16,
        forces=(Gravity((0.0, -9.81, 0.0)), TransverseAcceleration(acceleration_x)),
    )
    scan = laser_height_traces(
        propagated.final_state,
        propagated.final_time,
        torch.tensor([-0.002, 0.0, 0.002], dtype=source.dtype, device=source.device),
        torch.linspace(0.0, 0.04, 81, dtype=source.dtype, device=source.device),
        footprint_width_x=0.01,
        footprint_width_y=0.004,
        smooth=True,
        spatial_edge_width=2e-4,
        time_edge_width=2e-5,
    )
    return scan["traces"]


def main() -> None:
    dtype = torch.float64
    generator = torch.Generator(device="cpu").manual_seed(20260926)
    source = torch.zeros((192, 6), dtype=dtype)
    source[:, 0] = torch.randn(192, generator=generator, dtype=dtype) * 0.001
    source[:, 1] = torch.randn(192, generator=generator, dtype=dtype) * 0.0008
    source[:, 3] = torch.randn(192, generator=generator, dtype=dtype) * 0.03
    source[:, 4] = torch.randn(192, generator=generator, dtype=dtype) * 0.02
    source[:, 5] = torch.linspace(80.0, 220.0, 192, dtype=dtype)
    chunks = tuple(source.split(24))

    true_acceleration = torch.tensor(150.0, dtype=dtype)
    with torch.no_grad():
        target = sum((_trace_for_chunk(chunk, true_acceleration) for chunk in chunks))

    fitted = torch.nn.Parameter(torch.tensor(50.0, dtype=dtype))
    optimizer = torch.optim.Adam((fitted,), lr=8.0)

    def predict(chunk: torch.Tensor) -> torch.Tensor:
        return _trace_for_chunk(chunk, fitted)

    def objective(trace: torch.Tensor) -> torch.Tensor:
        return (trace - target).square().mean()

    initial_loss = two_pass_additive_objective(chunks, predict, objective, (fitted,)).loss
    for _ in range(30):
        optimizer.zero_grad(set_to_none=True)
        evaluated = two_pass_additive_objective(chunks, predict, objective, (fitted,))
        fitted.grad = evaluated.gradients[0]
        optimizer.step()

    final = two_pass_additive_objective(chunks, predict, objective, (fitted,))
    print(f"source particles: {source.shape[0]}; chunk size: {chunks[0].shape[0]}")
    print(f"true acceleration: {true_acceleration.item():.5g} m/s^2")
    print(f"fitted acceleration: {fitted.item():.5g} m/s^2")
    print(f"initial trace loss: {initial_loss.item():.6g}")
    print(f"final trace loss: {final.loss.item():.6g}")


if __name__ == "__main__":
    main()
