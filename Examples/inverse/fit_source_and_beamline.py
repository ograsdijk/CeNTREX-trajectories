"""Synthetic inverse example using the general differentiable propagation API.

The fitted observation is particle x at a requested downstream z plane. The
example estimates one source coordinate and one continuous beamline force
parameter from a synthetic target. It contains no experiment-specific detector
or normalization model.

Run from the repository root with ``python Examples/inverse/fit_source_and_beamline.py``.
"""

from __future__ import annotations

import argparse

import torch

from centrex_trajectories import differentiable


class ConstantTransverseAcceleration:
    """Minimal user-defined component with one fit-able beamline parameter."""

    def __init__(self, acceleration_x: torch.Tensor) -> None:
        self.acceleration_x = acceleration_x

    def acceleration(self, time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        del time
        ax = self.acceleration_x.expand(state.shape[0])
        zero = torch.zeros_like(ax)
        return torch.stack((ax, zero, zero), dim=-1)


def propagate(
    initial: torch.Tensor,
    source_x: torch.Tensor,
    beamline_acceleration: torch.Tensor,
    z_detector: float,
    steps_per_m: int,
) -> torch.Tensor:
    state = initial.clone()
    state[:, 0] = state[:, 0] + source_x
    result = differentiable.propagate_z(
        state,
        z_detector,
        steps_per_m=steps_per_m,
        forces=(ConstantTransverseAcceleration(beamline_acceleration),),
        apertures=(),
    )
    return result.final_state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=34107)
    parser.add_argument("--particles", type=int, default=128)
    parser.add_argument("--steps-per-m", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dtype = torch.float64
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    n = args.particles
    initial = torch.zeros((n, 6), dtype=dtype)
    initial[:, 1] = 0.0
    initial[:, 2] = 0.0
    initial[:, 3] = torch.randn(n, dtype=dtype, generator=generator) * 0.015
    initial[:, 4] = torch.randn(n, dtype=dtype, generator=generator) * 0.015
    # A broad spread of flight times separates the constant source offset
    # (intercept) from the force parameter (quadratic dependence on time).
    initial[:, 5] = torch.linspace(50.0, 300.0, n, dtype=dtype)
    initial = initial.to(device)
    z_detector = 2.0

    true_source_x = torch.tensor(0.004, dtype=dtype, device=device)
    true_acceleration = torch.tensor(0.65, dtype=dtype, device=device)
    with torch.no_grad():
        target_state = propagate(
            initial, true_source_x, true_acceleration, z_detector, args.steps_per_m
        )

    source_x_scale = 1e-2
    acceleration_scale = 1.0
    source_x_fit = torch.nn.Parameter(torch.tensor(-0.2, dtype=dtype, device=device))
    acceleration_fit = torch.nn.Parameter(
        torch.tensor(-0.2, dtype=dtype, device=device)
    )
    optimizer = torch.optim.Adam((source_x_fit, acceleration_fit), lr=0.03)
    losses: list[float] = []
    for _ in range(args.iterations):
        optimizer.zero_grad(set_to_none=True)
        source_x = source_x_fit * source_x_scale
        beamline_acceleration = acceleration_fit * acceleration_scale
        predicted_state = propagate(
            initial, source_x, beamline_acceleration, z_detector, args.steps_per_m
        )
        loss = torch.mean(((predicted_state[:, 0] - target_state[:, 0]) / 1e-3) ** 2)
        loss = loss + torch.mean(
            ((predicted_state[:, 3] - target_state[:, 3]) / 1e-2) ** 2
        )
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

    source_x = source_x_fit * source_x_scale
    beamline_acceleration = acceleration_fit * acceleration_scale
    final_prediction = propagate(initial, source_x, beamline_acceleration, z_detector, args.steps_per_m)
    print(f"device: {device}")
    print(f"seed: {args.seed}; particles: {n}; steps/m: {args.steps_per_m}")
    print(f"source x: true={true_source_x.item():.8g}, fit={source_x.item():.8g} m")
    print(
        "beamline acceleration x: "
        f"true={true_acceleration.item():.8g}, fit={beamline_acceleration.item():.8g} m/s^2"
    )
    print(f"initial normalized loss: {losses[0]:.8g}")
    print(f"final normalized loss: {losses[-1]:.8g}")
    print(f"final max |x error|: {torch.max(torch.abs(final_prediction[:, 0] - target_state[:, 0])).item():.8g} m")
    print(f"final max |vx error|: {torch.max(torch.abs(final_prediction[:, 3] - target_state[:, 3])).item():.8g} m/s")


if __name__ == "__main__":
    main()
