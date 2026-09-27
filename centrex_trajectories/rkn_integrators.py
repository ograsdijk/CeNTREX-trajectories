"""Batched time-domain second-order integrator steps for beam trajectories.

The public state layout is ``[x, y, z, vx, vy, vz, t]``. Acceleration
callbacks use the package convention ``acceleration(time, state6)`` and return
``[N, 3]`` in SI units. These kernels are suited to position/time-dependent
forces, including forces with a longitudinal component. Classical Verlet and
Runge--Kutta--Nyström formulas assume acceleration does not depend on velocity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

import torch

__all__ = [
    "ZIntegrationResult",
    "rk4_time_step",
    "velocity_verlet_step",
    "rkn4_step",
    "integrate_to_z",
]


Acceleration = Callable[[Any, Any], Any]


@dataclass
class ZIntegrationResult:
    """Result of :func:`integrate_to_z`.

    ``final_state`` contains the input batch on the common requested z plane.
    ``force_evaluations`` counts batched callback invocations, not particle-row
    evaluations.
    """

    final_state: Any
    steps: int
    force_evaluations: int


def _validate_state(state: Any) -> None:
    if not isinstance(state, torch.Tensor) or state.ndim != 2 or state.shape[1] != 7:
        raise ValueError("state must be a tensor with shape [N, 7] in [x,y,z,vx,vy,vz,t] order")
    if not state.is_floating_point():
        raise TypeError("state must have a floating-point dtype")


def _step_size(dt: Any, state: Any):
    step = torch.as_tensor(dt, dtype=state.dtype, device=state.device)
    if step.ndim == 0:
        return step.expand(state.shape[0])
    if step.shape != (state.shape[0],):
        raise ValueError("dt must be a scalar or have shape [N]")
    return step


def _acceleration(acceleration: Acceleration, state: Any):
    value = acceleration(state[:, 6], state[:, :6])
    if not isinstance(value, torch.Tensor) or value.shape != (state.shape[0], 3):
        raise ValueError("acceleration callback must return a tensor with shape [N, 3]")
    return value.to(device=state.device, dtype=state.dtype)


def _rhs(acceleration: Acceleration, state: Any):
    return torch.cat((state[:, 3:6], _acceleration(acceleration, state), torch.ones_like(state[:, 6:7])), dim=1)


def rk4_time_step(acceleration: Acceleration, state: Any, dt: Any):
    """Take one classical RK4 step in physical time (4 force evaluations)."""
    _validate_state(state)
    h = _step_size(dt, state)
    hcol = h[:, None]
    k1 = _rhs(acceleration, state)
    k2 = _rhs(acceleration, state + 0.5 * hcol * k1)
    k3 = _rhs(acceleration, state + 0.5 * hcol * k2)
    k4 = _rhs(acceleration, state + hcol * k3)
    return state + (hcol / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def velocity_verlet_step(acceleration: Acceleration, state: Any, dt: Any):
    """Take one kick-drift-kick velocity-Verlet step (2 force evaluations).

    The position and time are advanced in physical time. Longitudinal
    acceleration updates both ``z`` and ``vz``; no constant-``vz`` assumption
    is made.
    """
    _validate_state(state)
    h = _step_size(dt, state)
    hcol = h[:, None]
    position0, velocity0 = state[:, :3], state[:, 3:6]
    a0 = _acceleration(acceleration, state)
    velocity_half = velocity0 + 0.5 * hcol * a0
    position1 = position0 + hcol * velocity_half
    time1 = state[:, 6] + h
    endpoint_probe = torch.cat((position1, velocity_half, time1[:, None]), dim=1)
    a1 = _acceleration(acceleration, endpoint_probe)
    velocity1 = velocity_half + 0.5 * hcol * a1
    return torch.cat((position1, velocity1, time1[:, None]), dim=1)


def rkn4_step(acceleration: Acceleration, state: Any, dt: Any):
    """Take a classical four-stage fourth-order Runge--Kutta--Nyström step.

    This RKN4 tableau advances position and velocity directly and is fourth
    order for smooth acceleration depending on position and time. It uses
    four force evaluations per step.
    """
    _validate_state(state)
    h = _step_size(dt, state)
    hcol, h2col = h[:, None], h[:, None].square()
    position0, velocity0 = state[:, :3], state[:, 3:6]
    time0 = state[:, 6]

    a1 = _acceleration(
        acceleration,
        torch.cat((position0, velocity0, time0[:, None]), dim=1),
    )
    half_h = 0.5 * hcol
    half_time = time0 + 0.5 * h
    p2 = position0 + half_h * velocity0
    v2 = velocity0 + half_h * a1
    a2 = _acceleration(
        acceleration,
        torch.cat((p2, v2, half_time[:, None]), dim=1),
    )
    p3 = position0 + half_h * velocity0 + 0.25 * h2col * a1
    v3 = velocity0 + half_h * a2
    a3 = _acceleration(
        acceleration,
        torch.cat((p3, v3, half_time[:, None]), dim=1),
    )
    p4 = position0 + hcol * velocity0 + 0.5 * h2col * a2
    v4 = velocity0 + hcol * a3
    a4 = _acceleration(
        acceleration,
        torch.cat((p4, v4, (time0 + h)[:, None]), dim=1),
    )
    position1 = position0 + hcol * velocity0 + (h2col / 6) * (a1 + a2 + a3)
    velocity1 = velocity0 + (hcol / 6) * (a1 + 2 * a2 + 2 * a3 + a4)
    time_end = time0 + h
    return torch.cat((position1, velocity1, time_end[:, None]), dim=1)


def _hermite_state(state0: Any, state1: Any, h: Any, fraction: Any):
    """Cubic Hermite interpolation using endpoint position and velocity."""
    s = fraction
    s2, s3 = s.square(), s.pow(3)
    h00, h10 = 2 * s3 - 3 * s2 + 1, s3 - 2 * s2 + s
    h01, h11 = -2 * s3 + 3 * s2, s3 - s2
    dh00, dh10 = 6 * s2 - 6 * s, 3 * s2 - 4 * s + 1
    dh01, dh11 = -6 * s2 + 6 * s, 3 * s2 - 2 * s
    q0, q1 = state0[:, :3], state1[:, :3]
    v0, v1 = state0[:, 3:6], state1[:, 3:6]
    hcol = h[:, None]
    q = h00[:, None] * q0 + h10[:, None] * hcol * v0 + h01[:, None] * q1 + h11[:, None] * hcol * v1
    dq_ds = dh00[:, None] * q0 + dh10[:, None] * hcol * v0 + dh01[:, None] * q1 + dh11[:, None] * hcol * v1
    v = dq_ds / hcol
    time = state0[:, 6] + h * s
    return torch.cat((q, v, time[:, None]), dim=1), dq_ds


def _land_on_z_plane(state0: Any, state1: Any, h: Any, target_z: Any):
    """Locate each monotone z crossing on cubic Hermite dense output."""
    n = state0.shape[0]
    low = torch.zeros(n, dtype=state0.dtype, device=state0.device)
    high = torch.ones_like(low)
    crossing = (state0[:, 2] < target_z) & (state1[:, 2] >= target_z)
    for _ in range(40):
        middle = 0.5 * (low + high)
        probe, _ = _hermite_state(state0, state1, h, middle)
        below = probe[:, 2] < target_z
        low = torch.where(crossing & below, middle, low)
        high = torch.where(crossing & ~below, middle, high)
    # The discrete bracket supplies a stable root value. One differentiable
    # Newton correction restores derivatives through the interpolant and plane.
    fraction0 = (0.5 * (low + high)).detach()
    probe0, derivative0 = _hermite_state(state0, state1, h, fraction0)
    dsafe = torch.where(
        derivative0[:, 2].abs() > torch.finfo(state0.dtype).tiny,
        derivative0[:, 2],
        torch.ones_like(derivative0[:, 2]),
    )
    fraction = fraction0 - (probe0[:, 2] - target_z) / dsafe
    fraction = torch.where(crossing, fraction, fraction0).clamp(0, 1)
    event_state, _ = _hermite_state(state0, state1, h, fraction)
    mask = crossing[:, None]
    event_state = torch.cat(
        (torch.where(mask, event_state[:, :2], state1[:, :2]),
         torch.where(crossing, target_z.expand(n), state1[:, 2])[:, None],
         torch.where(mask, event_state[:, 3:6], state1[:, 3:6]),
         torch.where(crossing, event_state[:, 6], state1[:, 6])[:, None]),
        dim=1,
    )
    return crossing, event_state


def integrate_to_z(
    acceleration: Acceleration,
    initial_state: Any,
    target_z: Any,
    max_dt: Any,
    *,
    method: Literal["verlet", "rkn4", "rk4"] = "rkn4",
    max_steps: int = 100000,
) -> ZIntegrationResult:
    """Advance a batch to one shared z plane using fixed time steps.

    Each accepted step uses ``max_dt`` in physical time. The final step is
    clipped per particle by cubic Hermite interpolation and a 40-iteration
    bracketed root solve, followed by one differentiable Newton correction.
    All methods therefore return states on the same requested z plane even
    when ``vz`` changes. Crossing decisions are discrete; the accepted states
    and root correction retain autograd gradients. Forward, monotone z motion
    is assumed within each step. Positive ``vz`` is checked at step boundaries,
    so ``max_dt`` must resolve any longitudinal reversal.
    """
    _validate_state(initial_state)
    if method not in ("verlet", "rkn4", "rk4"):
        raise ValueError("method must be 'verlet', 'rkn4', or 'rk4'")
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    target = torch.as_tensor(target_z, dtype=initial_state.dtype, device=initial_state.device)
    if target.ndim != 0:
        raise ValueError("target_z must be a scalar shared by the batch")
    h = torch.as_tensor(max_dt, dtype=initial_state.dtype, device=initial_state.device)
    if h.ndim != 0 or not bool(torch.isfinite(h.detach()).item()) or h.item() <= 0:
        raise ValueError("max_dt must be a finite positive scalar")
    if initial_state.shape[0] == 0:
        raise ValueError("initial_state must contain at least one trajectory")
    if not bool(torch.all(initial_state[:, 2] <= target).detach().item()):
        raise ValueError("target_z must be at or beyond every initial z")
    if not bool(torch.all(torch.isfinite(initial_state[:, 5]) & (initial_state[:, 5] > 0)).detach().item()):
        raise ValueError("initial vz must be finite and positive")

    stepper = {
        "verlet": velocity_verlet_step,
        "rkn4": rkn4_step,
        "rk4": rk4_time_step,
    }[method]
    nfev_per_step = {"verlet": 2, "rkn4": 4, "rk4": 4}[method]
    state = initial_state
    active = state[:, 2] < target
    steps = 0
    while bool(active.any().detach().item()):
        if steps >= max_steps:
            raise RuntimeError("maximum time steps reached before target_z")
        candidate = stepper(acceleration, state, h)
        if not bool(torch.all(torch.isfinite(candidate[:, 5]) & (candidate[:, 5] > 0)).detach().item()):
            raise ValueError("vz must remain finite and positive while integrating to z")
        crossed, event_state = _land_on_z_plane(state, candidate, h.expand(state.shape[0]), target)
        landed = active & crossed
        advanced = torch.where(active[:, None], candidate, state)
        state = torch.where(landed[:, None], event_state, advanced)
        active = active & ~crossed
        steps += 1
    # Enforce bitwise equality with the common requested plane after the
    # interpolant root solve. This assignment also preserves target gradients.
    state = torch.cat((state[:, :2], target.expand(state.shape[0], 1), state[:, 3:]), dim=1)
    return ZIntegrationResult(state, steps, steps * nfev_per_step)
