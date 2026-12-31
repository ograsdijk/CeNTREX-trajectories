"""Batched differentiable explicit Runge--Kutta integration in longitudinal z.

States use ``[x, y, z, vx, vy, vz, t]``. A callback with the existing force
interface ``acceleration(time, [x,y,z,vx,vy,vz])`` supplies acceleration in
physical time; this module converts it to derivatives with respect to z using
``dt/dz = 1/vz`` and ``dvi/dz = ai/vz``. Each adaptive step size is shared by
the batch. Acceptance uses the maximum scaled RMS error across trajectories.

The RK45 tableau is the Dormand--Prince 5(4) pair (Dormand & Prince, 1980,
doi:10.1016/0771-050X(80)90013-3). The DOP853 tableau and embedded error weights follow
Hairer, Nørsett & Wanner, *Solving Ordinary Differential Equations I*, 2nd ed.,
and SciPy's ``DOP853`` implementation (BSD-3-Clause). The core stages are
included here as constants, avoiding a runtime dependency on SciPy internals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional

import torch


Acceleration = Callable[[Any, Any], Any]


@dataclass
class EmbeddedStep:
    """One batched embedded Runge--Kutta step.

    ``error`` is the embedded local error estimate in state units. ``f_start``
    and ``f_end`` are derivatives with respect to z at the endpoints; together
    with the endpoint states they support cubic-Hermite crossing localization.
    The tensors retain their autograd graphs.
    """

    z_start: Any
    z_end: Any
    state_start: Any
    state_end: Any
    error: Any
    f_start: Any
    f_end: Any
    force_evaluations: int
    error_secondary: Any = None


@dataclass
class AdaptiveResult:
    """Result of :func:`integrate_adaptive_z`.

    ``states`` and ``z`` contain the initial point and every accepted endpoint.
    ``steps`` records accepted step endpoint data for event localization.
    Adaptation decisions are discrete and are not differentiated; accepted
    state updates remain connected to autograd.
    """

    z: Any
    states: Any
    accepted_steps: int
    rejected_steps: int
    force_evaluations: int
    steps: tuple[EmbeddedStep, ...]

    @property
    def final_state(self):
        return self.states[-1]


def _validate_state(state: Any) -> None:
    if not isinstance(state, torch.Tensor) or state.ndim != 2 or state.shape[1] != 7:
        raise ValueError("state must be a tensor with shape [N, 7] in [x,y,z,vx,vy,vz,t] order")
    if not state.is_floating_point():
        raise TypeError("state must have a floating-point dtype")


def _z_rhs(acceleration: Acceleration, state: Any, min_vz: float, row_checks: Any = None):
    """Evaluate the physical acceleration callback and form dy/dz.

    With a ``row_checks`` list, append a per-row validity mask to it instead
    of raising for the whole batch.
    """
    vz = state[:, 5]
    if row_checks is not None:
        row_checks.append(torch.isfinite(vz) & (vz > min_vz))
        return _z_derivative(acceleration, state)
    valid = torch.isfinite(vz).all() & (vz > min_vz).all()
    if state.is_cuda and hasattr(torch, "_assert_async"):
        torch._assert_async(valid, f"z-domain integration requires finite vz > min_vz ({min_vz:g})")
    elif not bool(valid.item()):
        raise ValueError(f"z-domain integration requires finite vz > min_vz ({min_vz:g})")
    return _z_derivative(acceleration, state)


def _z_derivative(acceleration: Acceleration, state: Any):
    vz = state[:, 5]
    physical_acceleration = acceleration(state[:, 6], state[:, :6])
    if physical_acceleration.shape != (state.shape[0], 3):
        raise ValueError("acceleration callback must return a tensor with shape [N, 3]")
    inverse_vz = vz.reciprocal()
    return torch.cat(
        (
            state[:, 3:6] * inverse_vz[:, None],
            physical_acceleration * inverse_vz[:, None],
            inverse_vz[:, None],
        ),
        dim=1,
    )


def _step_result(
    z: Any,
    state: Any,
    h: Any,
    new_state: Any,
    error: Any,
    f0: Any,
    f1: Any,
    nfev: int,
    error_secondary: Any = None,
):
    return EmbeddedStep(z, z + h, state, new_state, error, f0, f1, nfev, error_secondary)


def rk45_step(
    acceleration: Acceleration,
    z: Any,
    state: Any,
    h: Any,
    *,
    min_vz: float = 1e-12,
    row_checks: Any = None,
    start: Any = None,
) -> EmbeddedStep:
    """Take one Dormand--Prince RK45 5(4) step over a shared z interval."""
    _validate_state(state)
    h = torch.as_tensor(h, dtype=state.dtype, device=state.device)
    z = torch.as_tensor(z, dtype=state.dtype, device=state.device)
    a = (
        (),
        (1 / 5,),
        (3 / 40, 9 / 40),
        (44 / 45, -56 / 15, 32 / 9),
        (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
        (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
        (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
    )
    b4 = (5179 / 57600, 0.0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40)
    k = []
    for stage in range(7):
        if stage == 0:
            stage_state = state
        else:
            combination = sum((a[stage][j] * k[j] for j in range(stage)), torch.zeros_like(state))
            stage_state = state + h * combination
        k.append(start if stage == 0 and start is not None
                 else _z_rhs(acceleration, stage_state, min_vz, row_checks))
    b5 = a[6]
    high = state + h * sum((b5[j] * k[j] for j in range(6)), torch.zeros_like(state))
    low = state + h * sum((b4[j] * k[j] for j in range(7)), torch.zeros_like(state))
    return _step_result(z, state, h, high, high - low, k[0], k[6], len(k))


# DOP853 core tableau (12 solution stages plus the endpoint derivative stage).
# Coefficients are tabulated from the cited SciPy/Hairer sources. Extra stages
# used solely by DOP853's optional seventh-order dense interpolant are omitted;
# the endpoint derivatives below provide cubic-Hermite event localization.
_DOP853_C = (
    0.0, 0.05260015195876773, 0.0789002279381516, 0.1183503419072274,
    0.2816496580927726, 1 / 3, 0.25, 0.3076923076923077,
    0.6512820512820513, 0.6, 0.8571428571428571, 1.0, 1.0,
)
_DOP853_A = (
    (),
    (0.05260015195876773,),
    (0.0197250569845379, 0.0591751709536137),
    (0.02958758547680685, 0.0, 0.08876275643042054),
    (0.2413651341592667, 0.0, -0.8845494793282861, 0.924834003261792),
    (1 / 27, 0.0, 0.0, 0.17082860872947386, 0.12546768756682242),
    (0.037109375, 0.0, 0.0, 0.17025221101954405, 0.06021653898045596, -0.017578125),
    (0.03709200011850479, 0.0, 0.0, 0.17038392571223998, 0.10726203044637328, -0.015319437748624402, 0.008273789163814023),
    (0.6241109587160757, 0.0, 0.0, -3.3608926294469414, -0.868219346841726, 27.59209969944671, 20.154067550477894, -43.48988418106996),
    (0.47766253643826434, 0.0, 0.0, -2.4881146199716677, -0.590290826836843, 21.230051448181193, 15.279233632882423, -33.28821096898486, -0.020331201708508627),
    (-0.9371424300859873, 0.0, 0.0, 5.186372428844064, 1.0914373489967295, -8.149787010746927, -18.52006565999696, 22.739487099350505, 2.4936055526796523, -3.0467644718982196),
    (2.273310147516538, 0.0, 0.0, -10.53449546673725, -2.0008720582248625, -17.9589318631188, 27.94888452941996, -2.8589982771350235, -8.87285693353063, 12.360567175794303, 0.6433927460157636),
    (0.054293734116568765, 0.0, 0.0, 0.0, 0.0, 4.450312892752409, 1.8915178993145003, -5.801203960010585, 0.3111643669578199, -0.1521609496625161, 0.20136540080403034, 0.04471061572777259),
)
_DOP853_B = _DOP853_A[12]
_DOP853_E3 = (
    -0.18980075407240762, 0.0, 0.0, 0.0, 0.0, 4.450312892752409,
    1.8915178993145003, -5.801203960010585, -0.4226823213237919,
    -0.1521609496625161, 0.20136540080403034, 0.02265179219836082, 0.0,
)
_DOP853_E5 = (
    0.01312004499419488, 0.0, 0.0, 0.0, 0.0, -1.2251564463762044,
    -0.4957589496572502, 1.6643771824549864, -0.35032884874997366,
    0.3341791187130175, 0.08192320648511571, -0.022355307863886294, 0.0,
)


def dop853_step(
    acceleration: Acceleration,
    z: Any,
    state: Any,
    h: Any,
    *,
    min_vz: float = 1e-12,
    row_checks: Any = None,
    start: Any = None,
) -> EmbeddedStep:
    """Take one DOP853 8(5,3) step and return its robust embedded error estimate."""
    _validate_state(state)
    h = torch.as_tensor(h, dtype=state.dtype, device=state.device)
    z = torch.as_tensor(z, dtype=state.dtype, device=state.device)
    k = []
    for stage, row in enumerate(_DOP853_A):
        if stage == 0:
            stage_state = state
        else:
            combination = sum((row[j] * k[j] for j in range(stage)), torch.zeros_like(state))
            stage_state = state + h * combination
        k.append(start if stage == 0 and start is not None
                 else _z_rhs(acceleration, stage_state, min_vz, row_checks))
    high = state + h * sum(
        (_DOP853_B[j] * k[j] for j in range(12)), torch.zeros_like(state)
    )
    e3 = h * sum((_DOP853_E3[j] * k[j] for j in range(13)), torch.zeros_like(state))
    e5 = h * sum((_DOP853_E5[j] * k[j] for j in range(13)), torch.zeros_like(state))
    return _step_result(z, state, h, high, e5, k[0], k[12], len(k), e3)


def scaled_error_rows(step: EmbeddedStep, scale: Any) -> Any:
    """RMS embedded error of each trajectory in units of ``scale``."""
    normalized = step.error / scale
    if step.error_secondary is not None:
        secondary_normalized = step.error_secondary / scale
        primary_norm = torch.linalg.vector_norm(normalized, dim=1, keepdim=True)
        secondary_norm = torch.linalg.vector_norm(secondary_normalized, dim=1, keepdim=True)
        factor = primary_norm / torch.sqrt(
            primary_norm.square() + 0.01 * secondary_norm.square()
        ).clamp_min(torch.finfo(normalized.dtype).tiny)
        normalized = normalized * factor
    return torch.sqrt(normalized.square().mean(dim=1))


def hermite_interpolate(step: EmbeddedStep, fraction: Any) -> Any:
    """Interpolate a batched accepted step with cubic endpoint Hermite data."""
    s = torch.as_tensor(fraction, dtype=step.state_start.dtype, device=step.state_start.device)
    h = step.z_end - step.z_start
    s = s.reshape(-1, 1) if s.ndim else s
    h00 = 2 * s.pow(3) - 3 * s.square() + 1
    h10 = s.pow(3) - 2 * s.square() + s
    h01 = -2 * s.pow(3) + 3 * s.square()
    h11 = s.pow(3) - s.square()
    return (
        h00 * step.state_start
        + h10 * h * step.f_start
        + h01 * step.state_end
        + h11 * h * step.f_end
    )


def integrate_adaptive_z(
    acceleration: Acceleration,
    initial_state: Any,
    stop_z: Any,
    *,
    method: Literal["rk45", "dop853"] = "rk45",
    initial_step: Optional[float] = None,
    min_step: float = 1e-10,
    max_step: Optional[float] = None,
    atol: Any = 1e-9,
    rtol: Any = 1e-7,
    min_vz: float = 1e-12,
    max_steps: int = 100000,
    safety: float = 0.9,
) -> AdaptiveResult:
    """Integrate a batch from each row's current z to ``stop_z``.

    Step-size control uses the maximum across rows of each row's RMS
    ``error / (atol + rtol*scale)``. This keeps an inaccurate trajectory from
    being diluted by adding easy rows to the batch. All rows must move forward
    with finite ``vz > min_vz``. Adaptation and acceptance are intentionally
    nondifferentiable; state values, force parameters, and accepted RK updates
    remain in the autograd graph.
    """
    _validate_state(initial_state)
    if method not in ("rk45", "dop853"):
        raise ValueError("method must be 'rk45' or 'dop853'")
    if initial_state.shape[0] == 0:
        raise ValueError("initial_state must contain at least one trajectory")
    if min_step <= 0 or (max_step is not None and max_step <= 0):
        raise ValueError("min_step and max_step must be positive")
    if max_steps < 1 or not (0 < safety <= 1):
        raise ValueError("max_steps must be positive and safety must be in (0, 1]")

    state = initial_state
    z0 = state[:, 2].mean()
    if not bool(torch.allclose(state[:, 2].detach(), z0.detach().expand_as(state[:, 2]))):
        raise ValueError("all batch rows must start at the same z for a shared adaptive step size")
    stop = torch.as_tensor(stop_z, dtype=state.dtype, device=state.device)
    if stop.numel() != 1:
        raise ValueError("stop_z must be a scalar")
    distance = stop - z0
    direction = 1.0 if bool((distance >= 0).detach().item()) else -1.0
    if direction < 0:
        raise ValueError("integrate_adaptive_z requires stop_z >= the initial batch z")
    span = float(distance.detach().item())
    z = z0
    if span == 0:
        return AdaptiveResult(z.reshape(1), state.unsqueeze(0), 0, 0, 0, ())
    if initial_step is None:
        initial_step = span / 32
    h_value = min(float(initial_step), span)
    if max_step is None:
        max_step = span
    stepper = rk45_step if method == "rk45" else dop853_step
    estimator_order = 4 if method == "rk45" else 7
    accepted = rejected = nfev = 0
    states = [state]
    zs = [z]
    accepted_records = []
    atol_tensor = torch.as_tensor(atol, dtype=state.dtype, device=state.device)
    rtol_tensor = torch.as_tensor(rtol, dtype=state.dtype, device=state.device)

    while bool(((stop - z) > 0).detach().item()):
        if accepted + rejected >= max_steps:
            raise RuntimeError(f"adaptive z integration exceeded max_steps={max_steps}")
        remaining = float((stop - z).detach().item())
        h_value = min(h_value, float(max_step), remaining)
        if h_value < min_step and remaining > min_step:
            raise RuntimeError(f"adaptive step fell below min_step={min_step:g}")
        # Keep the last interval connected to a tensor-valued observation
        # plane. Earlier adaptive size choices are discrete controller output.
        h = stop - z if h_value >= remaining else state.new_tensor(h_value)
        candidate = stepper(acceleration, z, state, h, min_vz=min_vz)
        nfev += candidate.force_evaluations
        scale = atol_tensor + rtol_tensor * torch.maximum(state.abs(), candidate.state_end.abs())
        per_trajectory_error = scaled_error_rows(candidate, scale)
        error_value = float(per_trajectory_error.max().detach().item())
        if error_value <= 1.0:
            state = candidate.state_end
            z = torch.minimum(z + h, stop)
            candidate.z_end = z
            candidate.state_end = state
            accepted += 1
            states.append(state)
            zs.append(z)
            accepted_records.append(candidate)
        else:
            rejected += 1
            remaining_after_rejection = float((stop - z).detach().item())
            if remaining_after_rejection <= min_step:
                raise RuntimeError("adaptive tolerance could not be met at the minimum final step")
        if error_value == 0:
            factor = 5.0
        else:
            factor = safety * error_value ** (-1.0 / (estimator_order + 1))
            factor = min(5.0, max(0.2, factor))
        h_value *= factor

    return AdaptiveResult(
        torch.stack(zs), torch.stack(states), accepted, rejected, nfev, tuple(accepted_records)
    )
