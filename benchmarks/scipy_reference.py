"""Independent NumPy/SciPy trajectories used as a reference by the benchmarks.

Each particle is integrated on its own with ``scipy.integrate.solve_ivp`` in time.
Nothing here uses the tensor propagation code that is being checked.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np
from numpy.polynomial import polynomial as poly

Acceleration = Callable[[float, float, float], tuple[float, float, float]]


class ConstantAcceleration:
    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        self.vector = (x, y, z)

    def __call__(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        return self.vector


class StarkQuadrupoleAcceleration:
    """Ideal quadrupole with field ``2 V r / R**2``."""

    def __init__(self, voltage: float, radius: float, mass: float, stark: Sequence[float]):
        self.gradient = 2 * voltage / radius**2
        self.slope = poly.polyder(np.asarray(stark, dtype=np.float64)).tolist()
        self.mass = mass

    def __call__(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        r = math.hypot(x, y)
        if r == 0:
            return 0.0, 0.0, 0.0
        slope = 0.0
        for coefficient in reversed(self.slope):
            slope = slope * self.gradient * r + coefficient
        scale = -slope * self.gradient / (self.mass * r)
        return scale * x, scale * y, 0.0


class PolynomialLensAcceleration:
    """Transverse force of ``V * p(x, y) * profile(z)``, without the axial field."""

    def __init__(
        self,
        voltage: float,
        coefficients: np.ndarray,
        mass: float,
        stark: Sequence[float],
        profile: Callable[[float], float],
    ):
        c = voltage * np.asarray(coefficients, dtype=np.float64)
        shape = c.shape
        dx, dy = poly.polyder(c, axis=0), poly.polyder(c, axis=1)
        parts = [
            dx,
            dy,
            poly.polyder(dx, axis=0),
            poly.polyder(dx, axis=1),
            poly.polyder(dy, axis=1),
        ]
        self.parts = np.zeros((5, *shape))
        for target, part in zip(self.parts, parts):
            target[: part.shape[0], : part.shape[1]] = part
        self.x_powers, self.y_powers = np.arange(shape[0]), np.arange(shape[1])
        self.slope = poly.polyder(np.asarray(stark, dtype=np.float64)).tolist()
        self.mass, self.profile = mass, profile

    def __call__(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        ex, ey, exx, exy, eyy = (self.parts @ y**self.y_powers) @ x**self.x_powers
        norm = math.hypot(ex, ey)
        if norm == 0:
            return 0.0, 0.0, 0.0
        axial = float(self.profile(z))
        slope = 0.0
        for coefficient in reversed(self.slope):
            slope = slope * norm * abs(axial) + coefficient
        scale = -slope * abs(axial) / (norm * self.mass)
        return float(scale * (ex * exx + ey * exy)), float(scale * (ex * exy + ey * eyy)), 0.0


def _solve(
    time: float,
    state: np.ndarray,
    z_stop: float,
    acceleration: Acceleration,
    bore_radius: float | None,
) -> Any:
    from scipy.integrate import solve_ivp

    def derivative(_time: float, s: np.ndarray) -> tuple[float, ...]:
        return (s[3], s[4], s[5], *acceleration(s[0], s[1], s[2]))

    def reached(_time: float, s: np.ndarray) -> float:
        return s[2] - z_stop

    reached.terminal = True  # type: ignore[attr-defined]
    reached.direction = 1  # type: ignore[attr-defined]
    events = [reached]
    if bore_radius is not None:

        def hit(_time: float, s: np.ndarray) -> float:
            return s[0] * s[0] + s[1] * s[1] - bore_radius**2

        hit.terminal = True  # type: ignore[attr-defined]
        events.append(hit)
    duration = 2 * (z_stop - state[2]) / state[5]
    return solve_ivp(
        derivative, (time, time + duration), state, events=events, rtol=1e-7, atol=1e-7
    )


def propagate(
    times: np.ndarray,
    states: np.ndarray,
    z_stop: float,
    acceleration: Acceleration,
    *,
    bore_radius: float | None = None,
    workers: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate every particle to ``z_stop`` or to the wall of a bore on the axis.

    Returns final states, final times, and whether each particle hit the wall.
    """
    from joblib import Parallel, delayed

    solutions = Parallel(n_jobs=workers)(
        delayed(_solve)(float(t), s, z_stop, acceleration, bore_radius)
        for t, s in zip(times, states)
    )
    if any(not s.success or s.status != 1 for s in solutions):
        raise RuntimeError("a reference trajectory did not reach z_stop or the wall")
    hit = np.array([len(s.t_events) > 1 and len(s.t_events[1]) > 0 for s in solutions], dtype=bool)
    return (
        np.array([s.y[:, -1] for s in solutions]),
        np.array([s.t[-1] for s in solutions]),
        hit,
    )


def rk4_fixed_steps(
    states: np.ndarray, z_stop: float, acceleration: Callable[[np.ndarray], np.ndarray], n_steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate all particles together with RK4; the force must not change vz."""
    state = states.copy()
    duration = (z_stop - state[:, 2]) / state[:, 5]
    dt = (duration / n_steps)[:, None]

    def derivative(s: np.ndarray) -> np.ndarray:
        return np.concatenate((s[:, 3:], acceleration(s)), axis=1)

    for _ in range(n_steps):
        k1 = derivative(state)
        k2 = derivative(state + dt / 2 * k1)
        k3 = derivative(state + dt / 2 * k2)
        k4 = derivative(state + dt * k3)
        state = state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return state, duration
