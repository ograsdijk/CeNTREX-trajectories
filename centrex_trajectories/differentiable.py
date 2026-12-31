"""Particle propagation with PyTorch tensors.

:func:`propagate_z` keeps every particle and is differentiable;
:func:`propagate_z_hard` drops particles that hit something and is faster.

States use ``[x, y, z, vx, vy, vz]`` in SI units.  The integrator advances with
``z`` as the independent variable, so every particle must move forward with
positive longitudinal velocity.  Continuous force and aperture parameters can
be PyTorch tensors and remain connected to autograd.

The built-in electric models represent ideal quadrupole fields and the legacy
2D polynomial potential lens. The polynomial model supports a tensor-native
axial profile; arbitrary tabulated 3D COMSOL field maps and physical electrode
geometry are not represented by these force components.
"""

from __future__ import annotations

from dataclasses import dataclass
import numbers
import math
import warnings
from functools import lru_cache
from pathlib import Path
import pickle
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

from .analytic_collisions import (
    SUPPORTED_VOLUMES,
    first_hit_constant_acceleration,
    minimum_margin_constant_acceleration,
)
from .volume_geometry import (
    _parameter,
    Bore,
    PlateElectrodes,
    TiltedBore,
    TiltedPlateElectrodes,
    rotate_to_lab,
    rotate_to_local,
)
from .lens_frame_force import LensFrameSegment

__all__ = [
    "ForceComponent",
    "ConstantAcceleration",
    "Gravity",
    "HarmonicForce",
    "ElectricQuadrupole",
    "StarkQuadrupole",
    "PolynomialElectrostaticLens",
    "DoubleRichardsProfile",
    "MagneticHexapole",
    "Aperture",
    "Segment",
    "CircularAperture",
    "RectangularAperture",
    "RectangularApertureFinite",
    "Bore",
    "TiltedBore",
    "PlateElectrodes",
    "TiltedPlateElectrodes",
    "LensFrameSegment",
    "SimulationResult",
    "HardSimulationResult",
    "IntegrationInterval",
    "IntegrationReport",
    "FrozenStepSchedule",
    "propagate_z",
    "propagate_z_hard",
    "propagate_z_pruned",
]


@dataclass(frozen=True)
class IntegrationInterval:
    """One scheduled interval and the method actually used to advance it."""

    z_start: float
    z_stop: float
    method: str
    reason: str
    active_forces: Tuple[str, ...]
    steps: int
    dz: Optional[float]
    collision_method: str
    scheduled_steps: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "z_start": self.z_start,
            "z_stop": self.z_stop,
            "method": self.method,
            "reason": self.reason,
            "active_forces": list(self.active_forces),
            "steps": self.steps,
            "dz": self.dz,
            "collision_method": self.collision_method,
            "scheduled_steps": self.steps if self.scheduled_steps is None else self.scheduled_steps,
        }


@dataclass(frozen=True)
class FrozenStepSchedule(Sequence[int]):
    """Reusable integer counts guarded by their original boundary order.

    Pass the object returned by ``integration_report.step_schedule`` directly
    to propagation. Its boundary values define cells that parameter updates
    may move within without changing interval ordering.
    """

    counts: Tuple[int, ...]
    boundary_values: Tuple[float, ...]

    def __len__(self) -> int:
        return len(self.counts)

    def __iter__(self):
        return iter(self.counts)

    def __getitem__(self, index):
        return self.counts[index]

    def to_dict(self) -> dict:
        return {"counts": list(self.counts), "boundary_values": list(self.boundary_values)}


@dataclass(frozen=True)
class IntegrationReport:
    """Serializable account of the propagation schedule actually executed.

    The integer step schedule is selected from detached current boundary
    values. Gradients flow through the resulting differentiable interval
    lengths and step positions, but not through ``ceil`` or changes in
    boundary ordering; rebuild the schedule when those discrete choices
    change during optimization.
    """

    steps_per_m: float
    integrator: str
    collision_detection: str
    intervals: Tuple[IntegrationInterval, ...]
    backend: str = "torch"

    def to_dict(self) -> dict:
        return {
            "steps_per_m": self.steps_per_m,
            "integrator": self.integrator,
            "collision_detection": self.collision_detection,
            "backend": self.backend,
            "step_schedule": self.step_schedule.to_dict(),
            "intervals": [interval.to_dict() for interval in self.intervals],
        }

    @property
    def step_schedule(self) -> FrozenStepSchedule:
        """Frozen counts and boundary-order guard for replay during fitting."""
        return FrozenStepSchedule(
            tuple(
                interval.steps if interval.scheduled_steps is None else interval.scheduled_steps
                for interval in self.intervals
            ),
            (() if not self.intervals else
             (self.intervals[0].z_start,) + tuple(interval.z_stop for interval in self.intervals)),
        )

    def to_markdown(self) -> str:
        """Render a compact human-readable schedule."""
        rows = [
            "| z interval (m) | method | reason | active forces | advances | dz (m) | collision check |",
            "|---|---|---|---|---:|---:|---|",
        ]
        for item in self.intervals:
            interval = f"{item.z_start:.9g}-{item.z_stop:.9g}"
            forces = ", ".join(item.active_forces) or "—"
            dz = "—" if item.dz is None else f"{item.dz:.6g}"
            rows.append(
                f"| {interval} | {item.method} | {item.reason} | {forces} | "
                f"{item.steps} | {dz} | {item.collision_method} |"
            )
        return "\n".join(rows) + (
            "\n\nAdvances are numerical steps for numerical rows and one analytic "
            "operation for an exact row."
        )


def _validate_step_schedule(
    step_schedule: Optional[Sequence[int]], knots: Sequence[Any], start_z: float
) -> Optional[Tuple[int, ...]]:
    if step_schedule is None:
        return None
    if isinstance(step_schedule, (str, bytes)):
        raise TypeError("step_schedule must be a sequence of positive integers")
    current_targets = tuple(float(key) for key, _ in knots if key > start_z)
    current_boundaries = (float(start_z),) + current_targets
    if isinstance(step_schedule, FrozenStepSchedule):
        original = step_schedule.boundary_values
        if len(original) != len(current_boundaries):
            raise ValueError("step_schedule boundary count changed; rebuild the frozen schedule")
        for index, (old, new) in enumerate(zip(original, current_boundaries)):
            gaps = []
            if index:
                gaps.append(old - original[index - 1])
            if index + 1 < len(original):
                gaps.append(original[index + 1] - old)
            max_move = min(gaps) / 2 if gaps else float("inf")
            if abs(new - old) >= max_move:
                raise ValueError(
                    "step_schedule boundary moved outside its original ordering cell; "
                    "rebuild the frozen schedule"
                )
        fixed = step_schedule.counts
    else:
        fixed = tuple(step_schedule)
    expected = len(current_targets)
    if len(fixed) != expected:
        raise ValueError(
            f"step_schedule has {len(fixed)} entries, but this beamline has "
            f"{expected} scheduled intervals"
        )
    if any(
        isinstance(count, bool)
        or not isinstance(count, numbers.Integral)
        or count < 1
        for count in fixed
    ):
        raise ValueError("step_schedule entries must be positive integers")
    return tuple(int(count) for count in fixed)


def _steps_for_interval(length: float, steps_per_m: float) -> int:
    scaled = max(0.0, length * steps_per_m)
    nearest = round(scaled)
    if math.isclose(scaled, nearest, rel_tol=0.0, abs_tol=1e-12 * max(1.0, scaled)):
        scaled = float(nearest)
    return max(1, int(math.ceil(scaled)))


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise ImportError(
            "The differentiable backend requires PyTorch. Install torch separately."
        ) from exc
    return torch


@lru_cache(maxsize=1)
def _default_stark_coefficients() -> Tuple[float, ...]:
    """Packaged TlF Stark energy polynomial in J and V/m."""
    data_path = Path(__file__).resolve().parent / "saved_data" / "stark_poly.pkl"
    with data_path.open("rb") as f:
        return tuple(pickle.load(f).tolist())


# Units that keep every Stark term representable in single precision. In SI the
# coefficients of the higher field powers are below its smallest number.
_FIELD_UNIT = 1.0e6  # V/m
_MASS_UNIT = 1.0e-25  # kg


def _stark_slope_over_mass(field: Any, coefficients: Sequence[Any], mass: Any):
    """Return ``dU/dE / mass`` for ``U(E) = sum(c[i] * E**i)``."""
    scaled = [
        i * coefficients[i] * (_FIELD_UNIT ** (i - 1) / _MASS_UNIT)
        for i in range(1, len(coefficients))
    ]
    u = field / _FIELD_UNIT
    slope = _parameter(scaled[-1], field).expand_as(field)
    for value in reversed(scaled[:-1]):
        slope = _torch().addcmul(_parameter(value, field), slope, u)
    return slope / _parameter(mass / _MASS_UNIT, field)


def _tuple3(value: Any) -> Tuple[Any, Any, Any]:
    if isinstance(value, (tuple, list)):
        if len(value) != 3:
            raise ValueError("Expected a scalar or a sequence of three values.")
        return value[0], value[1], value[2]
    return value, value, value


class ForceComponent:
    """Base protocol for a force returning batched acceleration in m/s²."""

    def acceleration(self, time: Any, state: Any) -> Any:
        raise NotImplementedError


@dataclass
class ConstantAcceleration(ForceComponent):
    """A declared constant Cartesian acceleration in m/s²."""

    acceleration_vector: Sequence[Any] = (0.0, 0.0, 0.0)

    def acceleration(self, time: Any, state: Any) -> Any:
        torch = _torch()
        return torch.stack(
            [_parameter(v, state) for v in self.acceleration_vector]
        ).expand(state.shape[0], 3)


@dataclass
class Gravity(ConstantAcceleration):
    """Constant acceleration, defaulting to terrestrial gravity along ``-y``."""

    acceleration_vector: Sequence[Any] = (0.0, -9.80665, 0.0)


@dataclass
class HarmonicForce(ForceComponent):
    """Linear restoring acceleration ``a_i = -omega2_i * (r_i-center_i)``.

    ``omega2`` is angular frequency squared in s⁻² and may be a scalar or a
    three-tuple. Tensor values are supported for optimization.
    """

    omega2: Any
    center: Sequence[Any] = (0.0, 0.0, 0.0)

    def acceleration(self, time: Any, state: Any) -> Any:
        omega2 = _tuple3(self.omega2)
        center = _tuple3(self.center)
        return -_torch().stack(
            [
                _parameter(omega2[i], state)
                * (state[:, i] - _parameter(center[i], state))
                for i in range(3)
            ],
            dim=1,
        )


@dataclass
class ElectricQuadrupole(ForceComponent):
    """Ideal transverse quadrupole acceleration in its rotated frame.

    ``gradient`` is the signed acceleration gradient in s⁻². The model uses
    ``(a_x, a_y) = gradient * (x, -y)`` relative to ``center``; this compact
    component is useful for differentiable beamline studies and does not model
    electrode fringe fields or a molecule-specific Stark curve.
    """

    gradient: Any
    center: Sequence[Any] = (0.0, 0.0)
    angle: Any = 0.0

    def acceleration(self, time: Any, state: Any) -> Any:
        torch = _torch()
        cx, cy = (_parameter(v, state) for v in self.center)
        angle = _parameter(self.angle, state)
        c, s = torch.cos(angle), torch.sin(angle)
        dx, dy = state[:, 0] - cx, state[:, 1] - cy
        xr, yr = c * dx + s * dy, -s * dx + c * dy
        gradient = _parameter(self.gradient, state)
        axr, ayr = gradient * xr, -gradient * yr
        ax, ay = c * axr - s * ayr, s * axr + c * ayr
        return torch.stack((ax, ay, torch.zeros_like(ax)), dim=1)


def _lens_frame_position(lens: Any, state: Any):
    """Position relative to a lens's center and pivot in its tilted frame."""
    origin = _torch().stack(
        [_parameter(v, state) for v in (lens.center[0], lens.center[1], lens.pivot_z)]
    )
    return rotate_to_local(state[:, :3] - origin, lens.tilt, lens.tilt_y)


class StarkQuadrupole(ForceComponent):
    """Tensor-native quadrupole Stark force using a potential polynomial.

    The polynomial follows ``V(E) = sum(c[i] * E**i)`` with electric field in
    V/m and potential energy in joules, matching the packaged TlF Stark data.
    ``voltage``, bore radius, mass, transverse center, and the tilts about x
    (``tilt``) and y (``tilt_y``) through ``pivot_z`` may be tensors. Passing explicit coefficients
    supports other species and field shifts.
    """

    def __init__(
        self,
        voltage: Any,
        bore_radius: float,
        mass: float,
        center: Sequence[Any] = (0.0, 0.0),
        tilt: Any = 0.0,
        stark_coefficients: Optional[Sequence[Any]] = None,
        *,
        tilt_y: Any = 0.0,
        pivot_z: Any = 0.0,
    ):
        torch = _torch()
        bore_radius_check = float(bore_radius.detach().cpu()) if isinstance(bore_radius, torch.Tensor) else float(bore_radius)
        mass_check = float(mass.detach().cpu()) if isinstance(mass, torch.Tensor) else float(mass)
        if not (bore_radius_check > 0 and mass_check > 0):
            raise ValueError("bore_radius and mass must be positive")
        self.voltage = voltage
        self.bore_radius = bore_radius
        self.mass = mass
        self.center = center
        self.tilt = tilt
        self.tilt_y = tilt_y
        self.pivot_z = pivot_z
        if stark_coefficients is None:
            stark_coefficients = _default_stark_coefficients()
        self.stark_coefficients = tuple(stark_coefficients)
        if len(self.stark_coefficients) < 2:
            raise ValueError("stark_coefficients must define a nonconstant polynomial")

    def acceleration(self, time: Any, state: Any) -> Any:
        torch = _torch()
        local = _lens_frame_position(self, state)
        xr, yr = local[:, 0], local[:, 1]
        radius = torch.linalg.vector_norm(torch.stack((xr, yr), dim=1), dim=1)
        bore_radius = _parameter(self.bore_radius, state)
        voltage = _parameter(self.voltage, state)
        # The Stark energy depends on the field magnitude, not its sign
        voltage = torch.where(voltage < 0, -voltage, voltage)
        field_gradient = 2 * voltage / bore_radius**2
        electric_field = field_gradient * radius
        slope = _stark_slope_over_mass(electric_field, self.stark_coefficients, self.mass)
        # Unit radial vector is zero at the axis, where the ideal radial model
        # has no preferred direction.
        safe_radius = torch.where(radius > 0, radius, torch.ones_like(radius))
        scale = -slope * field_gradient / safe_radius
        local_force = torch.stack((scale * xr, scale * yr, torch.zeros_like(xr)), dim=1)
        return rotate_to_lab(local_force, self.tilt, self.tilt_y)


@lru_cache(maxsize=16)
def _derivative_transform(nx: int, ny: int, device: Any, dtype: Any):
    """Matrix from ``c[i, j]`` to the coefficients of a polynomial's derivatives.

    The rows run over ``x**i * y**j`` and then over the six results of
    ``_poly2d_bundle``.
    """
    torch = _torch()
    with torch.inference_mode(False):
        ident_x, ident_y = torch.eye(nx, dtype=torch.float64), torch.eye(ny, dtype=torch.float64)
        dx = torch.diag(torch.arange(1.0, nx, dtype=torch.float64), 1)
        dy = torch.diag(torch.arange(1.0, ny, dtype=torch.float64), 1)
        pairs = (
            (ident_x, ident_y), (dx, ident_y), (ident_x, dy),
            (dx @ dx, ident_y), (dx, dy), (ident_x, dy @ dy),
        )
        maps = torch.stack([torch.kron(a, b) for a, b in pairs], dim=1)
        return maps.reshape(-1, nx * ny).to(device=device, dtype=dtype)


def _ones(z: Any) -> Any:
    """Axial profile of a lens without ends."""
    return _torch().ones_like(z)


def _zeros(z: Any) -> Any:
    """Derivative of :func:`_ones`."""
    return _torch().zeros_like(z)


class PolynomialElectrostaticLens(ForceComponent):
    """Stark force of a fitted electrostatic lens.

    ``potential_xy_coefficients[i, j]`` is the coefficient of ``x**i*y**j``
    in the potential at 1 V. The force evaluates the
    measured/fitted transverse polynomial, an optional axial potential profile,
    and a polynomial Stark energy. The voltage, center, tilt, and polynomial
    coefficients may be tensors for autograd. ``potential_z`` and
    ``potential_z_derivative`` are optional tensor-native callables receiving
    lens-frame z; by default the axial profile is constant.

    ``force_model="fast"`` reproduces the production transverse-only
    approximation. ``"full"`` includes the axial field but omits the axial
    profile's second derivative, so it is exact only where that vanishes. ``"full_potential"`` derives
    the force from the scalar potential ``Phi = P(x,y) Z(z)`` and includes
    every first and second derivative. The latter requires tensor-native
    ``potential_z_derivative`` and ``potential_z_second_derivative`` callables
    when a custom profile is supplied. This remains a separable polynomial
    model, not a general 3D COMSOL field-map reader. ``legacy_force`` remains
    as a compatibility alias; its default stays ``"fast"``.
    """

    def __init__(
        self,
        voltage: Any,
        potential_xy_coefficients: Any,
        mass: Any,
        *,
        center: Sequence[Any] = (0.0, 0.0),
        tilt: Any = 0.0,
        tilt_y: Any = 0.0,
        pivot_z: Any = 0.0,
        stark_coefficients: Optional[Sequence[Any]] = None,
        potential_z: Optional[Any] = None,
        potential_z_derivative: Optional[Any] = None,
        potential_z_second_derivative: Optional[Any] = None,
        legacy_force: str = "fast",
        force_model: Optional[str] = None,
    ):
        torch = _torch()
        coeffs = torch.as_tensor(potential_xy_coefficients)
        if coeffs.ndim != 2 or not coeffs.numel():
            raise ValueError("potential_xy_coefficients must be a nonempty 2D matrix")
        self.voltage = voltage
        self.potential_xy_coefficients = potential_xy_coefficients
        self.mass = mass
        self.center = center
        self.tilt = tilt
        self.tilt_y = tilt_y
        self.pivot_z = pivot_z
        if force_model is not None and legacy_force != "fast" and legacy_force != force_model:
            raise ValueError("force_model and legacy_force specify different force models")
        selected_force_model = force_model if force_model is not None else legacy_force
        if selected_force_model not in ("fast", "full", "full_potential"):
            raise ValueError("force_model must be 'fast', 'full', or 'full_potential'")
        if selected_force_model == "full" and potential_z is not None and potential_z_derivative is None:
            raise ValueError("full force with a custom potential_z requires its derivative")
        if selected_force_model == "full_potential" and potential_z is not None and (
            potential_z_derivative is None or potential_z_second_derivative is None
        ):
            raise ValueError(
                "full_potential force with a custom potential_z requires its first "
                "and second derivatives"
            )
        self.force_model = selected_force_model
        # Retain the legacy attribute for callers that inspected it directly.
        self.legacy_force = selected_force_model
        self.potential_z = potential_z or _ones
        self.potential_z_derivative = potential_z_derivative or _zeros
        self.potential_z_second_derivative = potential_z_second_derivative or _zeros
        if stark_coefficients is None:
            stark_coefficients = _default_stark_coefficients()
        self.stark_coefficients = tuple(stark_coefficients)
        if len(self.stark_coefficients) < 2:
            raise ValueError("stark_coefficients must define a nonconstant polynomial")

    @staticmethod
    def _poly2d_bundle(coefficients: Any, x: Any, y: Any):
        """Evaluate a polynomial and its first/second derivatives together.

        The derivatives are polynomials of the same degree, so all six results
        come from one product of the monomials with transformed coefficients.
        Coefficient tensors retain their gradients.

        Returns the potential, d/dx, d/dy, d²/dx², d²/dxdy and d²/dy².
        """
        torch = _torch()
        coeff = _parameter(coefficients, x)
        nx, ny = coeff.shape
        def powers(value, count):
            terms = [torch.ones_like(value)]
            for _ in range(count - 1):
                terms.append(terms[-1] * value)
            return torch.stack(terms)

        transform = _derivative_transform(nx, ny, x.device, x.dtype)
        forms = (transform @ coeff.reshape(-1)).reshape(nx, ny, 6)
        # Sum over y first, with particles along the last axis: the fastest order
        # and layout measured on a GPU.
        inner = forms.transpose(1, 2).reshape(6 * nx, ny) @ powers(y, ny)
        return (inner.reshape(nx, 6, -1) * powers(x, nx)[:, None]).sum(dim=0).unbind(dim=0)

    @staticmethod
    def _field_magnitude_and_inverse(field_squared: Any):
        """Preserve the field norm while keeping its zero-field adjoint finite."""
        torch = _torch()
        resolved = field_squared > 1e-30
        magnitude = torch.sqrt(
            torch.where(resolved, field_squared, torch.ones_like(field_squared))
        )
        # The inverse multiplies terms that vanish with the field, so its value
        # of one below the threshold does not matter.
        return magnitude * resolved, magnitude.reciprocal()

    def _axial_profile(self, z: Any, state: Any):
        """Axial profile with the derivatives that the force model needs."""
        profile = self.potential_z
        if (
            type(profile) is DoubleRichardsProfile
            and self.potential_z_derivative == profile.derivative
            and self.potential_z_second_derivative == profile.second_derivative
        ):
            # Its three results share their exponentials and powers
            return profile.with_derivatives(z)
        derivatives = {
            "fast": (), "full": (self.potential_z_derivative,)
        }.get(self.force_model, (self.potential_z_derivative, self.potential_z_second_derivative))
        values = [_parameter(function(z), state) for function in (profile, *derivatives)]
        return (*values, None, None)[:3]

    def acceleration(self, time: Any, state: Any) -> Any:
        torch = _torch()
        x, y, z = _lens_frame_position(self, state).unbind(dim=1)
        polynomial_values = self._poly2d_bundle(self.potential_xy_coefficients, x, y)
        voltage = _parameter(self.voltage, state)
        pz, pz_prime, pz_second = (
            None if value is None else voltage * value for value in self._axial_profile(z, state)
        )
        # For Phi = P(x,y) Z(z), the physical electric field is -grad(Phi). Its
        # minus sign cancels in E dot dE/dq, so grad(Phi) is used instead.
        gx, gy = pz * polynomial_values[1], pz * polynomial_values[2]
        gxx, gxy, gyy = (pz * value for value in polynomial_values[3:])
        squared = gx.square() + gy.square()
        along_x, along_y = gx * gxx + gy * gxy, gx * gxy + gy * gyy
        if self.force_model == "fast":
            # Production legacy propagation uses force_fast_scalar[_tilt]:
            # it evaluates only the transverse field and ignores pz' and Ez.
            along_z = torch.zeros_like(squared)
        else:
            gz, gzx, gzy = (pz_prime * value for value in polynomial_values[:3])
            squared = squared + gz.square()
            along_x, along_y = along_x + gz * gzx, along_y + gz * gzy
            along_z = gx * gzx + gy * gzy
            if self.force_model != "full":
                # "full" omits this term of full_potential
                along_z = along_z + gz * (polynomial_values[0] * pz_second)
        emag, inverse = self._field_magnitude_and_inverse(squared)

        slope = _stark_slope_over_mass(emag, self.stark_coefficients, self.mass)
        local_force = (-slope * inverse)[:, None] * torch.stack((along_x, along_y, along_z), dim=1)
        return rotate_to_lab(local_force, self.tilt, self.tilt_y)


class DoubleRichardsProfile:
    """Tensor-native symmetric double-Richards axial potential profile.

    Parameters follow ``utils.double_richards_symmetric``. Values may be
    tensors, so profile shape parameters remain connected to autograd. Pass
    ``profile`` as ``potential_z``, ``profile.derivative`` as
    ``potential_z_derivative``, and ``profile.second_derivative`` as
    ``potential_z_second_derivative`` for ``full_potential``.
    """

    def __init__(self, c1: Any, c2: Any, y0: Any, dy: Any, Q: Any, B: Any, nu: Any):
        self.c1, self.c2, self.y0, self.dy = c1, c2, y0, dy
        self.Q, self.B, self.nu = Q, B, nu

    def with_derivatives(self, z: Any):
        """Return the profile and its first and second derivatives at ``z``."""
        torch = _torch()
        c1, c2, y0, dy, q, b, nu = (
            float(value) if isinstance(value, numbers.Real) else _parameter(value, z)
            for value in (self.c1, self.c2, self.y0, self.dy, self.Q, self.B, self.nu)
        )
        # Distance inside each end. Both ends share one evaluation.
        # Far outside an end the exponential would overflow and give 0 * inf below
        limit = 0.9 * math.log(torch.finfo(z.dtype).max)
        u = q * torch.exp((-b * torch.stack((z - c1, c2 - z))).clamp(max=limit))
        base = 1 + u
        level = base.pow(-1 / nu)
        slope = u * level / base
        curvature = slope / base * (u / nu - 1)
        value = y0 + dy * (level.sum(dim=0) - 1)
        first = (dy * b / nu) * (slope[0] - slope[1])
        second = (dy * b * b / nu) * curvature.sum(dim=0)
        return value, first, second

    def __call__(self, z: Any):
        return self.with_derivatives(z)[0]

    def derivative(self, z: Any):
        return self.with_derivatives(z)[1]

    def second_derivative(self, z: Any):
        return self.with_derivatives(z)[2]


@dataclass
class MagneticHexapole(ForceComponent):
    """Effective transverse acceleration for an ideal magnetic multipole.

    ``order`` is the multipole order, 3 (default) for a hexapole. The
    acceleration is ``gradient * r**(order - 2)`` along the radius, so it is
    linear for a hexapole. The signed ``gradient`` parameter is an effective
    acceleration gradient (s⁻² for a hexapole), incorporating the particle's magnetic response and field strength.
    This avoids imposing a particular species or magnetic-state convention.
    The idealized field is transverse and has no fringe or longitudinal term.
    ``from_geometry`` maps the ideal geometry and particle response to
    this gradient, including the segmented-magnet aperture factor. The
    model still assumes a fixed magnetic moment aligned with the local field.
    """

    gradient: Any
    center: Sequence[Any] = (0.0, 0.0)
    order: int = 3

    @classmethod
    def from_geometry(
        cls,
        Rin: Any,
        Rout: Any,
        M: int,
        magnetic_moment: Any,
        mass: Any,
        *,
        n: int = 3,
        center: Sequence[Any] = (0.0, 0.0),
        remanence: Any = 1.0,
    ) -> "MagneticHexapole":
        """Build the effective gradient from the hexapole geometry.

        ``Rin``, ``Rout``, magnetic moment, mass, and ``remanence`` can be
        tensors. ``M`` and ``n`` are discrete geometry choices and cannot be
        optimized by autograd. ``n`` is the multipole order. ``remanence`` is
        the remanent field of the magnet material in tesla.
        """
        torch = _torch()
        values = (Rin, Rout, magnetic_moment, mass, remanence)
        refs = [value for value in values if isinstance(value, torch.Tensor)]
        reference = refs[0] if refs else torch.tensor(0.0, dtype=torch.float64)
        rin, rout, mu, particle_mass, br = (
            _parameter(value, reference) for value in values
        )
        m_segments = torch.as_tensor(M, dtype=reference.dtype, device=reference.device)
        if n > 1:
            order = torch.as_tensor(n, dtype=reference.dtype, device=reference.device)
            bar = (
                order
                / (order - 1)
                * torch.cos(torch.pi / m_segments) ** n
                * torch.sin(n * torch.pi / m_segments)
                / (n * torch.pi / m_segments)
                * (1 - (rin / rout) ** (n - 1))
            )
        elif n == 1:
            bar = (
                torch.sin(2 * torch.pi / m_segments)
                / (2 * torch.pi / m_segments)
                * torch.log(rout / rin)
            )
        else:
            raise ValueError("n must be at least 1")
        # |B| = br * bar * (r / rin)**(n - 1), and the force is -mu * grad |B|
        gradient = -(n - 1) * br * bar * mu / (rin ** (n - 1) * particle_mass)
        return cls(gradient=gradient, center=center, order=n)

    def acceleration(self, time: Any, state: Any) -> Any:
        torch = _torch()
        cx, cy = (_parameter(v, state) for v in self.center)
        gradient = _parameter(self.gradient, state)
        dx, dy = state[:, 0] - cx, state[:, 1] - cy
        if self.order != 3:
            # The direction of the force is undefined on the axis; use zero there
            squared = dx.square() + dy.square()
            nonzero = squared > 0
            safe = torch.where(nonzero, squared, torch.ones_like(squared))
            scale = torch.where(
                nonzero, safe.pow((self.order - 3) / 2), torch.zeros_like(squared)
            )
            gradient = gradient * scale
        ax, ay = gradient * dx, gradient * dy
        return torch.stack((ax, ay, torch.zeros_like(ax)), dim=1)


class Aperture:
    """A thin aperture plane with differentiable soft and hard acceptance."""

    def __init__(self, z: float, *, name: Optional[str] = None):
        self.name = name
        # Keep tensor-valued plane locations intact for autograd. Sorting uses
        # detached scalar keys only; integration retains the original tensor.
        self.z = z

    def signed_margin(self, state: Any) -> Any:
        raise NotImplementedError

    def hard_acceptance(self, state: Any) -> Any:
        return self.signed_margin(state) >= 0

    def smooth_acceptance(self, state: Any, width: float) -> Any:
        return _torch().sigmoid(self.signed_margin(state) / width)


def _is_aperture(item: Any) -> bool:
    """Whether ``item`` is a thin opening, tilted or not, rather than a volume."""
    return isinstance(item, Aperture) or hasattr(item, "plane_signed_distance")


def _check_geometry(apertures: Sequence[Any], volumes: Sequence[Any], forces: Sequence[Any]):
    """Refuse geometry in the wrong argument and undefined sizes or positions."""
    for item in apertures:
        if not (hasattr(item, "z") or hasattr(item, "plane_signed_distance")):
            raise TypeError(
                f"{type(item).__name__} is not an aperture; pass it in volumes or components"
            )
    for item in volumes:
        if _is_aperture(item):
            raise TypeError(
                f"{type(item).__name__} is not a volume; pass it in apertures or components"
            )
        if not hasattr(item, "lab_z_bounds") and not (
            hasattr(item, "start") and hasattr(item, "stop")
        ):
            raise TypeError(f"{type(item).__name__} has no start and stop, which a volume needs")
    builtin = (CircularAperture, RectangularAperture, RectangularApertureFinite, *SUPPORTED_VOLUMES)
    regions = [force.region for force in forces if isinstance(force, LensFrameSegment)]
    for item in (*apertures, *volumes, *regions):
        # A tilted aperture consists of an opening and its alignment
        parts = [item]
        if hasattr(item, "aperture") and hasattr(item, "alignment"):
            parts = [item.aperture, item.alignment]
        # Custom geometry may hold data in which NaN has a meaning
        if not isinstance(parts[0], builtin):
            continue
        for part in parts:
            for name, value in vars(part).items():
                for number in value if isinstance(value, (tuple, list)) else (value,):
                    if isinstance(number, numbers.Real):
                        undefined = math.isnan(number)
                    else:
                        undefined = hasattr(number, "isnan") and bool(number.isnan().any())
                    if undefined:
                        raise ValueError(f"{name} of {type(item).__name__} is NaN")


def _require_positive(**sizes: Any) -> None:
    """Reject a nonpositive scalar size; per-particle tensors are not checked."""
    for name, value in sizes.items():
        if getattr(value, "ndim", 0) == 0 and not float(
            value.detach() if hasattr(value, "detach") else value
        ) > 0:
            raise ValueError(f"{name} must be positive")


@dataclass
class Segment:
    """A force active between two longitudinal planes (half-open interval)."""

    start: Any
    stop: Any
    force: ForceComponent


class CircularAperture(Aperture):
    """Circular clear aperture with tensor-valued radius and center allowed."""

    def __init__(
        self,
        z: float,
        radius: Any,
        center: Sequence[Any] = (0.0, 0.0),
        *,
        name: Optional[str] = None,
    ):
        super().__init__(z, name=name)
        _require_positive(radius=radius)
        self.radius, self.center = radius, center

    def signed_margin(self, state: Any) -> Any:
        cx, cy = (_parameter(v, state) for v in self.center)
        radius = _parameter(self.radius, state)
        radial_distance = _torch().linalg.vector_norm(
            _torch().stack((state[:, 0] - cx, state[:, 1] - cy), dim=1), dim=1
        )
        return radius - radial_distance


class RectangularAperture(Aperture):
    """Axis-aligned rectangular aperture with full widths ``width_x/y``."""

    def __init__(
        self,
        z: float,
        width_x: Any,
        width_y: Any,
        center: Sequence[Any] = (0.0, 0.0),
        *,
        name: Optional[str] = None,
    ):
        super().__init__(z, name=name)
        _require_positive(width_x=width_x, width_y=width_y)
        self.width_x, self.width_y, self.center = width_x, width_y, center

    def signed_margin(self, state: Any) -> Any:
        cx, cy = (_parameter(v, state) for v in self.center)
        wx, wy = _parameter(self.width_x, state), _parameter(self.width_y, state)
        mx = wx / 2 - (state[:, 0] - cx).abs()
        my = wy / 2 - (state[:, 1] - cy).abs()
        return _torch().minimum(mx, my)


class RectangularApertureFinite(Aperture):
    """Thin rectangular hole in a plate with finite transverse dimensions.

    A particle passes through the central hole or around *either* outer edge
    of the plate. Widths are full widths, not half widths. The plate has no
    thickness along z; use finite volume geometry for a thick obstacle.
    """

    def __init__(
        self,
        z: Any,
        width_x: Any,
        width_y: Any,
        plate_width_x: Any,
        plate_width_y: Any,
        center: Sequence[Any] = (0.0, 0.0),
        *,
        name: Optional[str] = None,
    ):
        super().__init__(z, name=name)
        widths = (width_x, width_y, plate_width_x, plate_width_y)
        values = [float(v.detach().cpu()) if hasattr(v, "detach") else float(v) for v in widths]
        if not (values[2] > values[0] > 0 and values[3] > values[1] > 0):
            raise ValueError("plate widths must exceed positive hole widths in both axes")
        if len(center) != 2:
            raise ValueError("center must contain x and y")
        self.width_x, self.width_y = width_x, width_y
        self.plate_width_x, self.plate_width_y = plate_width_x, plate_width_y
        self.center = center

    def signed_margin(self, state: Any) -> Any:
        torch = _torch()
        cx, cy = (_parameter(v, state) for v in self.center)
        wx, wy = _parameter(self.width_x, state), _parameter(self.width_y, state)
        pwx = _parameter(self.plate_width_x, state)
        pwy = _parameter(self.plate_width_y, state)
        dx, dy = (state[:, 0] - cx).abs(), (state[:, 1] - cy).abs()
        through_hole = torch.minimum(wx / 2 - dx, wy / 2 - dy)
        around_plate = torch.maximum(dx - pwx / 2, dy - pwy / 2)
        return torch.maximum(through_hole, around_plate)


@dataclass
class SimulationResult:
    """Propagation outputs; every leading dimension retains particle identity."""

    final_state: Any  # [N, 6]
    final_time: Any  # [N]
    particle_ids: Any  # [N]
    hard_survival: Any  # [N] bool
    smooth_survival: Any  # [N], differentiable product of aperture weights
    sampled_z: Any  # [K], includes start and stop
    sampled_states: Any  # [K, N, 6]
    sampled_times: Any  # [K, N]
    sampled_hard_survival: Any = None  # [K, N] cumulative through each sampled plane
    sampled_smooth_survival: Any = None  # [K, N] cumulative through each sampled plane
    integration_report: Optional[IntegrationReport] = None
    diverged: Any = None  # [N] bool: the force made the trajectory unusable


@dataclass
class HardSimulationResult:
    """Hard-pruned propagation results.

    Final arrays contain only particles that survived the whole beamline.
    ``source_particle_ids`` and ``hard_survival`` retain the original input
    order. Sample arrays are ragged tuples: each entry contains only particles
    still alive after collision checks at that plane. Rejection kind is 0 for
    survivors, 1 for an aperture, 2 for a volume, and 3 for a trajectory whose
    force made ``vz`` nonpositive or the state nonfinite; rejection indices
    refer to the corresponding input ``apertures`` or ``volumes`` sequence,
    followed by those of ``components``. ``rejection_counts`` and
    ``rejection_elements`` translate them to names.
    ``rejection_z``, ``rejection_time``, and ``rejection_state`` describe the
    first detected collision in source order; survivors have NaN values.

    Selection is discrete and has no gradient. Surviving state trajectories
    and force parameters remain connected to autograd through tensor indexing.
    This result is intended for forward simulation, not smooth survival-loss
    optimization.
    """

    final_state: Any  # [N_survivors, 6]
    final_time: Any  # [N_survivors]
    particle_ids: Any  # [N_survivors]
    source_particle_ids: Any  # [N_source]
    hard_survival: Any  # [N_source] bool, in source order
    rejection_kind: Any  # [N_source] int: 0 alive, 1 aperture, 2 volume, 3 diverged
    rejection_index: Any  # [N_source] int: index in corresponding input sequence
    rejection_z: Any  # [N_source], NaN for survivors
    rejection_time: Any  # [N_source], NaN for survivors
    rejection_state: Any  # [N_source, 6], NaN for survivors
    final_source_indices: Any  # [N_survivors], row indices into source arrays
    sampled_z: Any  # [K]
    sampled_states: Any  # tuple of [N_alive_at_plane, 6]
    sampled_times: Any  # tuple of [N_alive_at_plane]
    sampled_particle_ids: Any  # tuple of [N_alive_at_plane]
    sampled_source_indices: Any  # tuple of [N_alive_at_plane], input row indices
    integration_report: Optional[IntegrationReport] = None
    aperture_names: Tuple[str, ...] = ()
    volume_names: Tuple[str, ...] = ()

    def _rejection_name(self, kind: int, index: int) -> Optional[str]:
        if kind == 0:
            return None
        if kind == 3:
            return "diverged"
        return (self.aperture_names if kind == 1 else self.volume_names)[index]

    def rejection_elements(self) -> List[Optional[str]]:
        """Name of the element that stopped each source particle, else ``None``."""
        return [
            self._rejection_name(kind, index)
            for kind, index in zip(self.rejection_kind.tolist(), self.rejection_index.tolist())
        ]

    def rejection_counts(self) -> Dict[str, int]:
        """Number of particles stopped by each element, largest first."""
        torch = _torch()
        # One number for each pair of kind (0 to 3) and index (-1 or more)
        pairs = 4 * (self.rejection_index + 1) + self.rejection_kind
        found = [
            (-count, pair % 4, pair // 4 - 1)
            for pair, count in enumerate(torch.bincount(pairs).tolist())
            if count and pair % 4
        ]
        return {self._rejection_name(kind, index): -count for count, kind, index in sorted(found)}


def _geometry_names(items: Sequence[Any]) -> Tuple[str, ...]:
    """Unique names of geometry objects, from ``name`` or their type and index."""
    names = [getattr(item, "name", None) for item in items]
    return tuple(
        name if name is not None and names.count(name) == 1
        else f"{name if name is not None else type(item).__name__}[{index}]"
        for index, (item, name) in enumerate(zip(items, names))
    )


def _derivative(state: Any, time: Any, forces: Sequence[ForceComponent]):
    torch = _torch()
    inverse_speed = state[:, 5].reciprocal()
    accelerations = [force.acceleration(time, state) for force in forces]
    if accelerations:
        acceleration = accelerations[0]
        for other in accelerations[1:]:
            acceleration = acceleration + other
    else:
        acceleration = torch.zeros_like(state[:, 3:6])
    rates = torch.cat((state[:, 3:], acceleration), dim=1)
    return rates * inverse_speed[:, None], inverse_speed


def _rk4_step(
    state: Any,
    time: Any,
    dz: Any,
    forces: Sequence[ForceComponent],
    *,
    return_derivatives: bool = False,
    row_checks: Optional[list] = None,
    start: Any = None,
):
    torch = _torch()
    d1, t1 = _derivative(state, time, forces) if start is None else start
    state2 = state + (dz / 2) * d1
    d2, t2 = _derivative(state2, time + (dz / 2) * t1, forces)
    state3 = state + (dz / 2) * d2
    d3, t3 = _derivative(state3, time + (dz / 2) * t2, forces)
    state4 = state + dz * d3
    d4, t4 = _derivative(state4, time + dz * t3, forces)
    next_state = state + dz / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
    next_time = time + dz / 6 * (t1 + 2 * t2 + 2 * t3 + t4)
    speeds = torch.stack([s[:, 5] for s in (state, state2, state3, state4, next_state)])
    valid_rows = (torch.isfinite(speeds) & (speeds > 0)).all(dim=0)
    if row_checks is not None:
        row_checks.append(valid_rows)
    # One async device assertion per full RK4 step (rather than one per stage)
    # preserves the forward-motion invariant without a host synchronization.
    elif state.is_cuda and hasattr(torch, "_assert_async"):
        torch._assert_async(
            valid_rows.all(), "vz must remain finite and positive during propagation"
        )
    elif not bool(valid_rows.all().item()):
        raise ValueError("vz must remain finite and positive during propagation")
    if return_derivatives:
        # d1 is already the derivative at the left endpoint. One extra force
        # evaluation supplies the right endpoint derivative for dense output.
        d_end, t_end = _derivative(next_state, next_time, forces)
        return next_state, next_time, d1, d_end, t1, t_end
    return next_state, next_time


class _Step(NamedTuple):
    """One advance in z with the endpoint derivatives of its cubic interpolant."""

    state0: Any
    time0: Any
    state1: Any
    time1: Any
    dz: Any
    derivative0: Any = None
    derivative1: Any = None
    time_derivative0: Any = None
    time_derivative1: Any = None

    def rows(self, index: Any) -> "_Step":
        return _Step(*(
            value[index] if getattr(value, "ndim", 0) else value for value in self
        ))

    def at(self, fraction: Any):
        return _hermite_state(
            self.state0, self.state1, self.time0, self.time1, self.dz,
            self.derivative0, self.derivative1,
            self.time_derivative0, self.time_derivative1, fraction,
        )


# A transverse position no beamline has. Beyond it a fitted field has run away.
_MAX_TRANSVERSE = 1.0e3  # m


def _numerical_step(
    state, time, dz, forces, integrator, *, return_derivatives=False, row_checks=None, start=None
):
    """Advance one common z step with the selected differentiable tableau.

    ``start`` holds the derivatives at the start of the step if the previous
    step already evaluated them. Returns the :class:`_Step` and, for the
    embedded methods, its error data.
    """
    embedded = None
    if integrator == "rk4":
        values = _rk4_step(
            state, time, dz, forces,
            return_derivatives=return_derivatives, row_checks=row_checks, start=start,
        )
        step = _Step(state, time, *values[:2], dz, *values[2:])
    else:
        from .adaptive_integrators import dop853_step, rk45_step

        torch = _torch()

        def acceleration(t, s):
            return torch.stack([force.acceleration(t, s) for force in forces], dim=0).sum(dim=0)

        embedded = (rk45_step if integrator == "rk45" else dop853_step)(
            acceleration, state[0, 2], torch.cat((state, time[:, None]), dim=1), dz,
            row_checks=row_checks,
            start=None if start is None else torch.cat((start[0], start[1][:, None]), dim=1),
        )
        step = _Step(
            state, time, embedded.state_end[:, :6], embedded.state_end[:, 6], dz,
            embedded.f_start[:, :6], embedded.f_end[:, :6],
            embedded.f_start[:, 6], embedded.f_end[:, 6],
        )
    if row_checks is not None:
        torch = _torch()
        row_checks.append(torch.isfinite(step.state1).all(dim=1) & (step.state1[:, 5] > 0))
        row_checks.append((step.state1[:, :2].abs() < _MAX_TRANSVERSE).all(dim=1))
    return step, embedded


def _force_free_step(state: Any, time: Any, dz: Any, return_derivatives: bool) -> _Step:
    torch = _torch()
    step_time = dz / state[:, 5]
    next_state = torch.cat(
        (
            state[:, :2] + state[:, 3:5] * step_time[:, None],
            state[:, 2:3] + dz,
            state[:, 3:6],
        ),
        dim=1,
    )
    next_time = time + step_time
    if not return_derivatives:
        return _Step(state, time, next_state, next_time, dz)
    derivative, time_derivative = _derivative(state, time, ())
    return _Step(
        state, time, next_state, next_time, dz,
        derivative, derivative, time_derivative, time_derivative,
    )


class _StepSize:
    """Shared adaptive step-size control for one numerical interval."""

    def __init__(self, length: float, first: float, rtol: float, atol: float, order: int):
        self.length, self.h = length, min(first, length)
        self.rtol, self.atol, self.order = rtol, atol, order
        self.trials = 0

    def error(self, embedded: Any, rows: Any) -> float:
        """Largest scaled error among ``rows``; z and time are not controlled."""
        from .adaptive_integrators import scaled_error_rows

        torch = _torch()
        if rows is not None and not bool(rows.any().item()):
            return 0.0
        used = [0, 1, 3, 4, 5]
        start, end = embedded.state_start.detach(), embedded.state_end.detach()
        # A velocity error dv displaces a particle by dv/vz per metre of flight.
        absolute = torch.cat(
            (torch.full_like(start[:, :2], self.atol),
             (self.atol * start[:, 5:6]).expand(-1, 3)), dim=1
        )
        scale = absolute + self.rtol * torch.maximum(start[:, used].abs(), end[:, used].abs())
        error = scaled_error_rows(
            _ErrorColumns(
                embedded.error.detach()[:, used],
                None if embedded.error_secondary is None
                else embedded.error_secondary.detach()[:, used],
            ),
            scale,
        )
        return float((error if rows is None else error[rows]).max().item())

    def update(self, error: float) -> None:
        factor = 5.0 if error == 0 else 0.9 * error ** (-1.0 / (self.order + 1))
        self.h *= min(5.0, max(0.2, factor))


class _ErrorColumns(NamedTuple):
    error: Any
    error_secondary: Any


def _guarded_step(
    state, time, dz, forces, integrator, diverged, *, return_derivatives,
    control: Optional[_StepSize] = None, controlled_rows: Any = None, start: Any = None,
):
    """Advance a batch, dropping the force on rows it drives out of range.

    Returns the step and the updated ``diverged`` mask, or ``None`` in place of
    the step if ``control`` rejects it. Diverged rows continue in a straight
    line, so their values and gradients stay finite.
    """
    torch = _torch()
    if state.shape[0] == 0:
        return _force_free_step(state, time, dz, return_derivatives), diverged
    while True:
        used_state = state
        if diverged is not None:
            if bool(diverged.all().item()):
                return _force_free_step(state, time, dz, return_derivatives), diverged
            # Evaluate the force on harmless stand-ins for diverged rows. All rows
            # stay in place, so per-particle force parameters keep their order.
            stand_in = state.detach()[torch.nonzero(~diverged)[0]]
            used_state = torch.where(diverged[:, None], stand_in, state)
        checks: list = []
        step, embedded = _numerical_step(
            used_state, time, dz, forces, integrator,
            return_derivatives=return_derivatives, row_checks=checks,
            start=start if diverged is None else None,
        )
        valid = torch.stack(checks).all(dim=0)
        if diverged is not None:
            valid = valid | diverged
        all_valid = bool(valid.all().item())
        if control is not None:
            # Retry with a shorter step before giving up on a trajectory
            if not all_valid and control.h > control.length / 1024:
                control.h *= 0.2
                return None, diverged
            if all_valid:
                selected = controlled_rows
                if diverged is not None:
                    selected = ~diverged if selected is None else selected & ~diverged
                error = control.error(embedded, selected)
                accepted = error <= 1.0
                if not accepted and control.h <= 1e-9:
                    raise RuntimeError(
                        "the requested tolerance cannot be met with steps of 1 nm; "
                        "increase rtol or atol"
                    )
                control.update(error)
                if not accepted:
                    return None, diverged
        if all_valid:
            break
        diverged = ~valid if diverged is None else diverged | ~valid
    if diverged is None:
        return step, diverged
    drift = _force_free_step(state, time, dz, return_derivatives)
    merged = [
        torch.where(diverged if free.ndim == 1 else diverged[:, None], free, forced)
        if getattr(free, "ndim", 0) else free
        for free, forced in zip(drift[2:], step[2:])
    ]
    return _Step(state, time, *merged), diverged


class _PrunedForce:
    """Evaluate a force after particles were removed from the batch.

    A force with one parameter per source particle no longer fits the smaller
    batch. It is then evaluated for all source rows, where lost ones keep their
    source state, and the rows still alive are returned.
    """

    def __init__(self, force: Any, source: Any, rows: Any):
        self.force, self.source, self.rows = force, source.detach(), rows
        self.whole = False

    def acceleration(self, time: Any, state: Any) -> Any:
        torch = _torch()
        count = self.source.shape[0]
        if state.shape[0] == count:
            return self.force.acceleration(time, state)
        if not self.whole:
            try:
                result = self.force.acceleration(time, state)
                if tuple(result.shape) == (state.shape[0], 3):
                    return result
            except torch.OutOfMemoryError:
                raise
            except (RuntimeError, ValueError, IndexError):
                pass
        rows = self.rows()
        states = self.source.index_copy(0, rows, state)
        times = time.new_zeros(count).index_copy(0, rows, time)
        result = self.force.acceleration(times, states)[rows]
        self.whole = True
        return result


def _warn_diverged(count: int, stacklevel: int = 3) -> None:
    if count:
        warnings.warn(
            f"{count} particle(s) were counted as lost because the force made vz "
            "nonpositive or their state nonfinite. Check that the field model is only "
            "used where it is valid, and the step size.",
            RuntimeWarning,
            stacklevel=stacklevel,
        )


def _has_builtin_wall(volume: Any) -> bool:
    """False for a subclass of a built-in volume that defines another wall."""
    kind = next((kind for kind in type(volume).__mro__ if "signed_margin" in vars(kind)), None)
    return kind in SUPPORTED_VOLUMES


def _clear_regions(volume: Any) -> Optional[Any]:
    """The volume's ``convex_clear_regions``, unless they belong to another wall."""
    own = getattr(type(volume), "convex_clear_regions", None)
    inherited = any(own is kind.convex_clear_regions for kind in SUPPORTED_VOLUMES)
    if inherited and not _has_builtin_wall(volume):
        return None
    return getattr(volume, "convex_clear_regions", None)


def _possible_contact_rows(volumes: Sequence[Any], step: _Step):
    """Rows whose interpolated path may touch a volume.

    A cubic path stays inside the hull of its four Bezier points. If one convex
    region without walls holds all four, the path cannot touch the volume.
    """
    torch = _torch()
    n = step.state0.shape[0]
    with torch.no_grad():
        possible = torch.zeros(n, dtype=torch.bool, device=step.state0.device)
        points = None
        for volume in volumes:
            regions = _clear_regions(volume)
            if regions is None:
                possible[:] = True
                break
            if points is None:
                points = torch.cat((
                    step.state0,
                    step.state0 + step.dz / 3 * step.derivative0,
                    step.state1 - step.dz / 3 * step.derivative1,
                    step.state1,
                ))
            inside = regions(points)
            possible |= ~inside.reshape(inside.shape[0], 4, n).all(dim=1).any(dim=0)
    return torch.nonzero(possible).flatten()


def _probe_fractions(volumes: Sequence[Any], step: _Step, substeps: int) -> list:
    """Uniform fractions, plus points just inside the edges a path crosses.

    A path can clip an edge for less than one probe spacing; the point where it
    crosses the edge plane finds that contact.
    """
    torch = _torch()
    fractions: list = [index / substeps for index in range(1, substeps + 1)]
    margin = 1e-9 if step.state0.dtype == torch.float64 else 1e-4
    for volume in volumes:
        distances = getattr(volume, "edge_plane_distances", None)
        if distances is None:
            continue
        for plane, (d0, d1) in enumerate(zip(distances(step.state0), distances(step.state1))):
            # Includes steps that begin or end exactly on the plane
            crossed = (d0 <= 0) != (d1 <= 0)
            if not bool(crossed.any().item()):
                continue
            # The path is almost straight, so secant steps converge at once. The
            # last one keeps the gradient of the crossing position.
            slope = torch.where(crossed, d1 - d0, torch.ones_like(d0)).detach()
            fraction = torch.where(crossed, -d0.detach() / slope, torch.ones_like(d0))
            for iteration in range(4):
                with torch.set_grad_enabled(torch.is_grad_enabled() and iteration == 3):
                    value = distances(step.at(fraction)[0])[plane]
                    fraction = torch.where(crossed, fraction - value / slope, fraction)
            inward = margin * slope.sign()
            fractions.append(torch.where(crossed, (fraction + inward).clamp(0, 1), fraction))
    return fractions


def _probe_margin(volume: Any, state: Any):
    margin = volume.signed_margin(state)
    if margin.shape != (state.shape[0],):
        raise ValueError("volume signed_margin must return one value per particle")
    return margin


def _minimum_probe_margins(volumes: Sequence[Any], step: _Step, substeps: int) -> list:
    """Smallest sampled margin of every volume over a step.

    The search keeps no gradient graph. Only the state at the smallest margin
    is evaluated again with gradients, which gives the gradient of the minimum.
    """
    torch = _torch()
    fractions = _probe_fractions(volumes, step, substeps)
    best = [None] * len(volumes)
    where = [None] * len(volumes)
    with torch.no_grad():
        for fraction in fractions:
            state = step.at(fraction)[0]
            full = torch.as_tensor(fraction, dtype=state.dtype, device=state.device)
            full = full.expand(state.shape[0])
            for index, volume in enumerate(volumes):
                margin = _probe_margin(volume, state)
                if best[index] is None:
                    best[index], where[index] = margin, full
                else:
                    smaller = margin < best[index]
                    best[index] = torch.where(smaller, margin, best[index])
                    where[index] = torch.where(smaller, full, where[index])
    if not torch.is_grad_enabled():
        return best
    margins = []
    for index, volume in enumerate(volumes):
        fraction = where[index]
        for candidate in fractions[substeps:]:
            fraction = torch.where(fraction == candidate.detach(), candidate, fraction)
        margins.append(_probe_margin(volume, step.at(fraction)[0]))
    return margins


class _VolumeHits(NamedTuple):
    """Detected clear-to-wall brackets waiting for exact contact points."""

    source_rows: Any
    step: _Step
    brackets: dict  # volume index -> (mask, lower fraction, upper fraction)


def _find_volume_hits(active_volumes, step: _Step, source_rows: Any, substeps: int):
    """Return the hit mask of a step and brackets for its first contacts."""
    torch = _torch()
    n = step.state0.shape[0]
    rows = _possible_contact_rows([volume for _, volume in active_volumes], step)
    hit = torch.zeros(n, dtype=torch.bool, device=step.state0.device)
    if rows.numel() == 0:
        return hit, None
    with torch.no_grad():
        near = _Step(*(
            value.detach() if hasattr(value, "detach") else value for value in step.rows(rows)
        ))
        volumes = [volume for _, volume in active_volumes]
        fractions = torch.stack([
            torch.as_tensor(value, dtype=near.state0.dtype, device=hit.device).expand(len(rows))
            for value in _probe_fractions(volumes, near, substeps)
        ])
        if fractions.shape[0] > substeps:
            fractions = fractions.sort(dim=0).values
        zero = torch.zeros_like(near.time0)
        found = [torch.zeros_like(rows, dtype=torch.bool) for _ in volumes]
        lower, upper = [zero] * len(volumes), [zero] * len(volumes)
        previous = [_probe_margin(volume, near.state0) >= 0 for volume in volumes]
        before = zero
        for fraction in fractions:
            state = near.at(fraction)[0]
            for index, volume in enumerate(volumes):
                clear = _probe_margin(volume, state) >= 0
                crossed = previous[index] & ~clear & ~found[index]
                lower[index] = torch.where(crossed, before, lower[index])
                upper[index] = torch.where(crossed, fraction, upper[index])
                found[index] = found[index] | crossed
                previous[index] = clear
            before = fraction
        near_hit = torch.stack(found).any(dim=0)
        contacts = torch.nonzero(near_hit).flatten()
        if contacts.numel() == 0:
            return hit, None
        hit[rows[contacts]] = True
        brackets = {
            index: (mask[contacts], low[contacts], high[contacts])
            for (index, _), mask, low, high in zip(active_volumes, found, lower, upper)
        }
        return hit, _VolumeHits(source_rows[rows[contacts]], near.rows(contacts), brackets)


def _resolve_volume_hits(pending: Sequence[_VolumeHits], volumes: Sequence[Any]):
    """Locate the first contact of all pending hits in one batch.

    Returns source rows, volume indices, contact states and contact times.
    """
    torch = _torch()
    with torch.no_grad():
        # Steps have different lengths, so fold dz into the derivatives.
        steps = [
            item.step._replace(
                dz=1.0,
                derivative0=item.step.dz * item.step.derivative0,
                derivative1=item.step.dz * item.step.derivative1,
                time_derivative0=item.step.dz * item.step.time_derivative0,
                time_derivative1=item.step.dz * item.step.time_derivative1,
            )
            for item in pending
        ]
        step = _Step(*(
            torch.cat(values) if getattr(values[0], "ndim", 0) else values[0]
            for values in zip(*steps)
        ))
        best = torch.full_like(step.time0, float("inf"))
        best_index = torch.full_like(best, -1, dtype=torch.int64)
        for index in sorted({index for item in pending for index in item.brackets}):
            pieces = []
            for item in pending:
                empty = torch.zeros_like(item.step.time0)
                pieces.append(item.brackets.get(index, (empty.to(torch.bool), empty, empty)))
            mask, low, high = (torch.cat(values) for values in zip(*pieces))
            _, root = _locate_hermite_crossing(volumes[index], *step, low, high, mask)
            earlier = root < best
            best = torch.where(earlier, root, best)
            best_index = torch.where(earlier, torch.full_like(best_index, index), best_index)
        state, time = step.at(best.clamp(0, 1))
        return torch.cat([item.source_rows for item in pending]), best_index, state, time


def _has_constant_acceleration(forces: Sequence[ForceComponent]) -> bool:
    """Whether every force opts in to the exact constant-acceleration path."""
    return all(type(force) in (Gravity, ConstantAcceleration) for force in forces)


def _constant_acceleration_vector(
    forces: Sequence[ForceComponent], reference: Any
) -> Optional[Any]:
    """Return the summed constant acceleration for a recognized force set.

    ``None`` means that at least one force has state/time dependence. Keep the
    recognition deliberately explicit: only ``Gravity`` and the explicit
    ``ConstantAcceleration`` component opt in to the analytic integrator.
    """
    if not _has_constant_acceleration(forces):
        return None
    torch = _torch()
    if not forces:
        return torch.zeros_like(reference[:, 3:6])
    return torch.stack(
        [force.acceleration(reference.new_zeros(reference.shape[0]), reference)
         for force in forces],
        dim=0,
    ).sum(dim=0)


def _constant_acceleration_at_time(
    state: Any, time: Any, elapsed: Any, acceleration: Any
) -> Tuple[Any, Any]:
    """Evaluate a constant-acceleration trajectory after physical time ``elapsed``."""
    torch = _torch()
    position = state[:, :3] + state[:, 3:6] * elapsed[:, None]
    position = position + 0.5 * acceleration * elapsed[:, None].square()
    velocity = state[:, 3:6] + acceleration * elapsed[:, None]
    return torch.cat((position, velocity), dim=1), time + elapsed


def _constant_acceleration_step(
    state: Any, time: Any, dz: Any, acceleration: Any
) -> Tuple[Any, Any, Any]:
    """Advance to ``z + dz`` under constant acceleration in physical time.

    The positive solution of ``dz = vz*t + az*t**2/2`` is written in a form
    that remains stable as ``az`` approaches zero. The time-based evaluator is
    also shared with collision handling to evaluate exact contact states.

    Returns the state, the time and a mask of the rows that reach the plane.
    Rows that stop or turn back before it hold no meaningful state.
    """
    torch = _torch()
    vz0, az = state[:, 5], acceleration[:, 2]
    discriminant = vz0.square() + 2 * az * dz
    positive = torch.isfinite(discriminant) & (discriminant > 0)
    root = torch.sqrt(torch.where(positive, discriminant, torch.ones_like(discriminant)))
    denominator = vz0 + root
    safe_denominator = torch.where(
        denominator != 0, denominator, torch.ones_like(denominator)
    )
    elapsed = 2 * dz / safe_denominator
    vz1 = vz0 + az * elapsed
    valid = (
        positive & torch.isfinite(elapsed) & (elapsed >= 0) & torch.isfinite(vz1) & (vz1 > 0)
    )
    return (*_constant_acceleration_at_time(state, time, elapsed, acceleration), valid)


def _exact_step(state, time, dz, forces, acceleration, return_derivatives):
    """Constant-acceleration step. Returns the step and the mask of valid rows."""
    *end, valid = _constant_acceleration_step(state, time, dz, acceleration)
    step = _Step(state, time, *end, dz)
    if return_derivatives:
        d0, t0 = _derivative(state, time, forces)
        d1, t1 = _derivative(*end, forces)
        step = _Step(*step[:5], d0, d1, t0, t1)
    return step, valid


def _hermite_state(
    state0: Any,
    state1: Any,
    time0: Any,
    time1: Any,
    dz: Any,
    derivative0: Any,
    derivative1: Any,
    time_derivative0: Any,
    time_derivative1: Any,
    fraction: Any,
):
    """Evaluate cubic Hermite dense output at scalar or per-particle fractions."""
    torch = _torch()
    s = fraction if isinstance(fraction, torch.Tensor) else state0.new_tensor(fraction)
    if s.ndim == 0:
        s_state = s
    else:
        s_state = s[:, None]
    s2, s3 = s_state * s_state, s_state * s_state * s_state
    h00, h10 = 2 * s3 - 3 * s2 + 1, s3 - 2 * s2 + s_state
    h01, h11 = -2 * s3 + 3 * s2, s3 - s2
    state = (
        h00 * state0
        + h10 * dz * derivative0
        + h01 * state1
        + h11 * dz * derivative1
    )
    if s.ndim:
        h00_time, h10_time = h00.squeeze(-1), h10.squeeze(-1)
        h01_time, h11_time = h01.squeeze(-1), h11.squeeze(-1)
    else:
        h00_time, h10_time, h01_time, h11_time = h00, h10, h01, h11
    time = (
        h00_time * time0
        + h10_time * dz * time_derivative0
        + h01_time * time1
        + h11_time * dz * time_derivative1
    )
    return state, time


def _limited(fraction: Any):
    """Limit rounding errors to the step, with the gradient of the crossing."""
    return fraction + (fraction.clamp(0, 1) - fraction).detach()


def _tilted_aperture_crossing(
    aperture: Any, step: _Step, *, acceleration: Any = None, collision_substeps: int = 8
):
    """Find a tilted aperture plane crossing and evaluate its state.

    A particle on the plane counts as downstream of it, and consecutive steps
    share their endpoint state, so every passage belongs to exactly one step.
    Constant-acceleration trajectories use the quadratic plane equation in
    elapsed time. Other intervals root-find the propagation Hermite dense
    output, probing enough brackets to catch a crossing with same-sign ends.
    """
    torch = _torch()
    distance = aperture.plane_signed_distance
    start_distance = distance(step.state0)
    end_distance = distance(step.state1)
    changed = (start_distance >= 0) != (end_distance >= 0)
    if acceleration is not None:
        duration = step.time1 - step.time0
        midpoint, _ = _constant_acceleration_at_time(
            step.state0, step.time0, duration / 2, acceleration
        )
        a = 2 * (end_distance + start_distance - 2 * distance(midpoint))
        b = end_distance - start_distance - a
        c = start_distance
        safe_a = torch.where(a != 0, a, torch.ones_like(a))
        vertex = -b / (2 * safe_a)
        vertex_distance = (a * vertex + b) * vertex + c
        # Same side at both ends, but the turning point lies across the plane
        twice = (
            ~changed & (a != 0) & (vertex > 0) & (vertex < 1)
            & ((vertex_distance >= 0) != (start_distance >= 0))
        )
        crossed = changed | twice
        # Stable quadratic roots; the first stays accurate as a goes to zero.
        discriminant = b * b - 4 * a * c
        positive = discriminant > 0
        root = torch.where(
            positive,
            torch.sqrt(torch.where(positive, discriminant, torch.ones_like(discriminant))),
            torch.zeros_like(discriminant),
        )
        q = -(b + torch.where(b >= 0, root, -root)) / 2
        first = torch.where(
            q != 0, c / torch.where(q != 0, q, torch.ones_like(q)), torch.zeros_like(q)
        )
        second = torch.where(a != 0, q / safe_a, first)

        def outside(value):
            return (value - value.clamp(0, 1)).abs().detach()

        single = torch.where(outside(first) <= outside(second), first, second)
        fraction = torch.where(changed, single, torch.minimum(first, second))
        fraction = torch.where(crossed, _limited(fraction), torch.zeros_like(fraction))
        crossed_state, crossed_time = _constant_acceleration_at_time(
            step.state0, step.time0, duration * fraction, acceleration
        )
        return crossed, fraction, crossed_state, crossed_time

    # The four cubic Bezier control values give a cheap conservative range;
    # most distant intervals can skip all probes and bisection.
    with torch.no_grad():
        slope0 = distance(step.state0 + step.derivative0) - start_distance
        slope1 = distance(step.state1 + step.derivative1) - end_distance
        controls = torch.stack((
            start_distance,
            start_distance + step.dz * slope0 / 3,
            end_distance - step.dz * slope1 / 3,
            end_distance,
        ))
        possible = (controls.amin(dim=0) <= 0) & (controls.amax(dim=0) >= 0)
        found = torch.zeros_like(changed)
        if not bool(torch.any(possible).item()):
            return found, torch.zeros_like(step.time0), step.state0, step.time0
        low, high = torch.zeros_like(step.time0), torch.ones_like(step.time0)
        subdivisions = max(8, int(collision_substeps))
        previous_side = start_side = start_distance >= 0
        low_side = start_side
        for probe in range(1, subdivisions + 1):
            side = (
                end_distance if probe == subdivisions
                else distance(step.at(probe / subdivisions)[0])
            ) >= 0
            crossing = (side != previous_side) & ~found
            low = torch.where(crossing, torch.full_like(low, (probe - 1) / subdivisions), low)
            high = torch.where(crossing, torch.full_like(high, probe / subdivisions), high)
            low_side = torch.where(crossing, previous_side, low_side)
            found = found | crossing
            previous_side = side
        for _ in range(32):
            middle = (low + high) / 2
            same_side = (distance(step.at(middle)[0]) >= 0) == low_side
            low = torch.where(found & same_side, middle, low)
            high = torch.where(found & ~same_side, middle, high)
        fraction = torch.where(found, (low + high) / 2, torch.zeros_like(low))
    # A few implicit Newton corrections restore gradients through the root
    # location while retaining the robust bracket selected above.
    probe_delta = 1e-4
    for _ in range(3):
        value = distance(step.at(fraction)[0])
        above = (fraction.detach() + probe_delta).clamp(0, 1)
        below = (fraction.detach() - probe_delta).clamp(0, 1)
        slope = (distance(step.at(above)[0]) - distance(step.at(below)[0])) / (above - below)
        safe_slope = torch.where(
            slope.abs() > torch.finfo(slope.dtype).eps, slope, torch.ones_like(slope)
        )
        fraction = torch.where(found, _limited(fraction - value / safe_slope), fraction)
    crossed_state, crossed_time = step.at(fraction)
    return found, fraction, crossed_state, crossed_time


def _locate_hermite_crossing(
    volume: Any,
    state0: Any,
    time0: Any,
    state1: Any,
    time1: Any,
    dz: Any,
    derivative0: Any,
    derivative1: Any,
    time_derivative0: Any,
    time_derivative1: Any,
    fraction0: Any,
    fraction1: Any,
    crossed: Any,
):
    """Bisect a sampled clear-to-collision bracket on a Hermite step."""
    torch = _torch()
    rows = torch.nonzero(crossed, as_tuple=False).flatten()
    root_fraction = torch.full_like(time0, float("inf"))
    if rows.numel() == 0:
        return crossed, root_fraction
    selected_state0 = state0[rows]
    selected_state1 = state1[rows]
    selected_time0 = time0[rows]
    selected_time1 = time1[rows]
    selected_derivative0 = derivative0[rows]
    selected_derivative1 = derivative1[rows]
    selected_time_derivative0 = time_derivative0[rows]
    selected_time_derivative1 = time_derivative1[rows]
    low = (
        fraction0[rows]
        if isinstance(fraction0, torch.Tensor)
        else torch.full_like(time0[rows], fraction0)
    )
    high = (
        fraction1[rows]
        if isinstance(fraction1, torch.Tensor)
        else torch.full_like(time1[rows], fraction1)
    )
    for _ in range(32):
        middle = (low + high) / 2
        middle_state, _ = _hermite_state(
            selected_state0,
            selected_state1,
            selected_time0,
            selected_time1,
            dz,
            selected_derivative0,
            selected_derivative1,
            selected_time_derivative0,
            selected_time_derivative1,
            middle,
        )
        middle_margin = volume.signed_margin(middle_state)
        on_clear_side = middle_margin >= 0
        low = torch.where(on_clear_side, middle, low)
        high = torch.where(~on_clear_side, middle, high)
    root_fraction[rows] = (low + high) / 2
    return crossed, root_fraction


class _Run:
    """Validated inputs and the interval schedule shared by both propagators."""

    def __init__(
        self, initial_state, z_stop, *, t_start, particle_ids, steps_per_m, step_schedule,
        integrator, components, forces, apertures, volumes, z_save,
        collision_detection, collision_substeps, rtol, atol,
    ):
        torch = _torch()
        if not isinstance(initial_state, torch.Tensor):
            raise TypeError("initial_state must be a torch.Tensor")
        if initial_state.ndim != 2 or initial_state.shape[1] != 6:
            raise ValueError("initial_state must have shape [N, 6]")
        if not initial_state.is_floating_point():
            raise TypeError("initial_state must use a floating-point dtype")
        if isinstance(steps_per_m, bool) or not isinstance(steps_per_m, numbers.Real):
            raise TypeError("steps_per_m must be a positive finite number")
        if not math.isfinite(float(steps_per_m)) or steps_per_m <= 0:
            raise ValueError("steps_per_m must be a positive finite number")
        if integrator not in ("rk4", "rk45", "dop853"):
            raise ValueError("integrator must be 'rk4', 'rk45', or 'dop853'")
        if collision_detection not in ("events", "nodes"):
            raise ValueError("collision_detection must be 'events' or 'nodes'")
        if isinstance(collision_substeps, bool) or not isinstance(
            collision_substeps, numbers.Integral
        ):
            raise TypeError("collision_substeps must be an integer")
        if collision_substeps < 1:
            raise ValueError("collision_substeps must be at least 1")
        if rtol is not None:
            if integrator == "rk4":
                raise ValueError("adaptive steps (rtol) need integrator 'rk45' or 'dop853'")
            if step_schedule is not None:
                raise ValueError("step_schedule cannot be combined with adaptive steps (rtol)")
            if not (math.isfinite(rtol) and math.isfinite(atol) and rtol >= 0 and atol > 0):
                raise ValueError("rtol must be nonnegative and atol positive")
        self.integrator, self.steps_per_m = integrator, float(steps_per_m)
        self.collision_detection, self.collision_substeps = collision_detection, collision_substeps
        self.rtol, self.atol = rtol, atol

        components = tuple(components)
        if components:
            from .assembly import compile_components

            extra = compile_components(components)
        else:
            extra = ((), (), ())
        forces = tuple(forces) + tuple(extra[0])
        self.apertures = tuple(apertures) + tuple(extra[1])
        self.volumes = tuple(volumes) + tuple(extra[2])

        _check_geometry(self.apertures, self.volumes, forces)

        n = initial_state.shape[0]
        self.stop = _parameter(z_stop, initial_state)
        if self.stop.ndim != 0:
            raise ValueError("z_stop must be a scalar")
        if not torch.isfinite(self.stop).item():
            raise ValueError("z_stop must be finite")
        z_start, vz = initial_state[:, 2], initial_state[:, 5]
        if not torch.all(torch.isfinite(vz) & (vz > 0)).item():
            raise ValueError("all initial longitudinal velocities vz must be finite and positive")
        if not torch.all(torch.isfinite(initial_state)).item():
            raise ValueError("initial_state must be finite")
        if torch.any(z_start >= self.stop).item():
            raise ValueError("z_stop must be greater than every initial z")
        # A common source plane keeps one step schedule for the batch
        if n and not torch.all(z_start == z_start[0]).item():
            raise ValueError("all particles must start on the same z plane")

        if t_start is None:
            self.time = initial_state.new_zeros(n)
        else:
            self.time = _parameter(t_start, initial_state)
            if self.time.ndim == 0:
                self.time = self.time.expand(n)
            if self.time.shape != (n,):
                raise ValueError("t_start must be scalar or have shape [N]")
        if particle_ids is None:
            particle_ids = torch.arange(n, device=initial_state.device, dtype=torch.int64)
        self.particle_ids = torch.as_tensor(particle_ids, device=initial_state.device)
        if self.particle_ids.shape != (n,):
            raise ValueError("particle_ids must have shape [N]")

        dtype = initial_state.dtype

        def plane_key(value: Any) -> float:
            return _z_key(value, dtype)

        self.start_key = plane_key(z_start[0]) if n else 0.0
        stop_key = plane_key(self.stop)
        self.current_z = initial_state[0, 2] if n else initial_state.new_zeros(())
        save_planes = [] if z_save is None else list(z_save)

        # Forces and volumes with their (start, stop) keys along the beam
        self.global_forces = tuple(
            force for force in forces if not isinstance(force, (Segment, LensFrameSegment))
        )
        self.bounded_forces = []
        fixed_planes, tilted_planes = list(save_planes), []
        for force in forces:
            if isinstance(force, Segment):
                keys = (plane_key(force.start), plane_key(force.stop))
                if keys[1] <= keys[0]:
                    raise ValueError("each force segment must have stop greater than start")
                fixed_planes += [force.start, force.stop]
                self.bounded_forces.append((keys, force.force))
            elif isinstance(force, LensFrameSegment):
                bounds = force.lab_z_bounds()
                tilted_planes.append(bounds)
                self.bounded_forces.append((tuple(map(plane_key, bounds)), force))
        self.volume_keys = []
        for volume in self.volumes:
            tilted = hasattr(volume, "lab_z_bounds")
            bounds = volume.lab_z_bounds() if tilted else (volume.start, volume.stop)
            keys = tuple(map(plane_key, bounds))
            if keys[1] <= keys[0]:
                raise ValueError("each volume must have stop greater than start")
            if tilted:
                tilted_planes.append(bounds)
            else:
                fixed_planes += bounds
            if getattr(volume, "unbounded_z", False):
                keys = (-math.inf, math.inf)
            self.volume_keys.append(keys)
        self.axial_apertures, self.tilted_apertures = [], []
        for index, aperture in enumerate(self.apertures):
            if hasattr(aperture, "plane_signed_distance"):
                self.tilted_apertures.append((index, aperture))
                bounds = getattr(aperture, "lab_z_bounds", None)
                if bounds is not None:
                    low, high = map(plane_key, bounds())
                    # Beyond the range, particles would pass it unchecked
                    if low < self.start_key - 1e-6 or high > stop_key + 1e-6:
                        raise ValueError(
                            f"the opening of a tilted aperture spans z = {low:.6g} to "
                            f"{high:.6g} m, outside the propagation range"
                        )
            else:
                self.axial_apertures.append((index, plane_key(aperture.z), aperture))
                fixed_planes.append(aperture.z)
        if any(not self.start_key <= plane_key(plane) <= stop_key for plane in fixed_planes):
            raise ValueError(
                "output, aperture, force, and volume planes must lie in the propagation range"
            )
        # The bounds of tilted elements are conservative, so only an element
        # that is outside altogether is an error.
        for low, high in tilted_planes:
            if plane_key(high) < self.start_key or plane_key(low) > stop_key:
                raise ValueError("a lens or tilted volume lies outside the propagation range")

        # Detached keys determine the fixed schedule order. The actual tensor
        # values still determine each interval length and retain gradients.
        scheduled = [(plane_key(plane), plane) for plane in fixed_planes]
        scheduled += [
            (plane_key(plane), plane) for bounds in tilted_planes for plane in bounds
            if self.start_key < plane_key(plane) < stop_key
        ]
        scheduled.append((stop_key, self.stop))
        groups: Dict[float, list] = {}
        for key, plane in scheduled:
            groups.setdefault(key, []).append(plane)
        self.knots = sorted(groups.items())
        self.output_keys = {plane_key(plane) for plane in save_planes} | {stop_key}
        self.fixed_steps = _validate_step_schedule(step_schedule, self.knots, self.start_key)
        self.reference = initial_state

    def volumes_at(self, key: float):
        """Volumes that can hold a point of the plane ``z = key``."""
        return [
            (index, volume)
            for index, (volume, (low, high)) in enumerate(zip(self.volumes, self.volume_keys))
            if low <= key <= high
        ]

    def apertures_at(self, key: float):
        return [(index, item) for index, plane, item in self.axial_apertures if plane == key]

    def intervals(self):
        """Yield each interval between consecutive planes in order."""
        targets = [(key, planes) for key, planes in self.knots if key > self.start_key]
        for number, (key, planes) in enumerate(targets):
            yield _Interval(
                self, key, planes, None if self.fixed_steps is None else self.fixed_steps[number]
            )
            self.current_z = _mean_plane(planes, self.reference)

    def report(
        self, intervals: Sequence[IntegrationInterval], backend: str = "torch"
    ) -> IntegrationReport:
        return IntegrationReport(
            self.steps_per_m, self.integrator, self.collision_detection, tuple(intervals), backend
        )


def _z_key(value: Any, dtype: Any = None) -> float:
    """Detached plane position, rounded to ``dtype`` like the particles' positions."""
    if hasattr(value, "detach"):
        if value.ndim != 0:
            raise ValueError("z planes must be scalar")
        value = value.detach().cpu()
    torch = _torch()
    if dtype not in (None, torch.float64):
        value = torch.as_tensor(value, dtype=dtype)
    return float(value)


def _mean_plane(planes: Sequence[Any], reference: Any):
    return sum(_parameter(plane, reference) for plane in planes) / len(planes)


class _Interval:
    """Active elements and the step plan between two consecutive planes."""

    def __init__(self, run: _Run, key: float, planes: Sequence[Any], frozen_steps: Optional[int]):
        self.run, self.key, self.frozen_steps = run, key, frozen_steps
        self.start, self.target = run.current_z, _mean_plane(planes, run.reference)
        self.start_key = _z_key(self.start)
        self.length = key - self.start_key
        middle = (key + self.start_key) / 2
        self.forces = run.global_forces + tuple(
            force for (low, high), force in run.bounded_forces if low <= middle < high
        )
        self.volumes = [
            (index, volume)
            for index, (volume, (low, high)) in enumerate(zip(run.volumes, run.volume_keys))
            if low <= middle < high
        ]
        self.constant = _has_constant_acceleration(self.forces)
        events = run.collision_detection == "events"
        self.analytic_events = (
            self.constant and events and bool(self.volumes)
            and all(_has_builtin_wall(volume) for _, volume in self.volumes)
        )
        self.probe_events = events and bool(self.volumes) and not self.analytic_events
        self.dense = self.probe_events or (bool(run.tilted_apertures) and not self.constant)
        self.scheduled_steps = frozen_steps or _steps_for_interval(self.length, run.steps_per_m)
        self.steps = 0

    def step_sizes(self, single: bool):
        """Yield ``(dz, last)`` for the fixed steps of the interval."""
        count = 1 if single else self.scheduled_steps
        dz = (self.target - self.start) / count
        for number in range(count):
            self.steps += 1
            yield dz, number == count - 1

    @property
    def single_step(self) -> bool:
        """Whether one exact step crosses the interval in hard propagation."""
        return self.constant and (not self.volumes or self.analytic_events)

    def adaptive(self) -> bool:
        return self.run.rtol is not None and not self.constant

    def report(self) -> IntegrationInterval:
        run = self.run
        if self.constant:
            method = "exact"
            reason = (
                "constant acceleration propagated analytically" if self.forces
                else "force-free drift propagated analytically"
            )
        else:
            method = f"{run.integrator} (adaptive)" if self.adaptive() else run.integrator
            reason = "active force requires numerical integration"
        if not self.volumes:
            collision_method = "none"
        elif self.analytic_events:
            collision_method = "analytic_constant_acceleration"
        elif self.probe_events:
            collision_method = "hermite_probes"
        else:
            collision_method = "integration_nodes"
        if run.tilted_apertures:
            plane_method = (
                "analytic_plane_intersection" if self.constant else "hermite_plane_intersection"
            )
            collision_method = (
                plane_method if collision_method == "none"
                else collision_method + "+" + plane_method
            )
        return IntegrationInterval(
            z_start=self.start_key,
            z_stop=self.key,
            method=method,
            reason=reason,
            active_forces=tuple(type(force).__name__ for force in self.forces),
            steps=self.steps,
            dz=self.length / self.steps,
            collision_method=collision_method,
            scheduled_steps=self.steps if self.frozen_steps is None else self.frozen_steps,
        )

    def skipped_report(self) -> IntegrationInterval:
        return IntegrationInterval(
            z_start=self.start_key,
            z_stop=self.key,
            method="skipped",
            reason="no live particles at interval entry",
            active_forces=(),
            steps=0,
            dz=None,
            collision_method="none",
            scheduled_steps=self.scheduled_steps,
        )


def _at_plane(state: Any, z: Any):
    """Set the longitudinal coordinate exactly to a configured plane."""
    return _torch().cat((state[:, :2], z.expand(state.shape[0], 1), state[:, 3:]), dim=1)


def _interval_steps(interval: _Interval, single: bool, advance: Any):
    """Yield the accepted steps of an interval, the last one ending on its plane.

    ``advance(dz, control)`` returns a step, or ``None`` if ``control`` rejected it.
    """
    if not interval.adaptive():
        for dz, last in interval.step_sizes(single):
            step = advance(dz, None)
            yield step._replace(state1=_at_plane(step.state1, interval.target)) if last else step
        return
    run = interval.run
    control = _StepSize(
        interval.length, 1.0 / run.steps_per_m, run.rtol, run.atol,
        4 if run.integrator == "rk45" else 7,
    )
    z, last = interval.start, False
    while not last:
        remaining = _z_key(interval.target - z)
        # Stretch the final step a little rather than leave a sliver behind
        last = control.h >= remaining * (1 - 1e-9)
        if last:
            control.h = remaining
        dz = interval.target - z if last else run.reference.new_tensor(control.h)
        control.trials += 1
        if control.trials > 100_000:
            raise RuntimeError("adaptive integration needed more than 100000 steps")
        step = advance(dz, control)
        if step is None:
            last = False
            continue
        interval.steps += 1
        z = z + dz
        yield step._replace(state1=_at_plane(step.state1, interval.target)) if last else step


def _check_backend(backend: str) -> None:
    if backend not in ("auto", "torch", "rust"):
        raise ValueError("backend must be 'auto', 'torch', or 'rust'")


def _try_compiled(backend: str, initial_state: Any, call: Any) -> Any:
    """Result of the compiled backend, or ``None`` if PyTorch has to be used."""
    if backend == "torch" or (backend == "auto" and initial_state.device.type != "cpu"):
        return None
    from . import _rust_backend

    try:
        return call(_rust_backend)
    except _rust_backend.Unsupported as reason:
        if backend == "rust":
            raise NotImplementedError(
                f"backend='rust' does not support {reason}; use backend='torch'"
            ) from None
    return None


def propagate_z(
    initial_state: Any,
    z_stop: Any,
    *,
    t_start: Optional[Any] = None,
    particle_ids: Optional[Any] = None,
    steps_per_m: float = 128.0,
    step_schedule: Optional[Sequence[int]] = None,
    integrator: str = "rk4",
    components: Iterable[Any] = (),
    forces: Iterable[ForceComponent] = (),
    apertures: Iterable[Aperture] = (),
    volumes: Iterable[Any] = (),
    z_save: Optional[Iterable[float]] = None,
    smooth_width: float = 1e-4,
    record_path: bool = False,
    collision_detection: str = "events",
    collision_substeps: int = 8,
    rtol: Optional[float] = None,
    atol: float = 1e-9,
    backend: str = "auto",
) -> SimulationResult:
    """Propagate a batch between longitudinal planes.

    Args:
        initial_state: Floating tensor shaped ``[N, 6]`` as ``[x,y,z,vx,vy,vz]``.
        z_stop: Final plane in metres. Must be greater than every start z.
        t_start: Scalar or ``[N]`` source time in seconds (defaults to zero).
        particle_ids: Optional stable integer identifiers, shaped ``[N]``.
        steps_per_m: Target numerical step density per metre in intervals
            requiring numerical integration. Each interval gets
            ``ceil(length * steps_per_m)`` steps. Recognized constant
            acceleration (including explicit ``Gravity`` forces) is exact.
        step_schedule: Optional fixed per-interval integer schedule, usually
            copied from ``previous_result.integration_report.step_schedule``.
            It freezes the ceil-based counts while tensor-valued boundaries
            move. Passing the report's ``FrozenStepSchedule`` also checks that
            each boundary remains within its original ordering cell; a bare
            integer sequence can only be checked for length and positivity.
        integrator: ``"rk4"``, ``"rk45"``, or ``"dop853"`` fixed-step
            integration in field regions. ``rk45`` and ``dop853`` can also
            choose their own step size; see ``rtol``.
        components: User-facing assembled components. Their compiled forces,
            apertures, and volumes are appended to the corresponding explicit
            low-level arguments. Accepts assemblies, lenses, geometry,
            forces and :class:`~centrex_trajectories.beamline_elements.Beamline`.
        forces: Iterable of :class:`ForceComponent` instances. Only explicitly
            supplied forces act; gravity is not added implicitly.
        apertures: Thin aperture planes. Particles remain in the batch after a
            collision; acceptance is reported by hard and smooth weights.
        volumes: Finite-length collision geometry such as ``Bore`` or
            ``PlateElectrodes``. With recognized constant acceleration and
            ``events`` detection, these built-in geometries use analytic
            trajectory collision checks. Custom geometries use Hermite probes.
        z_save: Additional output planes, strictly within the propagation range.
        smooth_width: Positive signed-distance scale in metres for smooth masks.
        record_path: If true, also return each internal integration step in the
            sampled arrays. Otherwise arrays contain the start, requested
            ``z_save`` planes, and stop only.
        collision_detection: ``"events"`` uses exact collision checks for
            supported built-in volumes under constant acceleration and samples
            other steps at ``collision_substeps`` Hermite fractions;
            ``"nodes"`` preserves integration-node-only volume checks.
        collision_substeps: Positive number of interior collision intervals
            per numerical step in event mode. The ends of tilted bores and
            the edges of plates are probed in addition. A negative-margin excursion wholly between
            probes can still be missed.
        rtol: Relative tolerance of adaptive steps for ``rk45`` and ``dop853``.
            One step size is shared by the batch and set by its least accurate
            particle. ``None`` (default) uses fixed steps of ``steps_per_m``;
            otherwise ``steps_per_m`` only sets the first trial step.
        atol: Absolute tolerance of adaptive steps: position in metres, and
            transverse displacement per metre of flight for velocities.
        backend: ``"rust"`` is compiled code that runs on all processor cores
            in double precision, whatever the device of the input. It has the
            built-in forces, apertures and volumes with first derivatives in
            reverse mode (``backward`` and ``torch.autograd.grad``), and raises
            an error for anything else. ``"torch"`` supports everything.
            ``"auto"`` (default) uses the compiled code for input on the CPU
            where it can, and PyTorch otherwise. ``create_graph=True`` needs
            ``"torch"``. ``integration_report.backend`` names the one used.

    Returns:
        :class:`SimulationResult`, with exact states at all requested planes.

    Notes:
        The number/order of z intervals is discrete, but scalar tensor values
        for ``z_stop``, ``z_save``, segment boundaries, and aperture plane
        coordinates remain connected through interval lengths. Force
        parameters, source state, aperture or volume geometry, and transverse
        centers can
        also be tensors and remain differentiable. All input particles must have
        positive ``vz`` and are propagated, including those rejected by an
        aperture; use ``hard_survival`` for hard predictions and
        ``smooth_survival`` inside a gradient-based objective. If a force
        makes ``vz`` of a particle nonpositive or its state nonfinite, that
        particle counts as lost with weight zero, continues in a straight
        line, and is marked in ``diverged``; a ``RuntimeWarning`` gives the
        number of particles that were not already lost at a wall.
        With PyTorch, reverse-mode autograd retains intermediate tensors until
        backward; use smaller particle batches or accumulate objective gradients
        in chunks when memory is limited. The compiled code repeats the
        propagation during backward instead and needs little memory.
    """
    torch = _torch()
    if not 0 < smooth_width < float("inf"):
        raise ValueError("smooth_width must be positive and finite")
    _check_backend(backend)
    run = _Run(
        initial_state, z_stop, t_start=t_start, particle_ids=particle_ids,
        steps_per_m=steps_per_m, step_schedule=step_schedule, integrator=integrator,
        components=components, forces=forces, apertures=apertures, volumes=volumes,
        z_save=z_save, collision_detection=collision_detection,
        collision_substeps=collision_substeps, rtol=rtol, atol=atol,
    )
    result = _try_compiled(backend, initial_state, lambda compiled: compiled.propagate_smooth(
        run, smooth_width, record_path, lambda count: _warn_diverged(count, 7)
    ))
    if result is not None:
        return result
    n = initial_state.shape[0]
    state, time = initial_state, run.time
    hard = torch.ones(n, dtype=torch.bool, device=initial_state.device)
    smooth = initial_state.new_ones(n)
    diverged, diverged_count = None, 0
    minimum_margins = [initial_state.new_full((n,), float("inf")) for _ in run.volumes]

    def include_margin(index: int, margin: Any) -> None:
        minimum_margins[index] = torch.minimum(minimum_margins[index], margin)

    def apply_aperture(aperture: Any, state_at_plane: Any, crossed: Any = None) -> None:
        nonlocal hard, smooth
        accepted = aperture.hard_acceptance(state_at_plane)
        weight = aperture.smooth_acceptance(state_at_plane, smooth_width)
        if crossed is not None:
            accepted = ~crossed | accepted
            weight = torch.where(crossed, weight, torch.ones_like(weight))
        hard, smooth = hard & accepted, smooth * weight

    def check_plane(key: float) -> None:
        for index, volume in run.volumes_at(key):
            include_margin(index, _probe_margin(volume, state))
        for _, aperture in run.apertures_at(key):
            apply_aperture(aperture, state)

    def current_survival():
        sample_hard, sample_smooth = hard, smooth
        for margins in minimum_margins:
            sample_hard = sample_hard & (margins >= 0)
            sample_smooth = sample_smooth * torch.sigmoid(margins / smooth_width)
        if diverged is not None:
            sample_hard = sample_hard & ~diverged
            sample_smooth = torch.where(diverged, torch.zeros_like(sample_smooth), sample_smooth)
        return sample_hard, sample_smooth

    check_plane(run.start_key)
    on_source_plane = []
    for _, aperture in run.tilted_apertures:
        on_plane = aperture.plane_signed_distance(state).abs() <= 1e-12
        apply_aperture(aperture, state, on_plane)
        on_source_plane.append(on_plane)
    states, times, planes, survival = [state], [time], [run.current_z], [current_survival()]

    def note_diverged(mask: Any) -> None:
        nonlocal diverged, diverged_count
        if mask is not None and mask is not diverged:
            # Particles that were already lost need no warning
            diverged_count += int((mask & current_survival()[0]).sum().item())
            diverged = mask

    def exact_step(dz: Any):
        nonlocal acceleration
        while True:
            step, valid = _exact_step(
                state, time, dz, interval.forces, acceleration, interval.dense
            )
            if bool(valid.all().item()):
                return step
            # Continue in a straight line, like any diverged particle
            note_diverged(~valid if diverged is None else diverged | ~valid)
            acceleration = without_diverged(acceleration)

    def without_diverged(vector: Any):
        if vector is None or diverged is None:
            return vector
        return torch.where(diverged[:, None], torch.zeros_like(vector), vector)

    def advance(dz: Any, control: Optional[_StepSize]):
        if interval.constant:
            if acceleration is None:
                return _force_free_step(state, time, dz, interval.dense)
            return exact_step(dz)
        relevant = None
        if control is not None:
            # Lost particles do not set the step size, unless they still have a
            # noticeable weight in a smooth objective.
            alive, weight = current_survival()
            relevant = alive | (weight.detach() > 1e-2)
        step, now_diverged = _guarded_step(
            state, time, dz, interval.forces, run.integrator, diverged,
            return_derivatives=interval.dense, control=control, controlled_rows=relevant,
            start=carried,
        )
        note_diverged(now_diverged)
        return step

    reports = []
    for interval in run.intervals():
        carried = None
        # Plane crossings and analytic volumes under constant acceleration use
        # the vector; a plain drift does not need it.
        acceleration = without_diverged(
            _constant_acceleration_vector(interval.forces, state)
            if interval.constant and (interval.forces or interval.volumes) else None
        )
        single = (
            interval.constant and not record_path
            and (not interval.volumes or interval.analytic_events)
        )
        for step in _interval_steps(interval, single, advance):
            state, time = step.state1, step.time1
            carried = None if step.derivative1 is None else (step.derivative1, step.time_derivative1)
            for number, (_, aperture) in enumerate(run.tilted_apertures):
                crossed, _, crossing_state, _ = _tilted_aperture_crossing(
                    aperture, step,
                    acceleration=(
                        None if not interval.constant
                        else torch.zeros_like(state[:, 3:6]) if acceleration is None
                        else acceleration
                    ),
                    collision_substeps=collision_substeps,
                )
                # The aperture was already applied to particles starting on it
                crossed = crossed & ~on_source_plane[number]
                on_source_plane[number] = torch.zeros_like(crossed)
                apply_aperture(aperture, crossing_state, crossed)
            if interval.analytic_events:
                elapsed = time - step.time0
                for index, volume in interval.volumes:
                    include_margin(index, minimum_margin_constant_acceleration(
                        volume, step.state0, elapsed, acceleration
                    ))
                    hit, _ = first_hit_constant_acceleration(
                        volume, step.state0, step.time0, elapsed, acceleration
                    )
                    hard = hard & ~hit
            elif interval.probe_events:
                margins = _minimum_probe_margins(
                    [volume for _, volume in interval.volumes], step, collision_substeps
                )
                for (index, _), margin in zip(interval.volumes, margins):
                    include_margin(index, margin)
            else:
                for index, volume in interval.volumes:
                    include_margin(index, _probe_margin(volume, state))
            if record_path:
                states.append(state)
                times.append(time)
                planes.append(state[0, 2] if n else interval.target)
                survival.append(current_survival())
        reports.append(interval.report())
        check_plane(interval.key)
        if record_path:
            # The last step ends on this plane; include its aperture and volumes
            survival[-1] = current_survival()
        elif interval.key in run.output_keys:
            states.append(state)
            times.append(time)
            planes.append(state[0, 2] if n else interval.target)
            survival.append(current_survival())

    hard, smooth = current_survival()
    if diverged is None:
        diverged = torch.zeros_like(hard)
    else:
        _warn_diverged(diverged_count)
    return SimulationResult(
        final_state=state,
        final_time=time,
        particle_ids=run.particle_ids,
        hard_survival=hard,
        smooth_survival=smooth,
        sampled_z=torch.stack(planes),
        sampled_states=torch.stack(states, dim=0),
        sampled_times=torch.stack(times, dim=0),
        sampled_hard_survival=torch.stack([item[0] for item in survival], dim=0),
        sampled_smooth_survival=torch.stack([item[1] for item in survival], dim=0),
        integration_report=run.report(reports),
        diverged=diverged,
    )


def propagate_z_hard(
    initial_state: Any,
    z_stop: Any,
    *,
    t_start: Optional[Any] = None,
    particle_ids: Optional[Any] = None,
    steps_per_m: float = 128.0,
    step_schedule: Optional[Sequence[int]] = None,
    integrator: str = "rk4",
    components: Iterable[Any] = (),
    forces: Iterable[ForceComponent] = (),
    apertures: Iterable[Aperture] = (),
    volumes: Iterable[Any] = (),
    z_save: Optional[Iterable[float]] = None,
    collision_detection: str = "events",
    collision_substeps: int = 8,
    rtol: Optional[float] = None,
    atol: float = 1e-9,
    backend: str = "auto",
) -> HardSimulationResult:
    """Propagate particles and remove them immediately after hard collisions.

    Explicit recognized constant accelerations, including ``Gravity``, use
    exact propagation; state- or time-dependent forces use the selected
    ``integrator`` (``rk4``, ``rk45``, or ``dop853``). In ``events``
    mode, ``Bore`` and ``PlateElectrodes`` use exact first-hit checks during
    constant-acceleration intervals. Other geometries use Hermite probes
    within each numerical step and localize clear-to-collision crossings on
    that interpolant. Oblique aperture planes are intersected analytically for
    constant acceleration and localized on Hermite dense output otherwise.
    Their planes are checked throughout propagation: ``lab_z_bounds()`` bounds
    the clear disk, while rays outside that disk still cross the plane and
    must be evaluated for rejection.
    The ``nodes`` mode preserves integration-node-only volume
    checks. A negative excursion wholly between probes can still be missed for
    geometries handled by probes; increase ``steps_per_m`` or
    ``collision_substeps`` to refine detection. Requested observations are
    ragged tuples containing only particles still alive after collision checks
    at that plane.

    Survival decisions are discrete and have no gradient. Tensor indexing
    preserves gradients through states and forces for the surviving particles,
    but this is not a smooth-survival objective API. Use :func:`propagate_z`
    when survival masks need smooth gradients.

    Rejection kinds are 0 (survivor), 1 (aperture), 2 (volume), and 3 (the
    force made ``vz`` nonpositive or the state nonfinite; a ``RuntimeWarning``
    gives their number). The rejection index refers to the corresponding input
    sequence; simultaneous collisions are attributed to the first checked
    geometry. ``result.rejection_counts()`` lists losses by element name.

    ``rtol`` and ``atol`` select adaptive steps as in :func:`propagate_z`.

    ``backend`` selects the implementation. ``"rust"`` is compiled code that runs
    on all processor cores in double precision, whatever the device of the
    input. It has the built-in forces, apertures and volumes, but no gradients,
    and raises an error for anything else. ``"torch"`` supports everything.
    ``"auto"`` (default) uses the compiled code for input on the CPU where it
    can, and PyTorch otherwise. ``integration_report.backend`` names the one
    used. ``torch.set_num_threads`` also limits the compiled code if it asks for
    less than half of the processors; ``RAYON_NUM_THREADS`` sets its threads directly.

    ``steps_per_m`` sets numerical resolution independently of the total
    beamline length. Both result types include an ``integration_report`` that
    records each executed interval and its exact or numerical method.
    """
    torch = _torch()
    _check_backend(backend)
    run = _Run(
        initial_state, z_stop, t_start=t_start, particle_ids=particle_ids,
        steps_per_m=steps_per_m, step_schedule=step_schedule, integrator=integrator,
        components=components, forces=forces, apertures=apertures, volumes=volumes,
        z_save=z_save, collision_detection=collision_detection,
        collision_substeps=collision_substeps, rtol=rtol, atol=atol,
    )
    result = _try_compiled(backend, initial_state, lambda compiled: compiled.propagate(
        run, lambda count: _warn_diverged(count, 7)
    ))
    if result is not None:
        return result
    n = initial_state.shape[0]
    device = initial_state.device
    state, time, particle_ids = initial_state, run.time, run.particle_ids
    source_ids = particle_ids
    source_rows = torch.arange(n, device=device, dtype=torch.int64)
    hard_survival = torch.ones(n, dtype=torch.bool, device=device)
    rejection_kind = torch.zeros(n, dtype=torch.int8, device=device)
    rejection_index = torch.full((n,), -1, dtype=torch.int64, device=device)
    rejection_time = initial_state.new_full((n,), float("nan"))
    rejection_state = initial_state.new_full((n, 6), float("nan"))
    pending_hits: List[_VolumeHits] = []
    carried = acceleration = None

    def record(rows: Any, kind: Any, index: Any, at_state: Any, at_time: Any) -> None:
        hard_survival[rows] = False
        rejection_kind[rows] = kind
        rejection_index[rows] = index
        rejection_time[rows] = at_time.detach()
        rejection_state[rows] = at_state.detach()

    def resolve_pending() -> None:
        if pending_hits:
            rows, index, at_state, at_time = _resolve_volume_hits(pending_hits, run.volumes)
            record(rows, 2, index, at_state, at_time)
            pending_hits.clear()

    def keep_rows(keep: Any) -> None:
        nonlocal state, time, particle_ids, source_rows, carried, acceleration
        if acceleration is not None:
            acceleration = acceleration[keep]
        if carried is not None:
            carried = (carried[0][keep], carried[1][keep])
        state, time = state[keep], time[keep]
        particle_ids, source_rows = particle_ids[keep], source_rows[keep]

    def reject(
        lost: Any, kind: Any, index: Any, at_state: Any = None, at_time: Any = None,
        also: Any = None,
    ) -> bool:
        """Record and remove the rows in ``lost``; return whether there were any.

        Rows in ``also`` are removed too, but recorded elsewhere.
        """
        if lost.shape != (state.shape[0],):
            raise ValueError("collision acceptance must return shape [N_active]")
        some = bool(lost.any().item())
        if some:
            record(
                source_rows[lost],
                kind[lost] if isinstance(kind, torch.Tensor) else kind,
                index[lost] if isinstance(index, torch.Tensor) else index,
                (state if at_state is None else at_state)[lost],
                (time if at_time is None else at_time)[lost],
            )
        if some or also is not None:
            keep_rows(~lost if also is None else ~(lost | also))
        return some

    def check_plane(key: float) -> None:
        for index, volume in run.volumes_at(key):
            reject(_probe_margin(volume, state) < 0, 2, index)
        for index, aperture in run.apertures_at(key):
            reject(~aperture.hard_acceptance(state), 1, index)

    check_plane(run.start_key)
    for index, aperture in run.tilted_apertures:
        on_plane = aperture.plane_signed_distance(state).abs() <= 1e-12
        reject(on_plane & ~aperture.hard_acceptance(state), 1, index)
    samples = [(run.current_z, state, time, particle_ids, source_rows)]

    def advance(dz: Any, control: Optional[_StepSize]):
        if interval.constant:
            if acceleration is None:
                return _force_free_step(state, time, dz, interval.dense)
            step, valid = _exact_step(
                state, time, dz, interval.forces, acceleration, interval.dense
            )
            return step.rows(valid) if reject(~valid, 3, -1) else step
        step, bad = _guarded_step(
            state, time, dz, forces_now, run.integrator, None,
            return_derivatives=interval.dense, control=control, start=carried,
        )
        if step is not None and bad is not None:
            reject(bad, 3, -1)
            step = step.rows(~bad)
        return step

    def check_step(step: _Step) -> None:
        """Remove every particle stopped within the step by its first contact."""
        first_time = torch.full_like(time, float("inf"))
        first_state = state
        kinds = torch.zeros_like(source_rows, dtype=torch.int8)
        indices = torch.full_like(source_rows, -1)

        def offer(lost: Any, kind: int, index: Any, at_state: Any, at_time: Any) -> None:
            nonlocal first_time, first_state, kinds, indices
            earlier = lost & (at_time < first_time)
            first_time = torch.where(earlier, at_time.detach(), first_time)
            first_state = torch.where(earlier[:, None], at_state.detach(), first_state)
            kinds = torch.where(earlier, torch.full_like(kinds, kind), kinds)
            indices = torch.where(earlier, torch.as_tensor(index, device=device), indices)

        for index, aperture in run.tilted_apertures:
            crossed, _, at_state, at_time = _tilted_aperture_crossing(
                aperture, step, acceleration=acceleration, collision_substeps=collision_substeps
            )
            offer(crossed & ~aperture.hard_acceptance(at_state), 1, index, at_state, at_time)
        if interval.analytic_events:
            for index, volume in interval.volumes:
                hit, tau = first_hit_constant_acceleration(
                    volume, step.state0, step.time0, time - step.time0, acceleration
                )
                at_state, at_time = _constant_acceleration_at_time(
                    step.state0, step.time0, torch.where(hit, tau, torch.zeros_like(tau)),
                    acceleration,
                )
                offer(hit, 2, index, at_state, at_time)
        elif interval.probe_events:
            hit, found = _find_volume_hits(
                interval.volumes, step, source_rows, collision_substeps
            )
            if found is not None and bool((hit & (kinds > 0)).any().item()):
                # Both kinds of contact in one step: compare their times now
                _, index, at_state, at_time = _resolve_volume_hits([found], run.volumes)
                rows = torch.nonzero(hit).flatten()
                offer(
                    hit, 2, indices.index_copy(0, rows, index),
                    state.detach().index_copy(0, rows, at_state),
                    time.detach().index_copy(0, rows, at_time),
                )
            elif found is not None:
                # Contact points are located later, many steps at a time
                pending_hits.append(found)
                reject(kinds > 0, kinds, indices, first_state, first_time, also=hit)
                if sum(len(item.source_rows) for item in pending_hits) > 262_144:
                    resolve_pending()
                return
        else:
            for index, volume in interval.volumes:
                offer(_probe_margin(volume, state) < 0, 2, index, state, time)
        if run.tilted_apertures or interval.volumes:
            reject(kinds > 0, kinds, indices, first_state, first_time)

    pruned_forces = {
        id(force): _PrunedForce(force, initial_state, lambda: source_rows)
        for force in (*run.global_forces, *(force for _, force in run.bounded_forces))
    }

    reports = []
    for interval in run.intervals():
        carried = None
        if state.shape[0] == 0:
            reports.append(interval.skipped_report())
            if interval.key in run.output_keys:
                samples.append((interval.target, state, time, particle_ids, source_rows))
            continue
        acceleration = (
            _constant_acceleration_vector(interval.forces, state)
            if interval.constant and (
                interval.forces or interval.volumes or run.tilted_apertures
            ) else None
        )
        forces_now = tuple(pruned_forces[id(force)] for force in interval.forces)
        for step in _interval_steps(interval, interval.single_step, advance):
            state, time = step.state1, step.time1
            carried = None if step.derivative1 is None else (step.derivative1, step.time_derivative1)
            check_step(step)
            if state.shape[0] == 0:
                break
        reports.append(interval.report())
        check_plane(interval.key)
        if interval.key in run.output_keys:
            samples.append((interval.target, state, time, particle_ids, source_rows))

    resolve_pending()
    _warn_diverged(int((rejection_kind == 3).sum().item()))
    return HardSimulationResult(
        final_state=state,
        final_time=time,
        particle_ids=particle_ids,
        source_particle_ids=source_ids,
        hard_survival=hard_survival,
        rejection_kind=rejection_kind,
        rejection_index=rejection_index,
        rejection_z=rejection_state[:, 2].clone(),
        rejection_time=rejection_time,
        rejection_state=rejection_state,
        final_source_indices=source_rows,
        sampled_z=torch.stack([item[0] for item in samples]),
        sampled_states=tuple(item[1] for item in samples),
        sampled_times=tuple(item[2] for item in samples),
        sampled_particle_ids=tuple(item[3] for item in samples),
        sampled_source_indices=tuple(item[4] for item in samples),
        integration_report=run.report(reports),
        aperture_names=_geometry_names(run.apertures),
        volume_names=_geometry_names(run.volumes),
    )


# Alias describing the operation for callers who prefer the original naming.
propagate_z_pruned = propagate_z_hard
