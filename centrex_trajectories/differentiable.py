"""Optional PyTorch backend for differentiable particle propagation.

This module deliberately does not import PyTorch at module import time.  Install
PyTorch separately, then import this module and call :func:`propagate_z`.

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
from pathlib import Path
import pickle
from typing import Any, Iterable, Optional, Sequence, Tuple

from .analytic_collisions import (
    first_hit_constant_acceleration,
    minimum_margin_constant_acceleration,
)
from .volume_geometry import Bore, PlateElectrodes, TiltedBore
from .lens_frame_force import LensFrameSegment

__all__ = [
    "ForceComponent",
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
    "LensFrameSegment",
    "SimulationResult",
    "HardSimulationResult",
    "propagate_z",
    "propagate_z_hard",
    "propagate_z_pruned",
]


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise ImportError(
            "The differentiable backend requires PyTorch. Install torch separately."
        ) from exc
    return torch


def _parameter(value: Any, reference: Any):
    """Convert constants while preserving gradients for tensor parameters."""
    torch = _torch()
    if isinstance(value, torch.Tensor):
        return value.to(device=reference.device, dtype=reference.dtype)
    return torch.as_tensor(value, device=reference.device, dtype=reference.dtype)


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
class Gravity(ForceComponent):
    """Constant acceleration, defaulting to terrestrial gravity along ``-y``."""

    acceleration_vector: Sequence[Any] = (0.0, -9.80665, 0.0)

    def acceleration(self, time: Any, state: Any) -> Any:
        torch = _torch()
        return torch.stack(
            [_parameter(v, state) for v in self.acceleration_vector]
        ).expand(state.shape[0], 3)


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


class StarkQuadrupole(ForceComponent):
    """Tensor-native quadrupole Stark force using a potential polynomial.

    The polynomial follows ``V(E) = sum(c[i] * E**i)`` with electric field in
    V/m and potential energy in joules, matching the packaged TlF Stark data.
    ``voltage``, bore radius, mass, transverse center, and x-axis ``tilt`` may
    be tensors. Passing explicit coefficients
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
    ):
        torch = _torch()
        bore_radius_check = float(bore_radius.detach().cpu()) if isinstance(bore_radius, torch.Tensor) else float(bore_radius)
        mass_check = float(mass.detach().cpu()) if isinstance(mass, torch.Tensor) else float(mass)
        if bore_radius_check <= 0 or mass_check <= 0:
            raise ValueError("bore_radius and mass must be positive")
        self.voltage = voltage
        self.bore_radius = bore_radius
        self.mass = mass
        self.center = center
        self.tilt = tilt
        if stark_coefficients is None:
            data_path = Path(__file__).resolve().parent / "saved_data" / "stark_poly.pkl"
            with data_path.open("rb") as f:
                stark_coefficients = pickle.load(f).tolist()
        self.stark_coefficients = tuple(stark_coefficients)
        if len(self.stark_coefficients) < 2:
            raise ValueError("stark_coefficients must define a nonconstant polynomial")

    def acceleration(self, time: Any, state: Any) -> Any:
        torch = _torch()
        cx, cy = (_parameter(v, state) for v in self.center)
        tilt = _parameter(self.tilt, state)
        c, s = torch.cos(tilt), torch.sin(tilt)
        dx, dy = state[:, 0] - cx, state[:, 1] - cy
        # Match ElectrostaticQuadrupoleLens: translate in x/y and rotate
        # coordinates about the x-axis, coupling lab y and z.
        xr, yr = dx, dy * c - state[:, 2] * s
        radius = torch.linalg.vector_norm(torch.stack((xr, yr), dim=1), dim=1)
        bore_radius = _parameter(self.bore_radius, state)
        mass = _parameter(self.mass, state)
        field_gradient = 2 * _parameter(self.voltage, state) / bore_radius**2
        electric_field = field_gradient * radius
        derivative_coefficients = tuple(
            i * self.stark_coefficients[i] for i in range(1, len(self.stark_coefficients))
        )
        d_energy_d_field = _parameter(derivative_coefficients[-1], state).expand_as(electric_field)
        for coefficient in reversed(derivative_coefficients[:-1]):
            d_energy_d_field = d_energy_d_field * electric_field + _parameter(coefficient, state)
        # Unit radial vector is zero at the axis, where the ideal radial model
        # has no preferred direction.
        safe_radius = torch.where(radius > 0, radius, torch.ones_like(radius))
        scale = -d_energy_d_field * field_gradient / (mass * safe_radius)
        axr, ayr = scale * xr, scale * yr
        # Inverse x-axis rotation maps the lens-frame force to the lab frame.
        ax, ay, az = axr, ayr * c, -ayr * s
        return torch.stack((ax, ay, az), dim=1)


class PolynomialElectrostaticLens(ForceComponent):
    """Tensor equivalent of ``ElectrostaticLensPolynomial``.

    ``potential_xy_coefficients[i, j]`` is the coefficient of ``x**i*y**j``
    in the unit-voltage ``Polynomial2D``. The legacy force evaluates the
    measured/fitted transverse polynomial, an optional axial potential profile,
    and a polynomial Stark energy. The voltage, center, tilt, and polynomial
    coefficients may be tensors for autograd. ``potential_z`` and
    ``potential_z_derivative`` are optional tensor-native callables receiving
    lens-frame z; by default the axial profile is constant.

    ``force_model="fast"`` reproduces the production transverse-only
    approximation. ``"full"`` retains the older approximation that includes
    an axial field but omits the axial profile's second derivative and uses
    the historical field-gradient convention. ``"full_potential"`` derives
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
        self.potential_z = potential_z or (lambda z: torch.ones_like(z))
        self.potential_z_derivative = potential_z_derivative or (lambda z: torch.zeros_like(z))
        self.potential_z_second_derivative = potential_z_second_derivative or (
            lambda z: torch.zeros_like(z)
        )
        if stark_coefficients is None:
            data_path = Path(__file__).resolve().parent / "saved_data" / "stark_poly.pkl"
            with data_path.open("rb") as f:
                stark_coefficients = pickle.load(f).tolist()
        self.stark_coefficients = tuple(stark_coefficients)
        if len(self.stark_coefficients) < 2:
            raise ValueError("stark_coefficients must define a nonconstant polynomial")

    @classmethod
    def from_legacy(
        cls,
        lens: Any,
        *,
        mass: Any = None,
        potential_z: Optional[Any] = None,
        potential_z_derivative: Optional[Any] = None,
        potential_z_second_derivative: Optional[Any] = None,
        pivot_z: Any = 0.0,
        legacy_force: str = "fast",
        force_model: Optional[str] = None,
    ) -> "PolynomialElectrostaticLens":
        """Map an ``ElectrostaticLensPolynomial`` and its particle mass.

        Legacy axial-profile callables are passed through after checking that
        they accept a torch tensor. NumPy-only callables require tensor-native
        replacements via ``potential_z`` and, for full-force mode,
        ``potential_z_derivative``. ``full_potential`` also requires
        ``potential_z_second_derivative`` for a custom axial profile.
        """
        torch = _torch()
        if force_model is not None and legacy_force != "fast" and legacy_force != force_model:
            raise ValueError("force_model and legacy_force specify different force models")
        selected_force_model = force_model if force_model is not None else legacy_force
        if selected_force_model == "full" and potential_z is not None and potential_z_derivative is None:
            raise ValueError("overriding potential_z in full mode also requires potential_z_derivative")
        if selected_force_model == "full_potential" and potential_z is not None and potential_z_derivative is None:
            raise ValueError("overriding potential_z in full_potential mode also requires potential_z_derivative")
        if mass is None:
            particle = getattr(lens, "particle", None)
            if particle is None:
                raise ValueError("mass is required when the legacy lens has no particle")
            mass = particle.mass
        profile = potential_z if potential_z is not None else lens.potential_z
        profile_derivative = (
            potential_z_derivative
            if potential_z_derivative is not None
            else lens.potential_z_derivative
        )
        profile_second_derivative = (
            potential_z_second_derivative
            if potential_z_second_derivative is not None
            else getattr(profile, "second_derivative", None)
        )
        # The legacy constructor creates these two nested functions only when
        # no axial profile/derivative was supplied. Identify that known
        # constant default without changing the legacy API module.
        default_prefix = "ElectrostaticLensPolynomial.__init__.<locals>."
        legacy_module = "centrex_trajectories.beamline_objects"
        is_constant_default = (
            getattr(profile, "__module__", None) == legacy_module
            and getattr(profile, "__qualname__", None) == default_prefix + "_potential_z"
        )
        derivative_is_default = (
            getattr(profile_derivative, "__module__", None) == legacy_module
            and getattr(profile_derivative, "__qualname__", None)
            == default_prefix + "_potential_z_derivative"
        )
        if selected_force_model == "full_potential":
            if is_constant_default and not derivative_is_default:
                raise ValueError(
                    "full_potential conversion cannot pair the default constant "
                    "profile with a custom first derivative"
                )
            if not is_constant_default and (
                profile_derivative is None
                or derivative_is_default
                or profile_second_derivative is None
            ):
                raise ValueError(
                    "full_potential conversion requires tensor-native first and "
                    "second derivatives for the resolved axial profile"
                )
        try:
            probe = torch.zeros((), dtype=torch.float64)
            torch.as_tensor(profile(probe))
            if selected_force_model in ("full", "full_potential") and profile_derivative is not None:
                torch.as_tensor(profile_derivative(probe))
            if selected_force_model == "full_potential" and profile_second_derivative is not None:
                torch.as_tensor(profile_second_derivative(probe))
        except Exception as exc:
            raise ValueError(
                "legacy axial profile is not torch-compatible; pass tensor-native "
                "potential_z and derivative callables"
            ) from exc
        stark_coefficients = lens._stark_potential.coef.tolist()
        return cls(
            lens.V,
            lens._potential_xy_at_unit_voltage.coeffs,
            mass,
            center=(lens.x0, lens.y0),
            tilt=lens.tilt,
            pivot_z=pivot_z,
            stark_coefficients=stark_coefficients,
            potential_z=(None if is_constant_default and potential_z is None else profile),
            potential_z_derivative=profile_derivative,
            potential_z_second_derivative=(
                potential_z_second_derivative
                if potential_z_second_derivative is not None
                else getattr(profile, "second_derivative", None)
            ),
            legacy_force=legacy_force,
            force_model=force_model,
        )

    @staticmethod
    def _poly2d_bundle(coefficients: Any, x: Any, y: Any):
        """Evaluate a polynomial and its first/second derivatives together.

        Building each monomial basis once and contracting all six polynomial
        forms in one tensor operation avoids hundreds of small eager-torch
        operations per force call. Coefficient transforms stay in the graph,
        so coefficient tensors retain their gradients.
        """
        torch = _torch()
        coeff = _parameter(coefficients, x)
        nx, ny = coeff.shape
        # Explicit powers avoid torch.vander's cumprod autograd workspace, which
        # can be versioned across repeated force evaluations in an RK graph.
        px = torch.stack([x.pow(i) for i in range(nx)], dim=1)
        py = torch.stack([y.pow(j) for j in range(ny)], dim=1)
        if nx > 1:
            x_orders = torch.arange(1, nx, dtype=x.dtype, device=x.device)
            dpx = torch.nn.functional.pad(px[:, :-1] * x_orders, (1, 0))
        else:
            dpx = torch.zeros_like(px)
        if nx > 2:
            x_orders2 = torch.arange(2, nx, dtype=x.dtype, device=x.device)
            ddpx = torch.nn.functional.pad(px[:, :-2] * (x_orders2 * (x_orders2 - 1)), (2, 0))
        else:
            ddpx = torch.zeros_like(px)
        if ny > 1:
            y_orders = torch.arange(1, ny, dtype=y.dtype, device=y.device)
            dpy = torch.nn.functional.pad(py[:, :-1] * y_orders, (1, 0))
        else:
            dpy = torch.zeros_like(py)
        if ny > 2:
            y_orders2 = torch.arange(2, ny, dtype=y.dtype, device=y.device)
            ddpy = torch.nn.functional.pad(py[:, :-2] * (y_orders2 * (y_orders2 - 1)), (2, 0))
        else:
            ddpy = torch.zeros_like(py)

        basis_x = torch.stack((px, dpx, px, ddpx, dpx, px), dim=0)
        basis_y = torch.stack((py, py, dpy, py, dpy, ddpy), dim=0)
        # Output order: potential, d/dx, d/dy, d²/dx², d²/dxdy, d²/dy².
        return torch.einsum(
            "kni,ij,knj->kn", basis_x, coeff, basis_y
        )

    @staticmethod
    def _field_magnitude_and_inverse(field_squared: Any):
        """Preserve the field norm while keeping its zero-field adjoint finite."""
        torch = _torch()
        nonzero = field_squared > 0
        safe_squared = torch.where(nonzero, field_squared, torch.ones_like(field_squared))
        magnitude = torch.where(
            nonzero, torch.sqrt(safe_squared), torch.zeros_like(field_squared)
        )
        resolved = magnitude > 1e-15
        safe_magnitude = torch.where(resolved, magnitude, torch.ones_like(magnitude))
        inverse = torch.where(
            resolved, safe_magnitude.reciprocal(), torch.zeros_like(magnitude)
        )
        return magnitude, inverse

    def acceleration(self, time: Any, state: Any) -> Any:
        torch = _torch()
        cx, cy = (_parameter(v, state) for v in self.center)
        tilt = _parameter(self.tilt, state)
        c, s = torch.cos(tilt), torch.sin(tilt)
        x = state[:, 0] - cx
        y0 = state[:, 1] - cy
        z_from_pivot = state[:, 2] - _parameter(self.pivot_z, state)
        y, z = y0 * c - z_from_pivot * s, y0 * s + z_from_pivot * c
        coeff = _parameter(self.potential_xy_coefficients, state) * _parameter(self.voltage, state)
        polynomial_values = self._poly2d_bundle(coeff, x, y)
        pz = _parameter(self.potential_z(z), state)
        ex, ey = pz * polynomial_values[1], pz * polynomial_values[2]
        exx, exy = pz * polynomial_values[3], pz * polynomial_values[4]
        eyx, eyy = pz * polynomial_values[4], pz * polynomial_values[5]

        if self.legacy_force == "fast":
            # Production legacy propagation uses force_fast_scalar[_tilt]:
            # it evaluates only the transverse field and ignores pz' and Ez.
            emag, inv_emag = self._field_magnitude_and_inverse(
                ex.square() + ey.square()
            )
            dmag_dx = (ex * exx + ey * eyx) * inv_emag
            dmag_dy = (ex * exy + ey * eyy) * inv_emag
            dmag_dz = torch.zeros_like(emag)
        elif self.legacy_force == "full":
            potential = polynomial_values[0]
            pz_prime = _parameter(self.potential_z_derivative(z), state)
            ez = -potential * pz_prime
            safe_pz = torch.where(pz.abs() > 1e-15, pz, torch.ones_like(pz))
            ezx = torch.where(pz.abs() > 1e-15, pz_prime * ex / safe_pz, torch.zeros_like(ex))
            ezy = torch.where(pz.abs() > 1e-15, pz_prime * ey / safe_pz, torch.zeros_like(ey))
            emag, inv_emag = self._field_magnitude_and_inverse(
                ex.square() + ey.square() + ez.square()
            )
            dmag_dx = (ex * exx + ey * eyx + ez * ezx) * inv_emag
            dmag_dy = (ex * exy + ey * eyy + ez * ezy) * inv_emag
            safe_pz = torch.where(pz.abs() > 1e-15, pz, torch.ones_like(pz))
            ex_poly = torch.where(pz.abs() > 1e-15, ex / safe_pz, torch.zeros_like(ex))
            ey_poly = torch.where(pz.abs() > 1e-15, ey / safe_pz, torch.zeros_like(ey))
            dmag_dz = (ex * pz_prime * ex_poly + ey * pz_prime * ey_poly) * inv_emag
        else:
            # For Phi = P(x,y) Z(z), the physical electric field is -grad(Phi).
            # Its common minus sign cancels in E dot dE/dq, so computing the
            # magnitude derivatives from grad(Phi) is numerically equivalent.
            potential = polynomial_values[0]
            pz_prime = _parameter(self.potential_z_derivative(z), state)
            pz_second = _parameter(self.potential_z_second_derivative(z), state)
            px, py = polynomial_values[1], polynomial_values[2]
            pxx, pxy, pyy = polynomial_values[3], polynomial_values[4], polynomial_values[5]
            gx, gy, gz = pz * px, pz * py, potential * pz_prime
            emag, inv_emag = self._field_magnitude_and_inverse(
                gx.square() + gy.square() + gz.square()
            )
            dmag_dx = (gx * (pz * pxx) + gy * (pz * pxy) + gz * (px * pz_prime)) * inv_emag
            dmag_dy = (gx * (pz * pxy) + gy * (pz * pyy) + gz * (py * pz_prime)) * inv_emag
            dmag_dz = (
                gx * (px * pz_prime)
                + gy * (py * pz_prime)
                + gz * (potential * pz_second)
            ) * inv_emag

        derivative_coefficients = tuple(i * self.stark_coefficients[i] for i in range(1, len(self.stark_coefficients)))
        d_energy_d_field = _parameter(derivative_coefficients[-1], state).expand_as(emag)
        for value in reversed(derivative_coefficients[:-1]):
            d_energy_d_field = d_energy_d_field * emag + _parameter(value, state)
        fx, fy, fz = -d_energy_d_field * dmag_dx, -d_energy_d_field * dmag_dy, -d_energy_d_field * dmag_dz
        ax = fx
        ay, az = fy * c + fz * s, -fy * s + fz * c
        mass = _parameter(self.mass, state)
        return torch.stack((ax / mass, ay / mass, az / mass), dim=1)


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

    def _richards(self, z: Any, center: Any, rate: Any):
        torch = _torch()
        reference = z
        c = _parameter(center, reference)
        q, b, nu = (_parameter(value, reference) for value in (self.Q, rate, self.nu))
        exponential = torch.exp(-b * (z - c))
        base = 1 + q * exponential
        return base.pow(-1 / nu)

    def __call__(self, z: Any):
        torch = _torch()
        c1 = _parameter(self.c1, z)
        c2 = _parameter(self.c2, z)
        y0, dy = (_parameter(value, z) for value in (self.y0, self.dy))
        rising = self._richards(z, c1, self.B)
        falling = self._richards(z, c2, -_parameter(self.B, z))
        return y0 + dy * (rising + falling - 1)

    def derivative(self, z: Any):
        torch = _torch()

        def richards_derivative(center: Any, rate: Any):
            c = _parameter(center, z)
            b = _parameter(rate, z)
            q, nu = _parameter(self.Q, z), _parameter(self.nu, z)
            exponential = torch.exp(-b * (z - c))
            base = 1 + q * exponential
            return (b * q / nu) * exponential * base.pow(-1 / nu - 1)

        return _parameter(self.dy, z) * (
            richards_derivative(self.c1, self.B)
            + richards_derivative(self.c2, -_parameter(self.B, z))
        )

    def second_derivative(self, z: Any):
        torch = _torch()

        def richards_second_derivative(center: Any, rate: Any):
            c = _parameter(center, z)
            b = _parameter(rate, z)
            q, nu = _parameter(self.Q, z), _parameter(self.nu, z)
            u = q * torch.exp(-b * (z - c))
            base = 1 + u
            return (b.square() / nu) * u * base.pow(-1 / nu - 2) * (u / nu - 1)

        return _parameter(self.dy, z) * (
            richards_second_derivative(self.c1, self.B)
            + richards_second_derivative(self.c2, -_parameter(self.B, z))
        )


@dataclass
class MagneticHexapole(ForceComponent):
    """Effective linear transverse acceleration for an ideal hexapole.

    The signed ``gradient`` parameter is an effective acceleration gradient
    (s⁻²), incorporating the particle's magnetic response and field strength.
    This avoids imposing a particular species or magnetic-state convention.
    The idealized field is transverse and has no fringe or longitudinal term.
    ``from_geometry`` maps the legacy ideal geometry and particle response to
    this gradient, including the legacy segmented-magnet aperture factor. The
    model still assumes a fixed magnetic moment aligned with the local field.
    """

    gradient: Any
    center: Sequence[Any] = (0.0, 0.0)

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
    ) -> "MagneticHexapole":
        """Build the effective gradient from legacy hexapole parameters.

        ``Rin``, ``Rout``, magnetic moment, and mass can be tensors. ``M`` and
        ``n`` are discrete geometry choices and cannot be optimized by autograd.
        The magnet field scale uses the legacy implementation's ``B0=1 T``.
        """
        torch = _torch()
        values = (Rin, Rout, magnetic_moment, mass)
        refs = [value for value in values if isinstance(value, torch.Tensor)]
        reference = refs[0] if refs else torch.tensor(0.0, dtype=torch.float64)
        rin, rout, mu, particle_mass = (_parameter(value, reference) for value in values)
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
            bar = torch.sin(torch.pi / m_segments) / (2 * torch.pi / m_segments) * torch.log(rout / rin)
        else:
            raise ValueError("n must be at least 1")
        gradient = -2 * bar * mu / (rin**2 * particle_mass)
        return cls(gradient=gradient, center=center)

    @classmethod
    def from_legacy(cls, lens: Any, center: Optional[Sequence[Any]] = None) -> "MagneticHexapole":
        """Map an existing ``MagnetostaticHexapoleLens`` instance."""
        particle = lens.particle
        if center is None:
            center = (0.0, 0.0)
        return cls.from_geometry(
            lens.Rin,
            lens.Rout,
            lens.M,
            particle.magnetic_moment,
            particle.mass,
            n=lens.n,
            center=center,
        )

    def acceleration(self, time: Any, state: Any) -> Any:
        torch = _torch()
        cx, cy = (_parameter(v, state) for v in self.center)
        gradient = _parameter(self.gradient, state)
        ax = gradient * (state[:, 0] - cx)
        ay = gradient * (state[:, 1] - cy)
        return torch.stack((ax, ay, torch.zeros_like(ax)), dim=1)


class Aperture:
    """A thin aperture plane with differentiable soft and hard acceptance."""

    def __init__(self, z: float):
        # Keep tensor-valued plane locations intact for autograd. Sorting uses
        # detached scalar keys only; integration retains the original tensor.
        self.z = z

    def signed_margin(self, state: Any) -> Any:
        raise NotImplementedError

    def hard_acceptance(self, state: Any) -> Any:
        return self.signed_margin(state) >= 0

    def smooth_acceptance(self, state: Any, width: float) -> Any:
        return _torch().sigmoid(self.signed_margin(state) / width)


@dataclass
class Segment:
    """A force active between two longitudinal planes (half-open interval)."""

    start: Any
    stop: Any
    force: ForceComponent


class CircularAperture(Aperture):
    """Circular clear aperture with tensor-valued radius and center allowed."""

    def __init__(
        self, z: float, radius: Any, center: Sequence[Any] = (0.0, 0.0)
    ):
        super().__init__(z)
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
    ):
        super().__init__(z)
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
    ):
        super().__init__(z)
        widths = (width_x, width_y, plate_width_x, plate_width_y)
        values = [float(v.detach().cpu()) if hasattr(v, "detach") else float(v) for v in widths]
        if min(values) <= 0 or values[2] <= values[0] or values[3] <= values[1]:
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


@dataclass
class HardSimulationResult:
    """Hard-pruned propagation results.

    Final arrays contain only particles that survived the whole beamline.
    ``source_particle_ids`` and ``hard_survival`` retain the original input
    order. Sample arrays are ragged tuples: each entry contains only particles
    still alive after collision checks at that plane. Rejection kind is 0 for
    survivors, 1 for an aperture, and 2 for a volume; rejection indices refer
    to the corresponding input ``apertures`` or ``volumes`` sequence.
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
    rejection_kind: Any  # [N_source] int: 0 alive, 1 aperture, 2 volume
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


def _derivative(state: Any, time: Any, forces: Sequence[ForceComponent]):
    torch = _torch()
    vz = state[:, 5]
    accelerations = [force.acceleration(time, state) for force in forces]
    if accelerations:
        acceleration = torch.stack(accelerations, dim=0).sum(dim=0)
    else:
        acceleration = torch.zeros_like(state[:, 3:6])
    return torch.cat((state[:, 3:5] / vz[:, None], torch.ones_like(vz[:, None]), acceleration / vz[:, None]), dim=1), 1.0 / vz


def _rk4_step(
    state: Any,
    time: Any,
    dz: Any,
    forces: Sequence[ForceComponent],
    *,
    return_derivatives: bool = False,
):
    torch = _torch()
    d1, t1 = _derivative(state, time, forces)
    state2 = state + (dz / 2) * d1
    d2, t2 = _derivative(state2, time + (dz / 2) * t1, forces)
    state3 = state + (dz / 2) * d2
    d3, t3 = _derivative(state3, time + (dz / 2) * t2, forces)
    state4 = state + dz * d3
    d4, t4 = _derivative(state4, time + dz * t3, forces)
    next_state = state + dz / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
    next_time = time + dz / 6 * (t1 + 2 * t2 + 2 * t3 + t4)
    valid_vz = torch.all(
        torch.isfinite(state[:, 5])
        & (state[:, 5] > 0)
        & torch.isfinite(state2[:, 5])
        & (state2[:, 5] > 0)
        & torch.isfinite(state3[:, 5])
        & (state3[:, 5] > 0)
        & torch.isfinite(state4[:, 5])
        & (state4[:, 5] > 0)
        & torch.isfinite(next_state[:, 5])
        & (next_state[:, 5] > 0)
    )
    # One async device assertion per full RK4 step (rather than one per stage)
    # preserves the forward-motion invariant without a host synchronization.
    if state.is_cuda and hasattr(torch, "_assert_async"):
        torch._assert_async(valid_vz, "vz must remain finite and positive during propagation")
    elif not bool(valid_vz.item()):
        raise ValueError("vz must remain finite and positive during propagation")
    if return_derivatives:
        # d1 is already the derivative at the left endpoint. One extra force
        # evaluation supplies the right endpoint derivative for dense output.
        d_end, t_end = _derivative(next_state, next_time, forces)
        return next_state, next_time, d1, d_end, t1, t_end
    return next_state, next_time


def _numerical_step(state, time, dz, forces, integrator, *, return_derivatives=False):
    """Advance one common z step with the selected differentiable tableau."""
    if integrator == "rk4":
        return _rk4_step(state, time, dz, forces, return_derivatives=return_derivatives)
    from .adaptive_integrators import dop853_step, rk45_step

    torch = _torch()

    def acceleration(t, s):
        return torch.stack([force.acceleration(t, s) for force in forces], dim=0).sum(dim=0)

    state7 = torch.cat((state, time[:, None]), dim=1)
    step = (rk45_step if integrator == "rk45" else dop853_step)(
        acceleration, state[0, 2], state7, dz
    )
    next_state, next_time = step.state_end[:, :6], step.state_end[:, 6]
    if return_derivatives:
        return (
            next_state, next_time, step.f_start[:, :6], step.f_end[:, :6],
            step.f_start[:, 6], step.f_end[:, 6],
        )
    return next_state, next_time


def _constant_acceleration_vector(
    forces: Sequence[ForceComponent], reference: Any
) -> Optional[Any]:
    """Return the summed constant acceleration for a recognized force set.

    ``None`` means that at least one force has state/time dependence. Keep the
    recognition deliberately explicit: a user-defined force is only eligible
    for the analytic integrator when it is represented by ``Gravity``.
    """
    if not all(type(force) is Gravity for force in forces):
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
) -> Tuple[Any, Any]:
    """Advance to ``z + dz`` under constant acceleration in physical time.

    The positive solution of ``dz = vz*t + az*t**2/2`` is written in a form
    that remains stable as ``az`` approaches zero. The time-based evaluator is
    also shared with collision handling to evaluate exact contact states.
    """
    torch = _torch()
    vz0, az = state[:, 5], acceleration[:, 2]
    discriminant = vz0.square() + 2 * az * dz
    valid_discriminant = torch.isfinite(discriminant) & (discriminant >= 0)
    safe_discriminant = torch.clamp_min(discriminant, 0)
    root = torch.sqrt(safe_discriminant)
    denominator = vz0 + root
    safe_denominator = torch.where(
        denominator != 0, denominator, torch.ones_like(denominator)
    )
    elapsed = 2 * dz / safe_denominator
    vz1 = vz0 + az * elapsed
    valid = (
        valid_discriminant
        & torch.isfinite(elapsed)
        & (elapsed >= 0)
        & torch.isfinite(vz1)
        & (vz1 > 0)
    )
    if state.is_cuda and hasattr(torch, "_assert_async"):
        torch._assert_async(
            torch.all(valid),
            "vz must remain finite and positive during propagation",
        )
    elif not bool(torch.all(valid).item()):
        raise ValueError("vz must remain finite and positive during propagation")
    return _constant_acceleration_at_time(state, time, elapsed, acceleration)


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


def _locate_hermite_crossing(
    volume: Any,
    state0: Any,
    state1: Any,
    time0: Any,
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


def propagate_z(
    initial_state: Any,
    z_stop: Any,
    *,
    t_start: Optional[Any] = None,
    particle_ids: Optional[Any] = None,
    n_steps: int = 128,
    integrator: str = "rk4",
    forces: Iterable[ForceComponent] = (),
    apertures: Iterable[Aperture] = (),
    volumes: Iterable[Any] = (),
    z_save: Optional[Iterable[float]] = None,
    smooth_width: float = 1e-4,
    record_path: bool = False,
    collision_detection: str = "events",
    collision_substeps: int = 8,
) -> SimulationResult:
    """Propagate a batch between longitudinal planes.

    Args:
        initial_state: Floating tensor shaped ``[N, 6]`` as ``[x,y,z,vx,vy,vz]``.
        z_stop: Final plane in metres. Must be greater than every start z.
        t_start: Scalar or ``[N]`` source time in seconds (defaults to zero).
        particle_ids: Optional stable integer identifiers, shaped ``[N]``.
        n_steps: Target number of numerical steps across the full beamline when
            forces depend on state or time. Recognized constant acceleration
            (including explicit ``Gravity`` forces) is propagated exactly.
        integrator: ``"rk4"``, ``"rk45"``, or ``"dop853"`` fixed-step
            integration in field regions. The latter two use embedded
            tableaux; adaptive step control is available separately through
            :func:`centrex_trajectories.adaptive_integrators.integrate_adaptive_z`.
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
            per RK4 step in event mode. A negative-margin excursion wholly
            between probes can still be missed for arbitrary geometries.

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
        ``smooth_survival`` inside a gradient-based objective.
        Reverse-mode autograd retains intermediate RK4 tensors until backward;
        use smaller particle batches or accumulate objective gradients in chunks
        when memory is limited.
    """
    torch = _torch()
    if not isinstance(initial_state, torch.Tensor):
        raise TypeError("initial_state must be a torch.Tensor")
    if initial_state.ndim != 2 or initial_state.shape[1] != 6:
        raise ValueError("initial_state must have shape [N, 6]")
    if not initial_state.is_floating_point():
        raise TypeError("initial_state must use a floating-point dtype")
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")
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
    if smooth_width <= 0:
        raise ValueError("smooth_width must be positive")

    forces = tuple(forces)
    apertures = tuple(apertures)
    volumes = tuple(volumes)
    n = initial_state.shape[0]
    z_start = initial_state[:, 2]
    initial_vz = initial_state[:, 5]
    if not torch.all(torch.isfinite(initial_vz) & (initial_vz > 0)).item():
        raise ValueError("all initial longitudinal velocities vz must be finite and positive")
    if torch.any(z_start >= z_stop).item():
        raise ValueError("z_stop must be greater than every initial z")

    if t_start is None:
        time = initial_state.new_zeros(n)
    else:
        time = _parameter(t_start, initial_state)
        if time.ndim == 0:
            time = time.expand(n)
        if time.shape != (n,):
            raise ValueError("t_start must be scalar or have shape [N]")

    if particle_ids is None:
        particle_ids = torch.arange(n, device=initial_state.device, dtype=torch.int64)
    elif not isinstance(particle_ids, torch.Tensor):
        particle_ids = torch.as_tensor(particle_ids, device=initial_state.device)
    if particle_ids.shape != (n,):
        raise ValueError("particle_ids must have shape [N]")

    start_z_key = float(z_start.detach()[0].cpu()) if n else 0.0
    stop_tensor = _parameter(z_stop, initial_state)
    if stop_tensor.ndim != 0:
        raise ValueError("z_stop must be a scalar")
    stop_key = float(stop_tensor.detach().cpu())
    if z_save is None:
        save_planes = []
    else:
        save_planes = list(z_save)

    def z_key(value: Any) -> float:
        if isinstance(value, torch.Tensor):
            if value.ndim != 0:
                raise ValueError("z planes must be scalar")
            return float(value.detach().cpu())
        return float(value)

    segments = tuple(force for force in forces if isinstance(force, Segment))
    lens_segments = tuple(force for force in forces if isinstance(force, LensFrameSegment))
    global_forces = tuple(force for force in forces if not isinstance(force, (Segment, LensFrameSegment)))
    if any(z_key(segment.stop) <= z_key(segment.start) for segment in segments):
        raise ValueError("each force segment must have stop greater than start")
    lens_bounds = tuple(segment.lab_z_bounds() for segment in lens_segments)
    volume_bounds = tuple(
        volume.lab_z_bounds() if isinstance(volume, TiltedBore) else (volume.start, volume.stop)
        for volume in volumes
    )
    if any(z_key(bounds[1]) <= z_key(bounds[0]) for bounds in volume_bounds):
        raise ValueError("each volume must have stop greater than start")
    segment_boundaries = [plane for segment in segments for plane in (segment.start, segment.stop)]
    volume_boundaries = [plane for volume in volumes if not isinstance(volume, TiltedBore)
                         for plane in (volume.start, volume.stop)]
    configured_planes = save_planes + [aperture.z for aperture in apertures] + segment_boundaries + volume_boundaries
    for plane in configured_planes:
        key = z_key(plane)
        if key < start_z_key or key > stop_key:
            raise ValueError("output, aperture, force, and volume planes must lie in the propagation range")
    segment_boundaries += [plane for bounds in lens_bounds for plane in bounds
                           if start_z_key < z_key(plane) < stop_key]
    volume_boundaries += [plane for volume, bounds in zip(volumes, volume_bounds)
                          if isinstance(volume, TiltedBore) for plane in bounds
                          if start_z_key < z_key(plane) < stop_key]
    # Detached keys determine the fixed schedule order. The actual tensor
    # values below still determine each interval length and retain gradients.
    scheduled = [(z_key(a.z), a.z) for a in apertures]
    scheduled.extend((z_key(plane), plane) for plane in segment_boundaries)
    scheduled.extend((z_key(plane), plane) for plane in volume_boundaries)
    scheduled.extend((z_key(z), z) for z in save_planes)
    scheduled.append((stop_key, stop_tensor))
    knot_groups = {}
    for key, plane in scheduled:
        knot_groups.setdefault(key, []).append(plane)
    knots = sorted(knot_groups.items())
    output_plane_keys = {z_key(z) for z in save_planes} | {stop_key}

    state = initial_state
    hard = torch.ones(n, dtype=torch.bool, device=initial_state.device)
    smooth = initial_state.new_ones(n)
    volume_minimum_margins = [initial_state.new_full((n,), float("inf")) for _ in volumes]

    def check_volumes_at(state_at_plane: Any, plane_key: float) -> None:
        for index, volume in enumerate(volumes):
            bounds = volume_bounds[index]
            if isinstance(volume, TiltedBore) or z_key(bounds[0]) <= plane_key <= z_key(bounds[1]):
                margin = volume.signed_margin(state_at_plane)
                if margin.shape != (n,):
                    raise ValueError("volume signed_margin must return shape [N]")
                volume_minimum_margins[index] = torch.minimum(
                    volume_minimum_margins[index], margin
                )

    current_z = state[0, 2] if n else initial_state.new_zeros(())
    check_volumes_at(state, start_z_key)
    for aperture in apertures:
        if z_key(aperture.z) == start_z_key:
            hard = hard & aperture.hard_acceptance(state)
            smooth = smooth * aperture.smooth_acceptance(state, smooth_width)
    states, times, planes = [state], [time], [current_z]
    sampled_hard, sampled_smooth = [], []

    def current_survival():
        sample_hard = hard
        sample_smooth = smooth
        for margins in volume_minimum_margins:
            sample_hard = sample_hard & (margins >= 0)
            sample_smooth = sample_smooth * torch.sigmoid(margins / smooth_width)
        return sample_hard, sample_smooth

    def sample_survival():
        sample_hard, sample_smooth = current_survival()
        sampled_hard.append(sample_hard)
        sampled_smooth.append(sample_smooth)

    sample_survival()
    # Different particles may have slightly different starting z. This API
    # expects one common source plane; enforce that to keep a shared RK schedule.
    if n and not torch.all(z_start == z_start[0]).item():
        raise ValueError("all particles must start on the same z plane")
    nominal_step = (stop_tensor - current_z) / n_steps
    for target_key, target_values in knots:
        if target_key <= start_z_key:
            continue
        target_z = sum((_parameter(value, initial_state) for value in target_values)) / len(target_values)
        target_z_tensor = _parameter(target_z, initial_state)
        interval_length = target_key - current_z.detach().item()
        interval_steps = max(1, int(torch.ceil(initial_state.new_tensor(interval_length) / nominal_step.detach()).item()))
        dz = (target_z_tensor - current_z) / interval_steps
        midpoint_key = (target_key + current_z.detach().item()) / 2
        active_forces = global_forces + tuple(
            segment.force
            for segment in segments
            if z_key(segment.start) <= midpoint_key < z_key(segment.stop)
        ) + tuple(
            segment for segment, bounds in zip(lens_segments, lens_bounds)
            if z_key(bounds[0]) <= midpoint_key < z_key(bounds[1])
        )
        active_volumes = tuple(
            (index, volume)
            for index, volume in enumerate(volumes)
            if isinstance(volume, TiltedBore)
            or z_key(volume_bounds[index][0]) <= midpoint_key < z_key(volume_bounds[index][1])
        )
        constant_acceleration = (
            _constant_acceleration_vector(active_forces, state)
            if active_forces or active_volumes else None
        )
        analytic_volume_events = (
            constant_acceleration is not None
            and collision_detection == "events"
            and bool(active_volumes)
            and all(isinstance(volume, (Bore, TiltedBore, PlateElectrodes)) for _, volume in active_volumes)
        )
        if analytic_volume_events and not record_path:
            interval_steps = 1
            dz = target_z_tensor - current_z
        if (
            constant_acceleration is not None
            and not record_path
            and not active_volumes
        ):
            interval_steps = 1
            dz = target_z_tensor - current_z
        if not active_forces and not record_path and not active_volumes:
            # Exact drift avoids hundreds of tensor launches on empty sections
            # and keeps gradients through source/stop positions analytic.
            step_time = time + (target_z_tensor - current_z) / state[:, 5]
            state = torch.cat(
                (
                    state[:, 0:1] + state[:, 3:4] * (step_time - time)[:, None],
                    state[:, 1:2] + state[:, 4:5] * (step_time - time)[:, None],
                    target_z_tensor.expand(n, 1),
                    state[:, 3:6],
                ),
                dim=1,
            )
            time = step_time
        else:
            for step_index in range(interval_steps):
                step_state0, step_time0 = state, time
                use_events = collision_detection == "events" and bool(active_volumes)
                if constant_acceleration is not None:
                    state, time = _constant_acceleration_step(
                        state, time, dz, constant_acceleration
                    )
                    if use_events and not analytic_volume_events:
                        derivative0, time_derivative0 = _derivative(
                            step_state0, step_time0, active_forces
                        )
                        derivative1, time_derivative1 = _derivative(
                            state, time, active_forces
                        )
                elif active_forces:
                    if use_events:
                        state, time, derivative0, derivative1, time_derivative0, time_derivative1 = _numerical_step(
                            state, time, dz, active_forces, integrator, return_derivatives=True
                        )
                    else:
                        state, time = _numerical_step(state, time, dz, active_forces, integrator)
                else:
                    step_time = dz / state[:, 5]
                    state = torch.cat(
                        (
                            state[:, :2] + state[:, 3:5] * step_time[:, None],
                            state[:, 2:3] + dz,
                            state[:, 3:6],
                        ),
                        dim=1,
                    )
                    time = time + step_time
                    if use_events:
                        derivative0, time_derivative0 = _derivative(
                            step_state0, step_time0, ()
                        )
                        derivative1, time_derivative1 = _derivative(state, time, ())
                if analytic_volume_events:
                    elapsed = time - step_time0
                    for index, volume in active_volumes:
                        margin = minimum_margin_constant_acceleration(
                            volume, step_state0, elapsed, constant_acceleration
                        )
                        volume_minimum_margins[index] = torch.minimum(
                            volume_minimum_margins[index], margin
                        )
                        hit, _ = first_hit_constant_acceleration(
                            volume,
                            step_state0,
                            step_time0,
                            elapsed,
                            constant_acceleration,
                        )
                        hard = hard & ~hit
                elif use_events:
                    for probe_index in range(1, collision_substeps + 1):
                        fraction = probe_index / collision_substeps
                        if probe_index == collision_substeps:
                            probe_state = state
                        else:
                            probe_state, _ = _hermite_state(
                                step_state0,
                                state,
                                step_time0,
                                time,
                                dz,
                                derivative0,
                                derivative1,
                                time_derivative0,
                                time_derivative1,
                                fraction,
                            )
                        for index, volume in active_volumes:
                            margin = volume.signed_margin(probe_state)
                            if margin.shape != (n,):
                                raise ValueError("volume signed_margin must return shape [N]")
                            volume_minimum_margins[index] = torch.minimum(
                                volume_minimum_margins[index], margin
                            )
                else:
                    for index, volume in active_volumes:
                        margin = volume.signed_margin(state)
                        if margin.shape != (n,):
                            raise ValueError("volume signed_margin must return shape [N]")
                        volume_minimum_margins[index] = torch.minimum(
                            volume_minimum_margins[index], margin
                        )
                if record_path:
                    states.append(state)
                    times.append(time)
                    planes.append(state[0, 2] if n else current_z + dz * (step_index + 1))
                    sample_survival()
        # Set the longitudinal coordinate exactly to the configured plane.
        state = torch.cat((state[:, :2], target_z_tensor.expand(n, 1), state[:, 3:]), dim=1)
        check_volumes_at(state, target_key)
        for aperture in apertures:
            if z_key(aperture.z) == target_key:
                hard = hard & aperture.hard_acceptance(state)
                smooth = smooth * aperture.smooth_acceptance(state, smooth_width)
        if record_path:
            # The last RK node belongs to this configured plane. Replace that
            # sample after snapping z and evaluating endpoint collisions so
            # its state and survival weights describe the same plane.
            states[-1] = state
            times[-1] = time
            planes[-1] = state[0, 2] if n else target_z_tensor
            sampled_hard[-1], sampled_smooth[-1] = current_survival()
        elif target_key in output_plane_keys:
            states.append(state)
            times.append(time)
            planes.append(state[0, 2] if n else target_z_tensor)
            sample_survival()
        current_z = target_z_tensor

    sampled_states = torch.stack(states, dim=0)
    sampled_times = torch.stack(times, dim=0)
    for margin in volume_minimum_margins:
        hard = hard & (margin >= 0)
        smooth = smooth * torch.sigmoid(margin / smooth_width)
    return SimulationResult(
        final_state=state,
        final_time=time,
        particle_ids=particle_ids,
        hard_survival=hard,
        smooth_survival=smooth,
        sampled_z=torch.stack(planes),
        sampled_states=sampled_states,
        sampled_times=sampled_times,
        sampled_hard_survival=torch.stack(sampled_hard, dim=0),
        sampled_smooth_survival=torch.stack(sampled_smooth, dim=0),
    )


def propagate_z_hard(
    initial_state: Any,
    z_stop: Any,
    *,
    t_start: Optional[Any] = None,
    particle_ids: Optional[Any] = None,
    n_steps: int = 128,
    integrator: str = "rk4",
    forces: Iterable[ForceComponent] = (),
    apertures: Iterable[Aperture] = (),
    volumes: Iterable[Any] = (),
    z_save: Optional[Iterable[float]] = None,
    collision_detection: str = "events",
    collision_substeps: int = 8,
) -> HardSimulationResult:
    """Propagate particles and remove them immediately after hard collisions.

    Explicit recognized constant accelerations, including ``Gravity``, use
    exact propagation; state- or time-dependent forces use the selected
    ``integrator`` (``rk4``, ``rk45``, or ``dop853``). In ``events``
    mode, ``Bore`` and ``PlateElectrodes`` use exact first-hit checks during
    constant-acceleration intervals. Other geometries use Hermite probes
    within each RK4 step and localize clear-to-collision crossings on that
    interpolant. The ``nodes`` mode preserves integration-node-only volume
    checks. A negative excursion wholly between probes can still be missed for
    geometries handled by probes; increase ``n_steps`` or
    ``collision_substeps`` to refine detection. Requested observations are
    ragged tuples containing only particles still alive after collision checks
    at that plane.

    Survival decisions are discrete and have no gradient. Tensor indexing
    preserves gradients through states and forces for the surviving particles,
    but this is not a smooth-survival objective API. Use :func:`propagate_z`
    when survival masks need smooth gradients.

    Rejection kinds are 0 (survivor), 1 (aperture), and 2 (volume). The
    rejection index refers to the corresponding input sequence; simultaneous
    collisions are attributed to the first checked geometry.
    """
    torch = _torch()
    if not isinstance(initial_state, torch.Tensor):
        raise TypeError("initial_state must be a torch.Tensor")
    if initial_state.ndim != 2 or initial_state.shape[1] != 6:
        raise ValueError("initial_state must have shape [N, 6]")
    if not initial_state.is_floating_point():
        raise TypeError("initial_state must use a floating-point dtype")
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")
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

    forces, apertures, volumes = tuple(forces), tuple(apertures), tuple(volumes)
    n_source = initial_state.shape[0]
    z_start = initial_state[:, 2]
    stop_tensor = _parameter(z_stop, initial_state)
    if stop_tensor.ndim != 0:
        raise ValueError("z_stop must be a scalar")
    if not torch.all(torch.isfinite(initial_state[:, 5]) & (initial_state[:, 5] > 0)).item():
        raise ValueError("all initial longitudinal velocities vz must be finite and positive")
    if torch.any(z_start >= stop_tensor).item():
        raise ValueError("z_stop must be greater than every initial z")
    if n_source and not torch.all(z_start == z_start[0]).item():
        raise ValueError("all particles must start on the same z plane")

    if t_start is None:
        time = initial_state.new_zeros(n_source)
    else:
        time = _parameter(t_start, initial_state)
        if time.ndim == 0:
            time = time.expand(n_source)
        if time.shape != (n_source,):
            raise ValueError("t_start must be scalar or have shape [N]")
    if particle_ids is None:
        particle_ids = torch.arange(n_source, device=initial_state.device, dtype=torch.int64)
    elif not isinstance(particle_ids, torch.Tensor):
        particle_ids = torch.as_tensor(particle_ids, device=initial_state.device)
    else:
        particle_ids = particle_ids.to(device=initial_state.device)
    if particle_ids.shape != (n_source,):
        raise ValueError("particle_ids must have shape [N]")

    source_ids = particle_ids
    source_rows = torch.arange(n_source, device=initial_state.device, dtype=torch.int64)
    hard_survival = torch.ones(n_source, dtype=torch.bool, device=initial_state.device)
    rejection_kind = torch.zeros(n_source, dtype=torch.int8, device=initial_state.device)
    rejection_index = torch.full((n_source,), -1, dtype=torch.int64, device=initial_state.device)
    rejection_z = initial_state.new_full((n_source,), float("nan"))
    rejection_time = initial_state.new_full((n_source,), float("nan"))
    rejection_state = initial_state.new_full((n_source, 6), float("nan"))
    state = initial_state

    stop_key = float(stop_tensor.detach().cpu())
    start_z_key = float(z_start.detach()[0].cpu()) if n_source else 0.0
    current_z = state[0, 2] if n_source else initial_state.new_zeros(())
    save_planes = list(z_save) if z_save is not None else []

    def z_key(value: Any) -> float:
        if isinstance(value, torch.Tensor):
            if value.ndim != 0:
                raise ValueError("z planes must be scalar")
            return float(value.detach().cpu())
        return float(value)

    segments = tuple(force for force in forces if isinstance(force, Segment))
    lens_segments = tuple(force for force in forces if isinstance(force, LensFrameSegment))
    global_forces = tuple(force for force in forces if not isinstance(force, (Segment, LensFrameSegment)))
    if any(z_key(segment.stop) <= z_key(segment.start) for segment in segments):
        raise ValueError("each force segment must have stop greater than start")
    lens_bounds = tuple(segment.lab_z_bounds() for segment in lens_segments)
    volume_bounds = tuple(
        volume.lab_z_bounds() if isinstance(volume, TiltedBore) else (volume.start, volume.stop)
        for volume in volumes
    )
    if any(z_key(bounds[1]) <= z_key(bounds[0]) for bounds in volume_bounds):
        raise ValueError("each volume must have stop greater than start")
    segment_boundaries = [plane for segment in segments for plane in (segment.start, segment.stop)]
    volume_boundaries = [plane for volume in volumes if not isinstance(volume, TiltedBore)
                         for plane in (volume.start, volume.stop)]
    configured_planes = save_planes + [a.z for a in apertures] + segment_boundaries + volume_boundaries
    for plane in configured_planes:
        key = z_key(plane)
        if key < start_z_key or key > stop_key:
            raise ValueError("output, aperture, force, and volume planes must lie in the propagation range")
    segment_boundaries += [plane for bounds in lens_bounds for plane in bounds
                           if start_z_key < z_key(plane) < stop_key]
    volume_boundaries += [plane for volume, bounds in zip(volumes, volume_bounds)
                          if isinstance(volume, TiltedBore) for plane in bounds
                          if start_z_key < z_key(plane) < stop_key]

    scheduled = [(z_key(a.z), a.z) for a in apertures]
    scheduled.extend((z_key(plane), plane) for plane in segment_boundaries)
    scheduled.extend((z_key(plane), plane) for plane in volume_boundaries)
    scheduled.extend((z_key(z), z) for z in save_planes)
    scheduled.append((stop_key, stop_tensor))
    knot_groups = {}
    for key, plane in scheduled:
        knot_groups.setdefault(key, []).append(plane)
    knots = sorted(knot_groups.items())
    output_plane_keys = {z_key(z) for z in save_planes} | {stop_key}

    def compact(
        keep: Any,
        kind: int,
        index: Any,
        detected_z: Any,
        detected_time: Any = None,
        detected_state: Any = None,
        confirmed_rejection: bool = False,
    ) -> None:
        nonlocal state, time, particle_ids, source_rows
        if keep.shape != (state.shape[0],):
            raise ValueError("collision acceptance must return shape [N_active]")
        if keep.numel() == 0 or (
            not confirmed_rejection and bool(torch.all(keep).item())
        ):
            return
        dead_rows = source_rows[~keep]
        if dead_rows.numel():
            hard_survival[dead_rows] = False
            rejection_kind[dead_rows] = kind
            if isinstance(index, torch.Tensor):
                rejection_index[dead_rows] = index[~keep]
            else:
                rejection_index[dead_rows] = index
            z_values = _parameter(detected_z, initial_state)
            rejection_z[dead_rows] = (
                z_values[~keep] if z_values.ndim else z_values
            ).detach()
            time_values = time if detected_time is None else detected_time
            state_values = state if detected_state is None else detected_state
            rejection_time[dead_rows] = time_values[~keep].detach()
            rejection_state[dead_rows] = state_values[~keep].detach()
        state = state[keep]
        time = time[keep]
        particle_ids = particle_ids[keep]
        source_rows = source_rows[keep]

    def check_volumes_at(plane_key: float, plane_value: Any) -> None:
        for index, volume in enumerate(volumes):
            if state.shape[0] == 0:
                break
            bounds = volume_bounds[index]
            if isinstance(volume, TiltedBore) or z_key(bounds[0]) <= plane_key <= z_key(bounds[1]):
                margin = volume.signed_margin(state)
                if margin.shape != (state.shape[0],):
                    raise ValueError("volume signed_margin must return shape [N_active]")
                compact(margin >= 0, 2, index, plane_value)

    def check_apertures_at(plane_key: float, plane_value: Any) -> None:
        for index, aperture in enumerate(apertures):
            if state.shape[0] == 0:
                break
            if z_key(aperture.z) == plane_key:
                accepted = aperture.hard_acceptance(state)
                compact(accepted, 1, index, plane_value)

    check_volumes_at(start_z_key, current_z)
    check_apertures_at(start_z_key, current_z)
    sampled_z = [current_z]
    sampled_states = [state]
    sampled_times = [time]
    sampled_ids = [particle_ids]
    sampled_rows = [source_rows]
    nominal_step = (stop_tensor - current_z) / n_steps

    for target_key, target_values in knots:
        if target_key <= start_z_key:
            continue
        target_z = sum((_parameter(value, initial_state) for value in target_values)) / len(target_values)
        target_z_tensor = _parameter(target_z, initial_state)
        if state.shape[0] == 0:
            current_z = target_z_tensor
            if target_key in output_plane_keys:
                sampled_z.append(target_z_tensor)
                sampled_states.append(state)
                sampled_times.append(time)
                sampled_ids.append(particle_ids)
                sampled_rows.append(source_rows)
            continue

        interval_length = target_key - float(current_z.detach().cpu())
        interval_steps = max(1, int(torch.ceil(initial_state.new_tensor(interval_length) / nominal_step.detach()).item()))
        dz = (target_z_tensor - current_z) / interval_steps
        midpoint_key = (target_key + float(current_z.detach().cpu())) / 2
        active_forces = global_forces + tuple(
            segment.force for segment in segments
            if z_key(segment.start) <= midpoint_key < z_key(segment.stop)
        ) + tuple(
            segment for segment, bounds in zip(lens_segments, lens_bounds)
            if z_key(bounds[0]) <= midpoint_key < z_key(bounds[1])
        )
        active_volumes = tuple(
            (index, volume) for index, volume in enumerate(volumes)
            if isinstance(volume, TiltedBore)
            or z_key(volume_bounds[index][0]) <= midpoint_key < z_key(volume_bounds[index][1])
        )
        constant_acceleration = (
            _constant_acceleration_vector(active_forces, state)
            if active_forces or active_volumes else None
        )
        analytic_volume_events = (
            constant_acceleration is not None
            and collision_detection == "events"
            and bool(active_volumes)
            and all(isinstance(volume, (Bore, TiltedBore, PlateElectrodes)) for _, volume in active_volumes)
        )
        if constant_acceleration is not None and (
            not active_volumes or analytic_volume_events
        ):
            interval_steps = 1
            dz = target_z_tensor - current_z
        if not active_forces and not active_volumes:
            step_time = time + (target_z_tensor - current_z) / state[:, 5]
            state = torch.cat((
                state[:, :1] + state[:, 3:4] * (step_time - time)[:, None],
                state[:, 1:2] + state[:, 4:5] * (step_time - time)[:, None],
                target_z_tensor.expand(state.shape[0], 1),
                state[:, 3:6],
            ), dim=1)
            time = step_time
        else:
            for _ in range(interval_steps):
                if state.shape[0] == 0:
                    break
                # Hard volume rejection can compact the batch during this
                # interval, so refresh the per-particle acceleration view.
                if constant_acceleration is not None:
                    constant_acceleration = _constant_acceleration_vector(
                        active_forces, state
                    )
                step_state0, step_time0 = state, time
                use_events = collision_detection == "events" and bool(active_volumes)
                if constant_acceleration is not None:
                    state, time = _constant_acceleration_step(
                        state, time, dz, constant_acceleration
                    )
                    if use_events and not analytic_volume_events:
                        derivative0, time_derivative0 = _derivative(
                            step_state0, step_time0, active_forces
                        )
                        derivative1, time_derivative1 = _derivative(
                            state, time, active_forces
                        )
                elif active_forces:
                    if use_events:
                        state, time, derivative0, derivative1, time_derivative0, time_derivative1 = _numerical_step(
                            state, time, dz, active_forces, integrator, return_derivatives=True
                        )
                    else:
                        state, time = _numerical_step(state, time, dz, active_forces, integrator)
                else:
                    step_time = dz / state[:, 5]
                    state = torch.cat((
                        state[:, :2] + state[:, 3:5] * step_time[:, None],
                        state[:, 2:3] + dz,
                        state[:, 3:6],
                    ), dim=1)
                    time = time + step_time
                    if use_events:
                        derivative0, time_derivative0 = _derivative(step_state0, step_time0, ())
                        derivative1, time_derivative1 = _derivative(state, time, ())
                if analytic_volume_events:
                    duration = time - step_time0
                    best_tau = torch.full_like(time, float("inf"))
                    best_index = torch.full(
                        (state.shape[0],), -1, dtype=torch.int64, device=state.device
                    )
                    for index, volume in active_volumes:
                        hit, tau = first_hit_constant_acceleration(
                            volume,
                            step_state0,
                            step_time0,
                            duration,
                            constant_acceleration,
                        )
                        earlier = hit & (tau < best_tau)
                        best_tau = torch.where(earlier, tau, best_tau)
                        best_index = torch.where(
                            earlier, torch.full_like(best_index, index), best_index
                        )
                    already_hit = torch.isfinite(best_tau)
                    contact_tau = torch.where(already_hit, best_tau, torch.zeros_like(best_tau))
                    contact_state, contact_time = _constant_acceleration_at_time(
                        step_state0, step_time0, contact_tau, constant_acceleration
                    )
                    if bool(torch.any(already_hit).item()):
                        compact(
                            ~already_hit,
                            2,
                            best_index,
                            contact_state[:, 2],
                            detected_time=contact_time,
                            detected_state=contact_state,
                            confirmed_rejection=True,
                        )
                elif use_events:
                    previous_fraction = 0.0
                    previous_margins = {
                        index: volume.signed_margin(step_state0)
                        for index, volume in active_volumes
                    }
                    candidate_masks = {
                        index: torch.zeros(
                            state.shape[0], dtype=torch.bool, device=state.device
                        )
                        for index, _ in active_volumes
                    }
                    candidate_fraction0 = {
                        index: torch.zeros_like(time) for index, _ in active_volumes
                    }
                    candidate_fraction1 = {
                        index: torch.zeros_like(time) for index, _ in active_volumes
                    }
                    for probe_index in range(1, collision_substeps + 1):
                        fraction = probe_index / collision_substeps
                        if probe_index == collision_substeps:
                            probe_state = state
                        else:
                            probe_state, _ = _hermite_state(
                                step_state0,
                                state,
                                step_time0,
                                time,
                                dz,
                                derivative0,
                                derivative1,
                                time_derivative0,
                                time_derivative1,
                                fraction,
                            )
                        current_margins = {}
                        for index, volume in active_volumes:
                            margin = volume.signed_margin(probe_state)
                            if margin.shape != (state.shape[0],):
                                raise ValueError("volume signed_margin must return shape [N_active]")
                            current_margins[index] = margin
                            crossed = (
                                (previous_margins[index] >= 0)
                                & (margin < 0)
                                & ~candidate_masks[index]
                            )
                            candidate_fraction0[index] = torch.where(
                                crossed,
                                torch.full_like(time, previous_fraction),
                                candidate_fraction0[index],
                            )
                            candidate_fraction1[index] = torch.where(
                                crossed,
                                torch.full_like(time, fraction),
                                candidate_fraction1[index],
                            )
                            candidate_masks[index] = candidate_masks[index] | crossed
                        previous_fraction = fraction
                        previous_margins = current_margins
                    best_fraction = torch.full_like(time, float("inf"))
                    best_index = torch.full(
                        (state.shape[0],), -1, dtype=torch.int64, device=state.device
                    )
                    for index, volume in active_volumes:
                        crossed, root_fraction = _locate_hermite_crossing(
                            volume,
                            step_state0,
                            state,
                            step_time0,
                            time,
                            dz,
                            derivative0,
                            derivative1,
                            time_derivative0,
                            time_derivative1,
                            candidate_fraction0[index],
                            candidate_fraction1[index],
                            candidate_masks[index],
                        )
                        earlier = crossed & (root_fraction < best_fraction)
                        best_fraction = torch.where(earlier, root_fraction, best_fraction)
                        best_index = torch.where(
                            earlier,
                            torch.full_like(best_index, index),
                            best_index,
                        )
                    already_hit = torch.isfinite(best_fraction)
                    hit_fraction = best_fraction
                    hit_index = best_index
                    if bool(torch.any(already_hit).item()):
                        contact_state, contact_time = _hermite_state(
                            step_state0,
                            state,
                            step_time0,
                            time,
                            dz,
                            derivative0,
                            derivative1,
                            time_derivative0,
                            time_derivative1,
                            hit_fraction.clamp(0, 1),
                        )
                        compact(
                            ~already_hit,
                            2,
                            hit_index,
                            contact_state[:, 2],
                            detected_time=contact_time,
                            detected_state=contact_state,
                            confirmed_rejection=True,
                        )
                else:
                    for index, volume in active_volumes:
                        if state.shape[0] == 0:
                            break
                        margin = volume.signed_margin(state)
                        if margin.shape != (state.shape[0],):
                            raise ValueError("volume signed_margin must return shape [N_active]")
                        compact(margin >= 0, 2, index, state[0, 2])

        if state.shape[0]:
            state = torch.cat((state[:, :2], target_z_tensor.expand(state.shape[0], 1), state[:, 3:]), dim=1)
        check_volumes_at(target_key, target_z_tensor)
        check_apertures_at(target_key, target_z_tensor)
        if target_key in output_plane_keys:
            sampled_z.append(target_z_tensor)
            sampled_states.append(state)
            sampled_times.append(time)
            sampled_ids.append(particle_ids)
            sampled_rows.append(source_rows)
        current_z = target_z_tensor

    return HardSimulationResult(
        final_state=state,
        final_time=time,
        particle_ids=particle_ids,
        source_particle_ids=source_ids,
        hard_survival=hard_survival,
        rejection_kind=rejection_kind,
        rejection_index=rejection_index,
        rejection_z=rejection_z,
        rejection_time=rejection_time,
        rejection_state=rejection_state,
        final_source_indices=source_rows,
        sampled_z=torch.stack(sampled_z),
        sampled_states=tuple(sampled_states),
        sampled_times=tuple(sampled_times),
        sampled_particle_ids=tuple(sampled_ids),
        sampled_source_indices=tuple(sampled_rows),
    )


# Alias describing the operation for callers who prefer the original naming.
propagate_z_pruned = propagate_z_hard
