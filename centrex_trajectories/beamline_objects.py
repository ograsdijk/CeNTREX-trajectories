from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple, cast, overload

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq, minimize_scalar

from .common_types import NDArray_or_Float
from .data_structures import Acceleration, Coordinates, Force, Velocities
from .numba_functions import (
    _coordinate_transformation,
    _force_eql_poly_scalar,
    _force_eql_poly_scalar_tilt,
    _force_eql_scalar,
    _force_eql_scalar_tilt,
    _rotation,
    _translation,
)
from .particles import Particle
from .polynomials import FastPolynomial, Polynomial2D
from .propagation_ballistic import propagate_ballistic
from .propagation_options import PropagationType

__all__ = [
    "Section",
    "LinearSection",
    "ElectrostaticQuadrupoleLens",
    "ElectrostaticLensPolynomial",
    "MagnetostaticHexapoleLens",
    "CircularAperture",
    "RectangularAperture",
    "RectangularApertureFinite",
    "PlateElectrodes",
    "Bore",
]

path = Path(__file__).resolve().parent
with open(path / "saved_data" / "stark_poly.pkl", "rb") as f:
    stark_poly: npt.NDArray[np.float64] = pickle.load(f)
    stark_potential_default = FastPolynomial(stark_poly)
    stark_potential_default_derivative = stark_potential_default.deriv()


@dataclass
class Section:
    """
    Represents a generic section of the beamline.

    Attributes:
        name (str): Name of the section.
        objects (List[BeamlineObject]): List of objects within the section that particles can interact with.
        start (float): Start position of the section along the z-axis [m].
        stop (float): End position of the section along the z-axis [m].
        save_collisions (bool): Whether to save collision data (coordinates and velocities) for this section.
        propagation_type (PropagationType): Type of propagation used for particle motion in this section.
        force (Optional[Force]): Additional constant force acting on particles in this section (e.g., gravity or electric field).
    """

    name: str
    objects: List[BeamlineObject]
    start: float
    stop: float
    save_collisions: bool
    propagation_type: PropagationType = PropagationType.ballistic
    force: Optional[Force] = None

    def __post_init__(self):
        """
        Check if all objects reside fully inside the section, runs upon initialization.
        """
        for o in self.objects:
            assert o.check_in_bounds(self.start, self.stop), (
                f"{o} not inside {self.name}"
            )


@dataclass
class LinearSection(Section):
    """
    Linear Section dataclass.

    Attributes:
        x (float): x-coordinate of the section [m].
        y (float): y-coordinate of the section [m].
        spring_constant (tuple[float, ...]): Spring constants in x, y, and z directions [N/m].
        propagation_type (PropagationType): Propagation type for linear motion.
        force (Optional[Force]): A constant force acting on the section.
    """

    x: float = 0.0
    y: float = 0.0
    spring_constant: tuple[float, ...] = (0.0, 0.0, 0.0)
    propagation_type: PropagationType = PropagationType.linear
    force: Optional[Force] = None


class ODESection:
    """
    Base class for sections using ODE-based propagation.

    Attributes:
        propagation_type (PropagationType): Type of propagation for ODE-based motion.
        name (str): Name of the section.
        objects (List[BeamlineObject]): List of objects within the section that particles can interact with.
        start (float): Start position of the section along the z-axis [m].
        stop (float): End position of the section along the z-axis [m].
        save_collisions (bool): Whether to save collision data (coordinates and velocities) for this section.
    """

    propagation_type: PropagationType = PropagationType.ode

    def __init__(
        self,
        name: str,
        objects: List[BeamlineObject],
        start: float,
        stop: float,
        save_collisions: bool,
    ):
        self.name = name
        self.objects = objects
        self.start = start
        self.stop = stop
        self.save_collisions = save_collisions

    def _check_objects(self):
        """
        Check if all objects reside fully inside the section, runs upon initializatin.
        """
        for o in self.objects:
            assert o.check_in_bounds(self.start, self.stop), (
                f"{o} not inside {self.name}"
            )

    @overload
    def force(
        self, t: float, x: float, y: float, z: float
    ) -> Tuple[float, float, float]: ...

    @overload
    def force(
        self,
        t: float,
        x: npt.NDArray[np.float64],
        y: npt.NDArray[np.float64],
        z: npt.NDArray[np.float64],
    ) -> Tuple[
        npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]
    ]: ...

    def force(self, t, x, y, z):
        raise NotImplementedError


class ElectrostaticQuadrupoleLens(ODESection):
    """
    Represents an electrostatic quadrupole lens.

    Attributes:
        name (str): Name of the lens.
        objects (List[Any]): List of objects within the lens that particles can interact with.
        start (float): Start position of the lens along the z-axis [m].
        stop (float): End position of the lens along the z-axis [m].
        V (float): Voltage applied to the electrodes [Volts].
        R (float): Radius of the lens bore [m].
        x (float): x-coordinate of the lens center [m].
        y (float): y-coordinate of the lens center [m].
        save_collisions (bool): Whether to save collision data (coordinates and velocities) for this lens.
        stark_potential (Optional[np.ndarray]): Polynomial coefficients of the Stark potential as a function of the electric field.
    """

    def __init__(
        self,
        name: str,
        objects: List[Any],
        start: float,
        stop: float,
        V: float,
        R: float,
        x: float = 0,
        y: float = 0,
        tilt: float = 0,
        save_collisions: bool = False,
        stark_potential: None | npt.NDArray[np.float64] = None,
    ) -> None:
        """
        Initialize an electrostatic quadrupole lens section.

        The lens produces a quadrupole electric field: E(r) = k*r where k = 2V/R².
        Particles experience a Stark force: F = -dV/dE * ∇|E|

        Args:
            name: Name of the electrostatic quadrupole lens
            objects: Beamline objects that particles can collide with
            start: Start position of section along z-axis [m]
            stop: End position of section along z-axis [m]
            V: Voltage applied to electrodes [Volts]
            R: Radius of lens bore [m]
            x: x-coordinate of lens center [m] (default: 0)
            y: y-coordinate of lens center [m] (default: 0)
            tilt: Tilt angle of lens around x-axis [radians] (default: 0)
            save_collisions: Whether to save collision coordinates and velocities (default: False)
            stark_potential: Polynomial coefficients of Stark potential as function of E-field.
                           If None, uses default TlF Stark potential (default: None)
        """
        super().__init__(name, objects, start, stop, save_collisions)
        self._V = V
        self.R = R
        self.x0 = x
        self.y0 = y
        self.tilt = tilt
        self._cos_tilt = float(np.cos(self.tilt))
        self._sin_tilt = float(np.sin(self.tilt))
        self._k = 2.0 * self._V / (self.R**2)  # Electric field gradient constant
        self._check_objects()
        self._initialize_potentials(stark_potential)

    def _initialize_potentials(
        self, stark_potential: None | npt.NDArray[np.float64] = None
    ) -> None:
        """
        Initialize Stark potential polynomial and its derivative.

        Creates FastPolynomial objects for efficient evaluation in numba-compiled code.
        The derivative is used for force calculations: F = -dV/dE * ∇|E|

        Args:
            stark_potential: Polynomial coefficients for Stark potential V(E).
                           If None, uses default TlF potential.
        """
        if stark_potential is None:
            self._stark_potential = stark_potential_default
        else:
            self._stark_potential = FastPolynomial(stark_potential)

        self._stark_potential_derivative = self._stark_potential.deriv()
        # Store coefficients as contiguous float64 array for numba functions
        self._stark_deriv_coef: npt.NDArray[np.float64] = np.ascontiguousarray(
            self._stark_potential_derivative.coef, dtype=np.float64
        )

    @property
    def V(self) -> float:
        """Get the voltage applied to the lens.

        Returns:
            float: Current voltage in Volts.
        """
        return self._V

    @V.setter
    def V(self, voltage: float) -> None:
        """
        Set lens voltage and rescale the polynomial potential.

        Args:
            voltage: New voltage [V].
        """
        self._V = voltage
        self._k = 2.0 * self._V / (self.R**2)

    def translation(
        self,
        x: NDArray_or_Float,
        y: NDArray_or_Float,
        z: NDArray_or_Float,
    ) -> Tuple[NDArray_or_Float, NDArray_or_Float, NDArray_or_Float]:
        """
        Translate coordinates to lens center frame.

        Args:
            x: x coordinate(s) in lab frame [m]
            y: y coordinate(s) in lab frame [m]
            z: z coordinate(s) in lab frame [m]

        Returns:
            Translated coordinates (x-x0, y-y0, z) relative to lens center
        """
        return _translation(x, y, z, self.x0, self.y0)

    def rotation(
        self,
        x: NDArray_or_Float,
        y: NDArray_or_Float,
        z: NDArray_or_Float,
    ) -> Tuple[NDArray_or_Float, NDArray_or_Float, NDArray_or_Float]:
        """
        Rotate coordinates around x-axis by lens tilt angle.

        Applies rotation matrix R_x(tilt):
        y' = y*cos(tilt) - z*sin(tilt)
        z' = y*sin(tilt) + z*cos(tilt)

        Args:
            x: x coordinate(s) [m]
            y: y coordinate(s) [m]
            z: z coordinate(s) [m]

        Returns:
            Rotated coordinates (x, y', z')
        """
        return _rotation(x, y, z, self._cos_tilt, self._sin_tilt)

    def coordinate_transformation(
        self,
        x: NDArray_or_Float,
        y: NDArray_or_Float,
        z: NDArray_or_Float,
    ) -> Tuple[NDArray_or_Float, NDArray_or_Float, NDArray_or_Float]:
        """
        Transform coordinates from lab frame to lens frame.

        Applies translation followed by rotation: first shifts to lens center,
        then rotates around x-axis by tilt angle.

        Args:
            x: x coordinate(s) in lab frame [m]
            y: y coordinate(s) in lab frame [m]
            z: z coordinate(s) in lab frame [m]

        Returns:
            Coordinates in lens frame (x', y', z')
        """
        return _coordinate_transformation(
            x, y, z, self.x0, self.y0, self._cos_tilt, self._sin_tilt
        )

    def electric_field(
        self,
        x: NDArray_or_Float,
        y: NDArray_or_Float,
        z: NDArray_or_Float,
    ) -> NDArray_or_Float:
        """
        Calculate the electric field of the lens at x,y,z

        Args:
            x (NDArray_or_Float): x coordinate(s) [m]
            y (NDArray_or_Float): y coordinate(s) [m]
            z (NDArray_or_Float): z coordinate(s) [m]

        Returns:
            Union[NDArray_or_Float, float]: electric field at x,y,z in V/m
        """
        _x, _y, _z = self.coordinate_transformation(x, y, z)

        return cast(NDArray_or_Float, self._k * np.sqrt(_x**2 + _y**2))

    def electric_field_derivative_r(
        self,
        x: NDArray_or_Float,
        y: NDArray_or_Float,
        z: NDArray_or_Float,
    ) -> NDArray_or_Float:
        """
        Derivative of the electric field in r: dE/dr (r = sqrt(x^2+y^2))

        Args:
            x (Union[npt.NDArray[np.float64], float]): x coordinate(s) [m]
            y (Union[npt.NDArray[np.float64], float]): y coordinate(s) [m]
            z (Union[npt.NDArray[np.float64], float]): z coordinates(s) [m]

        Returns:
            Union[npt.NDArray[np.float64], float]: derivative of electric field in r V/m^2
        """
        if isinstance(x, np.ndarray):
            return self._k * np.ones(x.shape)
        else:
            return self._k

    @overload
    def force(
        self, t: float, x: float, y: float, z: float
    ) -> Tuple[float, float, float]: ...

    @overload
    def force(
        self,
        t: float,
        x: npt.NDArray[np.float64],
        y: npt.NDArray[np.float64],
        z: npt.NDArray[np.float64],
    ) -> Tuple[
        npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]
    ]: ...

    def force(self, t, x, y, z):
        """
        Calculate the Stark force at given coordinates.

        The force is computed in the rotated lens frame and then transformed
        back to the lab frame. For a quadrupole lens: F = -dV/dE * ∇|E|

        Args:
            t (float): Time [s] (unused, kept for interface compatibility)
            x (Union[NDArray[np.float64], float]): x coordinate(s) [m]
            y (Union[NDArray[np.float64], float]): y coordinate(s) [m]
            z (Union[NDArray[np.float64], float]): z coordinate(s) [m]

        Returns:
            Tuple of force components (Fx, Fy, Fz) in Newtons
        """
        # 1) Transform to lens coordinates (x', y', z')
        _x, _y, _z = self.coordinate_transformation(x, y, z)

        # 2) Compute radius and unit vectors in lens frame
        r = np.hypot(_x, _y)
        if np.isscalar(x):
            dx = 0.0 if r == 0.0 else _x / r
            dy = 0.0 if r == 0.0 else _y / r
        else:
            dx = np.divide(_x, r, out=np.zeros_like(_x, dtype=float), where=r != 0.0)
            dy = np.divide(_y, r, out=np.zeros_like(_y, dtype=float), where=r != 0.0)

        # 3) Electric field magnitude and Stark gradient in lens frame
        # For quadrupole: E = k*r, dE/dr = k (constant)
        E = self._k * r
        dVdE = self._stark_potential_derivative(E)
        stark_grad = -dVdE * self._k  # Force coefficient: -dV/dE * dE/dr

        # 4) Force components in lens frame (purely transverse, no z-component)
        fx_rot = stark_grad * dx
        fy_rot = stark_grad * dy

        # 5) Rotate back to lab frame using inverse rotation R_x(-tilt)
        # Since fz_rot = 0, the rotation simplifies to:
        # fx_lab = fx_rot
        # fy_lab = fy_rot * cos(tilt)
        # fz_lab = -fy_rot * sin(tilt)
        return (fx_rot, fy_rot * self._cos_tilt, -fy_rot * self._sin_tilt)

    def force_fast_scalar(
        self, t: float, x: float, y: float, z: float
    ) -> tuple[float, float, float]:
        if abs(self._sin_tilt) < 1e-12:
            return _force_eql_scalar(
                x,
                y,
                self.x0,
                self.y0,
                self._k,
                self._stark_deriv_coef,
            )
        return _force_eql_scalar_tilt(
            x,
            y,
            z,
            self.x0,
            self.y0,
            self._k,
            self._cos_tilt,
            self._sin_tilt,
            self._stark_deriv_coef,
        )

    def stark_potential_derivative(
        self,
        x: NDArray_or_Float,
        y: NDArray_or_Float,
        z: NDArray_or_Float,
    ) -> NDArray_or_Float:
        """
        Calculate the derivative (dStark/dE) of the stark potential at x,y,z

        Args:
            x (Union[NDArray[np.float64], float]): x coordinate(s) [m]
            y (Union[NDArray[np.float64], float]): y coordinate(s) [m]
            z (Union[NDArray[np.float64], float]): z coordinate(s) [m]

        Returns:
            Union[np.ndarray, float]: derivative of stark potential dV/dE
        """
        E = self.electric_field(x, y, z)
        return self._stark_potential_derivative(E)

    def stark_potential(
        self,
        x: NDArray_or_Float,
        y: NDArray_or_Float,
        z: NDArray_or_Float,
    ) -> NDArray_or_Float:
        """
        Calculate the the stark potential at x,y,z

        Args:
            x (Union[NDArray[np.float64], float]): x coordinate(s) [m]
            y (Union[NDArray[np.float64], float]): y coordinate(s) [m]
            z (Union[NDArray[np.float64], float]): z coordinate(s) [m]

        Returns:
            Union[NDArray[np.float64], float]: stark potential
        """
        electric_field = self.electric_field(x, y, z)
        return self._stark_potential(electric_field)

    def stark_potential_E(self, electric_field: NDArray_or_Float) -> NDArray_or_Float:
        """
        Calculate the stark potential as a function of electric field in V/m

        Args:
            electric_field (Union[np.ndarray, float]): electric field in V/m

        Returns:
            Union[np.ndarray, float]: stark potential
        """
        return self._stark_potential(electric_field)

    def stark_potential_E_derivative(
        self,
        electric_field: NDArray_or_Float,
    ) -> NDArray_or_Float:
        """
        Calculate the derivative (dStark/dE) of the stark potential as a function of E

        Args:
            electric_field (Union[np.ndarray, float]): electric field in V/m

        Returns:
            Union[np.ndarray, float]: stark potential derivative dV/dE
        """
        return self._stark_potential_derivative(electric_field)


lens_coeffs_default = np.array(
    [
        [
            0.00000000e00,
            0.00000000e00,
            -1.85807316e-03,
            -3.68838654e-01,
            9.05179603e01,
            5.02802652e02,
            -2.33774653e05,
        ],
        [
            0.00000000e00,
            -4.01516882e03,
            -4.57787118e-02,
            -8.53726662e03,
            -9.44499189e03,
            5.34213172e08,
            2.04894221e07,
        ],
        [
            1.55556469e-02,
            -1.08269983e01,
            4.98195718e02,
            1.21401040e05,
            -6.62042908e06,
            -2.00043668e08,
            1.63384388e10,
        ],
        [
            4.95047018e-01,
            -8.94339785e03,
            1.44796476e04,
            -1.69855041e09,
            -6.86084354e07,
            -6.47064425e09,
            -2.57901217e04,
        ],
        [
            -1.83341406e02,
            4.73566410e04,
            2.21617329e06,
            -3.02270553e08,
            -7.46259863e09,
            -1.14022371e05,
            -3.74750620e05,
        ],
        [
            -1.83757741e03,
            5.34389645e08,
            -1.65987718e07,
            6.46968544e09,
            -2.13239592e04,
            -1.31548209e02,
            -7.07835673e00,
        ],
        [
            2.78503072e05,
            -4.15374780e07,
            -1.08606156e09,
            -1.22530620e05,
            -2.91966193e06,
            -3.60532824e01,
            -5.51716726e02,
        ],
    ]
)


class ElectrostaticLensPolynomial(ElectrostaticQuadrupoleLens):
    """
    Electrostatic lens using a 2D polynomial potential with optional z-dependence.

    This class extends ElectrostaticQuadrupoleLens by representing the lens
    potential as Φ(x,y,z) = Φ_xy(x,y) * Φ_z(z), where Φ_xy is a 2D polynomial
    scaled by voltage V, and Φ_z provides optional z-dependence for more
    realistic field modeling.

    Electric field: E = -∇Φ = [-∂Φ_xy/∂x * Φ_z, -∂Φ_xy/∂y * Φ_z, -Φ_xy * ∂Φ_z/∂z]
    Stark force: F = -dV/dE * ∇|E|

    Attributes:
        _potential_xy_at_unit_voltage (Polynomial2D): Base polynomial potential at 1V.
        potential_xy (Polynomial2D): Voltage-scaled polynomial Φ_xy(x,y) = V * Φ_unit(x,y).
        potential_z (Callable): Z-dependence function Φ_z(z), default=1.0 (constant).
        potential_z_derivative (Callable): Derivative dΦ_z/dz, default=0.0.
        Ex, Ey (Polynomial2D): Field components -∂Φ_xy/∂x, -∂Φ_xy/∂y.
        Ex_x, Ex_y, Ey_x, Ey_y (Polynomial2D): Second derivatives for gradient calculations.
    """

    def __init__(
        self,
        name: str,
        objects: list[Any],
        start: float,
        stop: float,
        V: float,
        R: float,
        x: float = 0,
        y: float = 0,
        tilt: float = 0,
        save_collisions: bool = False,
        stark_potential: None | npt.NDArray[np.float64] = None,
        potential_xy: Polynomial2D = Polynomial2D(
            kx=6, ky=6, coeffs=lens_coeffs_default
        ),
        potential_z: Optional[Callable[[NDArray_or_Float], NDArray_or_Float]] = None,
        potential_z_derivative: Optional[
            Callable[[NDArray_or_Float], NDArray_or_Float]
        ] = None,
    ) -> None:
        """
        Initialize a polynomial-based electrostatic lens.

        Args:
            name: Identifier for this lens section.
            objects: Beamline objects contained in this section.
            start: Z-coordinate where the lens begins [m].
            stop: Z-coordinate where the lens ends [m].
            V: Initial voltage applied to electrodes [V].
            R: Lens bore radius [m] (for parent class consistency).
            x: Lens center x-coordinate [m].
            y: Lens center y-coordinate [m].
            tilt: Tilt angle of the lens around x-axis [radians].
            save_collisions: Whether to record collisions inside this lens.
            stark_potential: Optional custom Stark potential coefficients.
            potential_xy: 2D polynomial defining unit-voltage potential in xy-plane.
            potential_z: Function defining z-dependence of potential. If None,
                         a constant function returning 1.0 will be used.
            potential_z_derivative: Function defining d(potential_z)/dz. If None,
                         a constant function returning 0.0 will be used (no z-field).
        """
        self._potential_xy = potential_xy
        self._V = V
        self._potential_xy_at_unit_voltage = potential_xy
        self.potential_xy = self._potential_xy_at_unit_voltage * self._V
        if potential_z is None:

            @overload
            def _potential_z(z: float) -> float: ...
            @overload
            def _potential_z(z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...

            def _potential_z(z):
                if isinstance(z, np.ndarray):
                    return np.ones(z.shape)
                else:
                    return 1.0

            self.potential_z = _potential_z
        else:
            self.potential_z = potential_z

        if potential_z_derivative is None:

            @overload
            def _potential_z_derivative(z: float) -> float: ...
            @overload
            def _potential_z_derivative(
                z: npt.NDArray[np.float64],
            ) -> npt.NDArray[np.float64]: ...

            def _potential_z_derivative(z):
                if isinstance(z, np.ndarray):
                    return np.zeros(z.shape)
                else:
                    return 0.0

            self.potential_z_derivative = _potential_z_derivative
        else:
            self.potential_z_derivative = potential_z_derivative
        super().__init__(
            name,
            objects,
            start,
            stop,
            V,
            R,
            x,
            y,
            tilt,
            save_collisions,
            stark_potential,
        )
        self._initialize_fields()

    @property
    def V(self) -> float:
        """Get the voltage applied to the lens.

        Returns:
            float: Current voltage in Volts.
        """
        return self._V

    @V.setter
    def V(self, voltage: float) -> None:
        """
        Set lens voltage and rescale the polynomial potential.

        Args:
            voltage: New voltage [V].
        """
        self._V = voltage
        self.potential_xy = self._potential_xy_at_unit_voltage * voltage
        self._initialize_fields()

    def _initialize_fields(self) -> None:
        """
        Initialize polynomial electric field components and their derivatives.

        Computes E = -∇Φ_xy and the Hessian matrix (second derivatives) needed
        for force gradient calculations. These polynomials are evaluated efficiently
        during force calculations.

        Sets:
            Ex, Ey: Electric field components -∂Φ_xy/∂x, -∂Φ_xy/∂y
            Ex_x, Ex_y, Ey_x, Ey_y: Second derivatives ∂²Φ_xy/∂x∂y for ∇|E|
        """
        # First derivatives: electric field components
        self.Ex = self.potential_xy.derivative("x")
        self.Ey = self.potential_xy.derivative("y")

        # Second derivatives: needed for gradient of field magnitude
        self.Ex_x = self.Ex.derivative("x")
        self.Ex_y = self.Ex.derivative("y")
        self.Ey_x = self.Ey.derivative("x")
        self.Ey_y = self.Ey.derivative("y")

    def stark_potential(
        self, x: NDArray_or_Float, y: NDArray_or_Float, z: NDArray_or_Float
    ) -> NDArray_or_Float:
        """
        Evaluate Stark potential energy at position (x,y,z).

        The Stark potential V(x,y,z) = V_Stark(|E(x,y,z)|) is computed from the
        electric field magnitude. This uses the polynomial field model including
        z-dependence: E = [-∂Φ_xy/∂x * Φ_z, -∂Φ_xy/∂y * Φ_z, -Φ_xy * ∂Φ_z/∂z].

        Args:
            x: X-coordinates where potential is evaluated [m]
            y: Y-coordinates where potential is evaluated [m]
            z: Z-coordinates where potential is evaluated [m]

        Returns:
            Stark potential energy as function of |E| at the given points [J]
        """
        electric_field = np.linalg.norm(self.electric_field(x, y, z), axis=0)
        return self._stark_potential(electric_field)

    def electric_field(
        self, x: NDArray_or_Float, y: NDArray_or_Float, z: NDArray_or_Float
    ) -> NDArray_or_Float:
        """
        Compute electric field vector from the 2D polynomial potential.

        The field includes z-dependence through potential_z(z).
        Ez = -Φ_xy(x,y) * dΦ_z/dz

        The field is computed in the rotated lens frame and then rotated back
        to the lab frame to account for lens tilt.

        Args:
            x: X-coordinates [m].
            y: Y-coordinates [m].
            z: Z-coordinates [m].

        Returns:
            Array of electric field components [Ex, Ey, Ez] in V/m (in lab frame).
        """
        _x, _y, _z = self.coordinate_transformation(x, y, z)
        pot_z = self.potential_z(_z)
        pot_z_deriv = self.potential_z_derivative(_z)

        # 1) Evaluate xy potential at transformed coordinates
        potential_xy_val = self.potential_xy(_x, _y)

        # 2) Calculate electric field in rotated lens frame
        # E = -∇Φ = [-∂Φ_xy/∂x * Φ_z, -∂Φ_xy/∂y * Φ_z, -Φ_xy * ∂Φ_z/∂z]
        Ex_rot = pot_z * self.Ex(_x, _y)
        Ey_rot = pot_z * self.Ey(_x, _y)
        Ez_rot = -potential_xy_val * pot_z_deriv

        # 3) Rotate field back to lab frame using inverse rotation R_x(-tilt)
        # For rotation around x-axis:
        #   E_x_lab = E_x_rot
        #   E_y_lab = E_y_rot * cos(tilt) + E_z_rot * sin(tilt)
        #   E_z_lab = -E_y_rot * sin(tilt) + E_z_rot * cos(tilt)
        Ex_lab = Ex_rot
        Ey_lab = Ey_rot * self._cos_tilt + Ez_rot * self._sin_tilt
        Ez_lab = -Ey_rot * self._sin_tilt + Ez_rot * self._cos_tilt

        return np.asarray([Ex_lab, Ey_lab, Ez_lab])

    def stark_potential_derivative(
        self, x: NDArray_or_Float, y: NDArray_or_Float, z: NDArray_or_Float
    ) -> NDArray_or_Float:
        """
        Compute derivative of Stark potential with respect to electric field magnitude.

        Returns dV_Stark/dE evaluated at position (x,y,z), where E = |E(x,y,z)| is
        the electric field magnitude from the polynomial model. This derivative is
        used in the force calculation: F = -dV/dE * ∇|E|.

        Args:
            x: X-coordinates where derivative is evaluated [m]
            y: Y-coordinates where derivative is evaluated [m]
            z: Z-coordinates where derivative is evaluated [m]

        Returns:
            dV_Stark/dE evaluated at |E|(x,y,z) [J/(V/m)]
        """
        E = np.linalg.norm(self.electric_field(x, y, z), axis=0)
        return self._stark_potential_derivative(E)

    def force(
        self, t: float, x: NDArray_or_Float, y: NDArray_or_Float, z: NDArray_or_Float
    ) -> tuple[NDArray_or_Float, NDArray_or_Float, NDArray_or_Float]:
        """
        Calculate Stark force on a particle in the polynomial lens.

        Computes F = -dV/dE * ∇|E| where the electric field includes z-dependence:
        E = [-∂Φ_xy/∂x * Φ_z, -∂Φ_xy/∂y * Φ_z, -Φ_xy * ∂Φ_z/∂z]

        The force is computed in the rotated lens frame and then transformed
        back to the lab frame to account for lens tilt.

        Args:
            t: Time [s] (unused, kept for interface compatibility)
            x: X-position(s) in lab frame [m]
            y: Y-position(s) in lab frame [m]
            z: Z-position(s) in lab frame [m]

        Returns:
            Tuple of force components (Fx, Fy, Fz) in Newtons (lab frame)
        """
        # 1) Transform coordinates to lens frame (translation + rotation)
        _x, _y, _z = self.coordinate_transformation(x, y, z)
        # 2) Evaluate z-dependence functions
        pot_z = self.potential_z(_z)  # type: ignore[arg-type]
        pot_z_deriv = self.potential_z_derivative(_z)  # type: ignore[arg-type]

        # 3) Evaluate xy potential and its polynomial components
        potential_xy_val = self.potential_xy(_x, _y)

        # 4) Calculate electric field in rotated lens frame
        # E = -∇Φ = [-∂Φ_xy/∂x * Φ_z, -∂Φ_xy/∂y * Φ_z, -Φ_xy * ∂Φ_z/∂z]
        Ex_rot = pot_z * self.Ex(_x, _y)
        Ey_rot = pot_z * self.Ey(_x, _y)
        Ez_rot = -potential_xy_val * pot_z_deriv

        # 5) Calculate field component derivatives (Hessian matrix elements)
        Ex_x_rot = pot_z * self.Ex_x(_x, _y)
        Ex_y_rot = pot_z * self.Ex_y(_x, _y)
        Ey_x_rot = pot_z * self.Ey_x(_x, _y)
        Ey_y_rot = pot_z * self.Ey_y(_x, _y)

        # 6) Calculate Ez derivatives in rotated frame
        # Ez_rot = -Φ_xy * dΦ_z/dz', so:
        # ∂Ez/∂x' = -∂Φ_xy/∂x' * ∂Φ_z/∂z' = (Ex_rot/pot_z) * pot_z_deriv
        # ∂Ez/∂y' = -∂Φ_xy/∂y' * ∂Φ_z/∂z' = (Ey_rot/pot_z) * pot_z_deriv
        if isinstance(pot_z, np.ndarray):
            safe_pot_z = np.where(np.abs(pot_z) > 1e-15, pot_z, 1.0)
            Ez_x_rot = -pot_z_deriv * Ex_rot / safe_pot_z
            Ez_y_rot = -pot_z_deriv * Ey_rot / safe_pot_z
        else:
            if np.abs(pot_z) > 1e-15:
                Ez_x_rot = -pot_z_deriv * Ex_rot / pot_z
                Ez_y_rot = -pot_z_deriv * Ey_rot / pot_z
            else:
                Ez_x_rot = 0.0
                Ez_y_rot = 0.0

        # Note: ∂Ez/∂z' would require ∂²Φ_z/∂z'², which we approximate as 0
        # This is exact when potential_z is linear, and a good approximation otherwise

        # 7) Calculate electric field magnitude |E| (rotation-invariant scalar)
        electric_field = np.sqrt(Ex_rot**2 + Ey_rot**2 + Ez_rot**2)

        # 8) Handle division by zero safely for 1/|E|
        mask = electric_field > 1e-15
        if isinstance(electric_field, np.ndarray):
            electric_field_inverse = np.zeros_like(electric_field)
            electric_field_inverse[mask] = 1.0 / electric_field[mask]
        else:
            electric_field_inverse = 1.0 / electric_field if mask else 0.0

        # 9) Calculate gradient of field magnitude: ∇|E| = (E·∇E)/|E|
        # x and y components in rotated frame
        d_Emag_dx_rot = (
            Ex_rot * Ex_x_rot + Ey_rot * Ey_x_rot + Ez_rot * Ez_x_rot
        ) * electric_field_inverse
        d_Emag_dy_rot = (
            Ex_rot * Ex_y_rot + Ey_rot * Ey_y_rot + Ez_rot * Ez_y_rot
        ) * electric_field_inverse

        # z component requires ∂Ex/∂z', ∂Ey/∂z', ∂Ez/∂z'
        # Since Ex_rot = pot_z * Ex_poly, we have ∂Ex_rot/∂z' = pot_z_deriv * Ex_poly
        # Similarly for Ey_rot. We neglect ∂Ez_rot/∂z' (requires ∂²Φ_z/∂z'²)
        if isinstance(pot_z, np.ndarray):
            safe_pot_z_z = np.where(np.abs(pot_z) > 1e-15, pot_z, 1.0)
            Ex_poly = Ex_rot / safe_pot_z_z
            Ey_poly = Ey_rot / safe_pot_z_z
        else:
            Ex_poly = Ex_rot / pot_z if np.abs(pot_z) > 1e-15 else 0.0
            Ey_poly = Ey_rot / pot_z if np.abs(pot_z) > 1e-15 else 0.0

        d_Emag_dz_rot = (
            Ex_rot * pot_z_deriv * Ex_poly + Ey_rot * pot_z_deriv * Ey_poly
        ) * electric_field_inverse

        # 10) Calculate Stark force: F = -dV/dE * ∇|E|
        stark_deriv = self._stark_potential_derivative(electric_field)

        # Force components in rotated frame
        Fx_rot = -stark_deriv * d_Emag_dx_rot
        Fy_rot = -stark_deriv * d_Emag_dy_rot
        Fz_rot = -stark_deriv * d_Emag_dz_rot

        # 11) Rotate forces back to lab frame using inverse rotation R_x(-tilt)
        # For rotation around x-axis:
        #   F_x_lab = F_x_rot
        #   F_y_lab = F_y_rot * cos(tilt) + F_z_rot * sin(tilt)
        #   F_z_lab = -F_y_rot * sin(tilt) + F_z_rot * cos(tilt)
        Fx_lab = Fx_rot
        Fy_lab = Fy_rot * self._cos_tilt + Fz_rot * self._sin_tilt
        Fz_lab = -Fy_rot * self._sin_tilt + Fz_rot * self._cos_tilt

        return Fx_lab, Fy_lab, Fz_lab

    def force_fast_scalar(
        self, t: float, x: float, y: float, z: float
    ) -> tuple[float, float, float]:
        """
        Compute Stark force using JIT-compiled numba functions for optimal performance.

        This method dispatches to different implementations based on whether the lens
        has a tilt angle, avoiding unnecessary coordinate transformations when not needed.

        Parameters:
            t: Time (kept for interface compatibility, unused)
            x, y, z: Position coordinates in lab frame (meters)

        Returns:
            Tuple of (Fx, Fy, Fz) force components in lab frame (Newtons)
        """
        # 1) Transform coordinates to lens frame to evaluate potential_z
        _x, _y, _z = self.coordinate_transformation(x, y, z)
        pot_z = self.potential_z(_z)

        # 2) Dispatch to appropriate JIT-compiled function based on tilt
        if abs(self._sin_tilt) < 1e-12:
            # No tilt: use simplified version without rotation overhead
            return _force_eql_poly_scalar(
                x,
                y,
                self.x0,
                self.y0,
                pot_z,
                self.Ex.coeffs,
                self.Ey.coeffs,
                self.Ex_x.coeffs,
                self.Ex_y.coeffs,
                self.Ey_x.coeffs,
                self.Ey_y.coeffs,
                self._stark_deriv_coef,
            )
        else:
            # With tilt: use full transformation including rotation
            return _force_eql_poly_scalar_tilt(
                x,
                y,
                z,
                self.x0,
                self.y0,
                self._cos_tilt,
                self._sin_tilt,
                pot_z,
                self.Ex.coeffs,
                self.Ey.coeffs,
                self.Ex_x.coeffs,
                self.Ex_y.coeffs,
                self.Ey_x.coeffs,
                self.Ey_y.coeffs,
                self._stark_deriv_coef,
            )


class MagnetostaticHexapoleLens(ODESection):
    """
    Magnetic Hexapole Lens class.

    Attributes:
        name (str): Name of the magnetic hexapole lens.
        objects (List[Any]): Objects inside the section that particles can collide with.
        start (float): Start of the section in z [m].
        stop (float): End of the section in z [m].
        particle (Particle): Particle interacting with the lens.
        Rin (float): Inner radius of the lens [m].
        Rout (float): Outer radius of the lens [m].
        M (int): Number of magnet sections.
        n (int): Number of poles (e.g., n=3 for hexapole).
        save_collisions (Optional[bool]): Whether to save the coordinates and velocities of collisions in this section.
        remanence (float): Remanent field of the magnet material [T], B0 below. Default 1 T.

    The magnetic field can be expressed as:
        Br = Bar * cos(3ϕ) * (r/Rin)**2
        Bϕ = -Bar * sin(3ϕ) * (r/Rin)**2
        Bz = 0
    From Manipulating beams of paramagnetic atoms and molecules using
    inhomogeneous magnetic fields (Progress in Nuclear Magnetic Resonance Spectroscopy,
    Volumes 120-121, https://doi.org/10.1016/j.pnmrs.2020.08.002)
    where Bar is given by:
        B0 * (n/(n-1)) * cos(π/M)**n * sin(2π/M)/(nπ/M) * (1-(Rin/Rout)**(n-1))
        if n > 1 or
        B0 * sin(2π/M)/(2π/M) * ln(Rout/Rin)
        if n = 1
    Here n is a measure for how many poles (Hexapole has n=3), M is the number of
    magnet sections, Rin is the inner radius, Rout the outer radius and B0 is the
    remanence of the magnet material.
    Expression from Eq 5 a/b from Application of permanent magnets in accelerators
    and electron storage rings (Journal of Applied Physics 57, 3605 (1985)).
    https://doi.org/10.1063/1.335021

    Converting to cartesian coordinates:
        r = sqrt(x**2 + y**2)
        ϕ = arctan2(y,x)
        sin(ϕ) = y/r
        cos(ϕ) = x/r
        sin(3ϕ) = 3*sin(ϕ)*cos(ϕ)**2 - sin(ϕ)**3
        cos(3ϕ) = cos(ϕ)**3 - 3*sin(ϕ)**2 * cos(ϕ)
        Bx = cos(ϕ)*Br - sin(ϕ)*Bϕ
        By = sin(ϕ)*Br + cos(ϕ)*Bϕ
        Bz = Bz

    Using sympy:
    ```Python
    import sympy as smp
    r, ϕ, Bar, Rin, x, y, μx, μy = smp.symbols("r ϕ Bar Rin x y μx μy")

    # substitutions
    subsine = [(smp.sin(ϕ), y/r), (smp.cos(ϕ), x/r)]
    subr = [(r, smp.sqrt(x**2 + y**2))]
    subsine3 = [
        (smp.sin(3*ϕ), 3*smp.sin(ϕ)*smp.cos(ϕ)**2 - smp.sin(ϕ)**3),
        (smp.cos(3*ϕ), smp.cos(ϕ)**3 - 3*smp.sin(ϕ)**2*smp.cos(ϕ))
    ]

    Br = Bar * smp.cos(3*ϕ) * (r/Rin)**2
    Bϕ = -Bar * smp.sin(3*ϕ) * (r/Rin)**2
    Bx = smp.cos(ϕ) * Br - smp.sin(ϕ)*Bϕ
    By = smp.sin(ϕ) * Br + smp.cos(ϕ)*Bϕ

    Bx = Bx.subs(subsine3 + subsine + subr).simplify()
    By = By.subs(subsine3 + subsine + subr).simplify()

    dBx = smp.sqrt(smp.diff(Bx,x)**2 + smp.diff(By,x)**2).simplify()
    dBy = smp.sqrt(smp.diff(Bx,y)**2 + smp.diff(By,y)**2).simplify()

    fx = (x/r * dBx).subs(subr).simplify() * -μx
    fy = (y/r * dBy).subs(subr).simplify() * -μy

    ```

    """

    def __init__(
        self,
        name: str,
        objects: List[Any],
        start: float,
        stop: float,
        particle: Particle,
        Rin: float,
        Rout: float,
        M: int,  # nr of blocks in the magnet
        n: int = 3,  # n = 2 -> quadrupole; n = 3 -> hexapole
        save_collisions: Optional[bool] = False,
        remanence: float = 1.0,
    ) -> None:
        self.name = name
        self.objects = objects
        self.start = start
        self.stop = stop
        self.particle = particle

        self.Rin = Rin
        self.Rout = Rout
        self.n = n
        self.M = M
        self.save_collisions = bool(save_collisions)
        self.remanence = remanence
        self._magnetic_field_aperture_radius()

    @overload
    def force(
        self, t: float, x: float, y: float, z: float
    ) -> Tuple[float, float, float]: ...

    @overload
    def force(
        self,
        t: float,
        x: npt.NDArray[np.float64],
        y: npt.NDArray[np.float64],
        z: npt.NDArray[np.float64],
    ) -> Tuple[
        npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]
    ]: ...

    def force(
        self,
        t,
        x,
        y,
        z,
    ):
        """
        Calculate the force at x,y,z

        The magnetic force on the dipole is given by F = ∇(μ⋅B).

        Args:
            t (float): time [s]
            x (Union[NDArray[np.float64], float]): x coordinate(s) [m]
            y (Union[NDArray[np.float64], float]): y coordinate(s) [m]
            z (Union[NDArray[np.float64], float]): z coordinate(s) [m]

        Returns:
            List: force in x, y and z
        """
        # μ points in the direction of B for a sufficiently large field (e.g. in the
        # hexapole), so μ points along x/r, y/r, 0

        # |B| = Bar * (r / Rin)**(n - 1), so F = -μ * (n - 1) * Bar * r**(n - 3) / Rin**(n - 1) * (x, y)
        n = self.n
        scale = -(n - 1) * self.Bar / self.Rin ** (n - 1) * self.particle.magnetic_moment
        if n == 1:
            scale = 0.0
        elif n != 3:
            r = np.hypot(x, y)
            # The direction is undefined on the axis, where the force is set to 0
            scale = scale * np.where(r > 0, r, np.inf if n < 3 else 0.0) ** (n - 3)
        fx = scale * x
        fy = scale * y
        fz = fx * 0.0
        return (fx, fy, fz)

    def _magnetic_field_aperture_radius(self) -> None:
        """
        Expression from Eq 5 a/b from Application of permanent magnets in accelerators
        and electron storage rings (Journal of Applied Physics 57, 3605 (1985)).
        https://doi.org/10.1063/1.335021
        """
        Br = self.remanence
        n, M = self.n, self.M
        Rin, Rout = self.Rin, self.Rout
        if self.n > 1:
            self.Bar: float = (
                Br
                * (n / (n - 1))
                * np.cos(np.pi / M) ** n
                * (np.sin(n * np.pi / M) / (n * np.pi / M))
                * (1 - (Rin / Rout) ** (n - 1))
            )
        elif self.n == 1:
            self.Bar = Br * np.sin(2 * np.pi / M) / (2 * np.pi / M) * np.log(Rout / Rin)

    def magnetic_field_cylindrical(
        self,
        r: NDArray_or_Float,
        ϕ: NDArray_or_Float,
        z: NDArray_or_Float,
    ) -> Tuple[NDArray_or_Float, NDArray_or_Float, NDArray_or_Float]:
        n = self.n
        Br = self.Bar * np.cos(n * ϕ) * (r / self.Rin) ** (n - 1)
        Bϕ = -self.Bar * np.sin(n * ϕ) * (r / self.Rin) ** (n - 1)
        Bz = Br * 0.0
        return (Br, Bϕ, Bz)

    def magnetic_field_cartesian(
        self,
        x: NDArray_or_Float,
        y: NDArray_or_Float,
        z: NDArray_or_Float,
    ) -> Tuple[NDArray_or_Float, NDArray_or_Float, NDArray_or_Float]:
        r = np.sqrt(x**2 + y**2)
        ϕ = np.arctan2(y, x)
        Br, Bϕ, Bz = self.magnetic_field_cylindrical(r, ϕ, z)
        Bx = np.cos(ϕ) * Br - np.sin(ϕ) * Bϕ
        By = np.sin(ϕ) * Br + np.cos(ϕ) * Bϕ
        Bz = Bx * 0.0
        return (Bx, By, Bz)


@dataclass
class BeamlineObject:
    """
    Base class for objects within the beamline.

    Attributes:
        x (float): x-coordinate of the object [m].
        y (float): y-coordinate of the object [m].
        z (float): z-coordinate of the object [m].
    """

    x: float
    y: float
    z: float

    def check_in_bounds(self, start: float, stop: float) -> bool:
        """
        Check if the aperture is within the specified bounds

        Args:
            start (float): start coordinate in z [m]
            stop (float): stop coordinate in z [m]

        Returns:
            bool: True if within bounds, else False
        """
        return (self.z >= start) & (self.z <= stop)

    def get_acceptance(
        self,
        start: Coordinates,
        stop: Coordinates,
        vels: Velocities,
        acceleration: Acceleration,
    ) -> npt.NDArray[np.bool_]:
        raise NotImplementedError

    def collision_event_function(self, x: float, y: float, z: float) -> float:
        raise NotImplementedError


@dataclass
class CircularAperture(BeamlineObject):
    """
    Represents a circular aperture.

    Attributes:
        x (float): x-coordinate of the aperture center [m].
        y (float): y-coordinate of the aperture center [m].
        z (float): z-coordinate of the aperture center [m].
        r (float): Radius of the aperture [m].
    """

    r: float

    @property
    def z_stop(self):
        return self.z

    def get_acceptance(
        self,
        start: Coordinates,
        stop: Coordinates,
        vels: Velocities,
        acceleration: Acceleration,
    ) -> npt.NDArray[np.bool_]:
        """
        check if the supplied coordinates are within the aperture

        Args:
            coords (Coordinates): coordinates to check

        Returns:
            np.ndarray: boolean array where True indicates coordinates are within the
            aperture
        """
        assert np.allclose(stop.z, self.z), (
            "supplied coordinates not at location of aperture"
        )
        return (stop.x - self.x) ** 2 + (stop.y - self.y) ** 2 <= self.r**2

    def collision_event_function(self, x: float, y: float, z: float) -> float:
        return (x - self.x) + (y - self.y) + (z - self.z)


@dataclass
class RectangularAperture(BeamlineObject):
    """
    Represents a rectangular aperture.

    Attributes:
        x (float): x-coordinate of the aperture center [m].
        y (float): y-coordinate of the aperture center [m].
        z (float): z-coordinate of the aperture center [m].
        wx (float): Width of the aperture along the x-axis [m].
        wy (float): Height of the aperture along the y-axis [m].
    """

    wx: float
    wy: float

    @property
    def z_stop(self):
        return self.z

    def get_acceptance(
        self,
        start: Coordinates,
        stop: Coordinates,
        vels: Velocities,
        acceleration: Acceleration,
    ) -> npt.NDArray[np.bool_]:
        """
        check if the supplied coordinates are within the aperture

        Args:
            coords (Coordinates): coordinates to check

        Returns:
            np.ndarray: boolean array where True indicates coordinates are within the
            aperture
        """
        assert np.allclose(stop.z, self.z), (
            "supplied coordinates not at location of aperture"
        )
        return (np.abs((stop.x - self.x)) <= self.wx / 2) & (
            np.abs((stop.y - self.y)) <= self.wy / 2
        )

    def collision_event_function(self, x: float, y: float, z: float) -> float:
        x_factor = 0 if (x >= self.x - self.wx / 2 and x <= self.x + self.wx / 2) else 1
        y_factor = 0 if (y >= self.y - self.wy / 2 and y <= self.y + self.wy / 2) else 1
        return z - self.z + x_factor + y_factor


@dataclass
class RectangularApertureFinite(BeamlineObject):
    """
    Represents a rectangular aperture with finite plate dimensions.

    Attributes:
        x (float): x-coordinate of the aperture center [m].
        y (float): y-coordinate of the aperture center [m].
        z (float): z-coordinate of the aperture center [m].
        wx (float): Width of the aperture along the x-axis [m].
        wy (float): Height of the aperture along the y-axis [m].
        wxp (float): Width of the plate containing the aperture [m].
        wyp (float): Height of the plate containing the aperture [m].
    """

    wx: float
    wy: float
    wxp: float
    wyp: float

    @property
    def z_stop(self):
        return self.z

    def get_acceptance(
        self,
        start: Coordinates,
        stop: Coordinates,
        vels: Velocities,
        acceleration: Acceleration,
    ) -> npt.NDArray[np.bool_]:
        """
        check if the supplied coordinates are within the aperture

        Args:
            start (Coordinates): start coordinates
            stop (Coordinates): stop coordinates
            vels (Velocities): velocities of the particles
            force (Force): force acting on the particles

        Returns:
            np.ndarray: boolean array where True indicates coordinates are within the
            aperture
        """
        assert np.allclose(stop.z, self.z), (
            "supplied coordinates not at location of aperture"
        )
        inside_aperture = (np.abs((stop.x - self.x)) <= self.wx / 2) & (
            np.abs((stop.y - self.y)) <= self.wy / 2
        )
        outside_plate = (np.abs((stop.x - self.x)) >= self.wxp / 2) | (
            np.abs((stop.y - self.y)) >= self.wyp / 2
        )
        return inside_aperture | outside_plate

    def collision_event_function(self, x: float, y: float, z: float) -> float:
        inside_aperture_x = (x >= self.x - self.wx / 2) and (x <= self.x + self.wx / 2)
        outside_plate_x = (x >= self.x + self.wxp / 2) or (x <= self.x - self.wxp / 2)
        inside_aperture_y = (y >= self.y - self.wy / 2) and (y <= self.y + self.wy / 2)
        outside_plate_y = (y >= self.y + self.wyp / 2) or (y <= self.y - self.wyp / 2)
        x_factor = 0 if inside_aperture_x or outside_plate_x else 1
        y_factor = 0 if inside_aperture_y or outside_plate_y else 1
        return z - self.z + x_factor + y_factor


@dataclass
class PlateElectrodes(BeamlineObject):
    """
    Represents a pair of plate electrodes.

    Attributes:
        x (float): x-coordinate of the electrode center [m].
        y (float): y-coordinate of the electrode center [m].
        z (float): z-coordinate of the electrode center [m].
        length (float): Length of the electrodes along the z-axis [m].
        width (float): Width of the electrodes along the y-axis [m].
        separation (float): Separation distance between the electrodes [m].
    """

    x: float
    y: float
    z: float
    length: float
    width: float
    separation: float

    @property
    def z_stop(self) -> float:
        return self.z + self.length

    def check_in_bounds(self, start: float, stop: float) -> bool:
        return self.z >= start and self.z + self.length <= stop

    def get_acceptance(
        self,
        start: Coordinates,
        stop: Coordinates,
        vels: Velocities,
        acceleration: Acceleration,
    ) -> npt.NDArray[np.bool_]:
        m, _, _ = self.get_collisions(start, stop, vels, acceleration)
        return ~m

    def get_collisions(
        self,
        start: Coordinates,
        stop: Coordinates,
        vels: Velocities,
        acceleration: Acceleration,
    ) -> Tuple[npt.NDArray[np.bool_], Coordinates, Velocities]:
        """
        Calculate collisions with the plate electrodes.

        Args:
            start (Coordinates): Start coordinates of the particles.
            stop (Coordinates): Stop coordinates of the particles.
            vels (Velocities): Velocities of the particles.
            acceleration (Acceleration): Acceleration acting on the particles.

        Returns:
            Tuple[npt.NDArray[np.bool_], Coordinates, Velocities]:
                - Boolean array indicating collisions.
                - Coordinates of collisions.
                - Velocities at collisions.
        """
        # A particle can cross either plate face, and with a transverse force it can
        # turn around and cross the same face twice. Take the earliest crossing
        # within the plate footprint.
        t_hit = np.full(start.x.shape, np.nan)
        for face in (self.x + self.separation / 2, self.x - self.separation / 2):
            for t in self._crossing_times(face - start.x, vels.vx, acceleration.ax):
                x, _ = propagate_ballistic(t, start, vels, acceleration)
                within = (self.z <= x.z) & (x.z <= self.z + self.length)
                within &= abs(x.y - self.y) <= self.width / 2
                t_hit = np.fmin(t_hit, np.where(within, t, np.nan))

        mask = ~np.isnan(t_hit)
        x, v = propagate_ballistic(t_hit, start, vels, acceleration)
        return mask, x.get_masked(mask), v.get_masked(mask)

    @staticmethod
    def _crossing_times(
        dx: npt.NDArray[np.float64], v: npt.NDArray[np.float64], a: float
    ) -> List[npt.NDArray[np.float64]]:
        """All times at which `dx` is covered, NaN where not reached."""
        with np.errstate(divide="ignore", invalid="ignore"):
            if a == 0:
                times = [dx / v]
            else:
                root = np.sqrt(v**2 + 2 * a * dx)
                times = [(-v + root) / a, (-v - root) / a]
        return [np.where(np.isfinite(t) & (t >= 0), t, np.nan) for t in times]

    def wall_depths(self, x: float, y: float) -> Tuple[float, float]:
        """
        Depth past the inner faces and past the side edges [m], ignoring z.

        A particle is inside a plate if both are positive. The plates have no
        outer x boundary, since their thickness is not specified.
        """
        return (
            abs(x - self.x) - self.separation / 2,
            self.width / 2 - abs(y - self.y),
        )

    def collision_event_function(self, x: float, y: float, z: float) -> float:
        """
        Calculate the collision event function for a particle.

        Args:
            x (float): x-coordinate of the particle [m].
            y (float): y-coordinate of the particle [m].
            z (float): z-coordinate of the particle [m].

        Returns:
            float: Positive inside a plate, negative outside both plates [m].
        """
        return min(*self.wall_depths(x, y), z - self.z, self.z_stop - z)


@dataclass
class Bore(BeamlineObject):
    """
    Cylindrical bore.

    Attributes:
        x (float): x-coordinate of the bore center [m].
        y (float): y-coordinate of the bore center [m].
        z (float): z-coordinate of the bore start [m].
        length (float): Length of the bore along the z-axis [m].
        radius (float): Radius of the bore [m].
    """

    x: float
    y: float
    z: float
    length: float
    radius: float

    @property
    def z_stop(self) -> float:
        """
        Calculate the z-coordinate of the bore's end.

        Returns:
            float: z-coordinate of the bore's end [m].
        """
        return self.z + self.length

    def check_in_bounds(
        self, start: float, stop: float, rel_tol: float = 1e-9, abs_tol: float = 0.0
    ) -> bool:
        """
        Check if the bore is within the specified z-coordinate bounds.

        Args:
            start (float): Start coordinate in z [m].
            stop (float): Stop coordinate in z [m].
            rel_tol (float): Relative tolerance for boundary checks.
            abs_tol (float): Absolute tolerance for boundary checks.

        Returns:
            bool: True if the bore is within bounds, False otherwise.
        """
        return (
            math.isclose(self.z, start, rel_tol=rel_tol, abs_tol=abs_tol)
            or self.z > start
        ) and (
            math.isclose(self.z + self.length, stop, rel_tol=rel_tol, abs_tol=abs_tol)
            or self.z + self.length < stop
        )

    def check_in_bounds_vectorized(
        self,
        x: npt.NDArray[np.float64],
        y: npt.NDArray[np.float64],
        z: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.bool_]:
        inside = ((x - self.x) ** 2 + (y - self.y) ** 2) <= self.radius**2
        return inside | (z < self.z) | (z > self.z_stop)

    def get_acceptance(
        self,
        start: Coordinates,
        stop: Coordinates,
        vels: Velocities,
        acceleration: Acceleration,
    ) -> npt.NDArray[np.bool_]:
        """
        Determine which particles pass through the bore without collision.

        Args:
            start (Coordinates): Start coordinates of the particles.
            stop (Coordinates): Stop coordinates of the particles.
            vels (Velocities): Velocities of the particles.
            acceleration (Acceleration): Acceleration acting on the particles.

        Returns:
            npt.NDArray[np.bool_]: Boolean array indicating particle acceptance.
        """
        mask_z = (stop.z >= self.z) & (stop.z <= self.z + self.length)
        mask_r = ((stop.x - self.x) ** 2 + (stop.y - self.y) ** 2) > self.radius**2
        accept_array = np.ones(stop.x.shape, dtype=np.bool_)
        accept_array[mask_z & mask_r] = False
        return accept_array

    def wall_depths(self, x: float, y: float) -> Tuple[float]:
        """Positive if outside the bore radius, ignoring z."""
        return (self.collision_event_function(x, y, self.z),)

    def collision_event_function(self, x: float, y: float, z: float) -> float:
        """
        Calculate the collision event function for a particle.

        Args:
            x (float): x-coordinate of the particle [m].
            y (float): y-coordinate of the particle [m].
            z (float): z-coordinate of the particle [m].

        Returns:
            float: Value of the collision event function.
        """
        # r = np.sqrt((x - self.x) ** 2 + (y - self.y) ** 2)

        # z_factor for checking if z coordinates are within the bore
        # z_factor = int(not bounds_check_tolerance(z, self.z, self.z + self.length))

        # return r - self.radius  # + z_factor
        r2 = (x - self.x) ** 2 + (y - self.y) ** 2
        return r2 - self.radius**2

    def get_collisions_linear(
        self,
        start: Coordinates,
        stop: Coordinates,
        vels: Velocities,
        acc: Acceleration,
        w: Tuple[float, float, float],  # (ω,ω,0)
        trap_center: Tuple[float, float],  # (sx,sy)
        *,
        scan_fraction: int = 64,  # bracket step = T/scan_fraction
    ) -> Tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64], Coordinates, Velocities]:
        """
        Calculate collisions for particles moving linearly through the bore.

        Args:
            start (Coordinates): Start coordinates of the particles.
            stop (Coordinates): Stop coordinates of the particles.
            vels (Velocities): Velocities of the particles.
            acc (Acceleration): Acceleration acting on the particles.
            w (Tuple[float, float, float]): Angular frequencies (ω, ω, 0).
            trap_center (Tuple[float, float]): Center of the trap (sx, sy).
            scan_fraction (int, optional): Fraction of the period for bracketing steps. Defaults to 8.

        Returns:
            Tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64], Coordinates, Velocities]:
                - Boolean array indicating collisions.
                - Array of collision times.
                - Coordinates of collisions.
                - Velocities at collisions.
        """
        # ---------- unpack arrays ------------------------------------------
        x0, y0, z0 = map(np.asarray, (start.x, start.y, start.z))
        vx0, vy0, vz0 = map(np.asarray, (vels.vx, vels.vy, vels.vz))
        z_goal = np.asarray(stop.z) if np.ndim(stop.z) else np.full_like(z0, stop.z)
        N = x0.size
        ω = w[0]
        if not (np.allclose(w[0], w[1]) and w[2] == 0 and ω > 0):
            raise ValueError(f"need isotropic trap with w=(ω,ω,0) and ω>0, w = {w}")

        # cylinder axis (broadcast scalars)
        cx = np.asarray(self.x) if np.ndim(self.x) else np.full(N, self.x)
        cy = np.asarray(self.y) if np.ndim(self.y) else np.full(N, self.y)

        # spring centre
        sx, sy = trap_center
        sx = np.asarray(sx) if np.ndim(sx) else np.full(N, sx)
        sy = np.asarray(sy) if np.ndim(sy) else np.full(N, sy)

        # static shift = trap centre + const-force offset
        ox = sx + acc.ax / ω**2
        oy = sy + acc.ay / ω**2

        # coefficients in cylinder frame   R(t)=C+ A cos + B sin
        Cx, Cy = ox - cx, oy - cy
        Ax, Ay = x0 - ox, y0 - oy
        Bx, By = vx0 / ω, vy0 / ω

        R = float(self.radius)
        R2 = R * R
        az = acc.az
        T = 2 * math.pi / ω  # full period
        dt = T / scan_fraction  # safe bracket step  (π/32ω default)

        # ---------- flight time to stop.z  ---------------------------------
        dz = z_goal - z0
        if abs(az) < 1e-14:
            with np.errstate(divide="ignore", invalid="ignore"):
                t_end = dz / vz0
        else:
            a, b, c = 0.5 * az, vz0, -dz
            disc = b * b - 4 * a * c
            disc[disc < 0] = 0
            rt = np.sqrt(disc)
            t1, t2 = (-b - rt) / (2 * a), (-b + rt) / (2 * a)
            t_end = np.where(dz >= 0, np.maximum(t1, t2), np.minimum(t1, t2))
        valid = (t_end > 0) & np.isfinite(t_end)

        # ---------- outputs -------------------------------------------------
        hit = np.zeros(N, bool)
        t_hit = np.full(N, np.nan)
        xh = np.full(N, np.nan)
        yh = np.full(N, np.nan)
        zh = np.full(N, np.nan)
        vxh = np.full(N, np.nan)
        vyh = np.full(N, np.nan)
        vzh = np.full(N, np.nan)

        if not valid.any():  # nothing moves forward
            return hit, t_hit, Coordinates(xh, yh, zh), Velocities(vxh, vyh, vzh)

        survivors = np.where(valid)[0]

        # ===== loop over survivors =========================================
        for i in survivors:
            # ----- exact peak radius (isotropic) ---------------------------
            AA, BB, AB = (
                Ax[i] ** 2 + Ay[i] ** 2,
                Bx[i] ** 2 + By[i] ** 2,
                Ax[i] * Bx[i] + Ay[i] * By[i],
            )
            amp = math.sqrt(0.5 * (AA + BB) + 0.5 * math.hypot(AA - BB, 2 * AB))
            if math.hypot(Cx[i], Cy[i]) + amp < R - 1e-9:
                continue  # geometrically impossible

            # analytic x,y in cylinder frame
            def xy(t):
                Cθ, Sθ = math.cos(ω * t), math.sin(ω * t)
                return (
                    Cx[i] + Ax[i] * Cθ + Bx[i] * Sθ,
                    Cy[i] + Ay[i] * Cθ + By[i] * Sθ,
                )

            def f(t: float) -> float:
                x_rel, y_rel = xy(t)
                return x_rel * x_rel + y_rel * y_rel - R2

            # starts outside?
            if f(0.0) > 0:
                hit[i] = True
                t_hit[i] = 0.0
                xh[i] = x0[i]
                yh[i] = y0[i]
                zh[i] = z0[i]
                vxh[i] = vx0[i]
                vyh[i] = vy0[i]
                vzh[i] = vz0[i]
                continue

            # ----- bracket first root with step dt -------------------------
            grid = np.linspace(0.0, t_end[i], math.ceil(t_end[i] / dt) + 1)
            x_rel = Cx[i] + Ax[i] * np.cos(ω * grid) + Bx[i] * np.sin(ω * grid)
            y_rel = Cy[i] + Ay[i] * np.cos(ω * grid) + By[i] * np.sin(ω * grid)
            values = x_rel * x_rel + y_rel * y_rel - R2

            # A peak between samples exceeds the nearest sample by at most this much
            offset = math.hypot(Cx[i], Cy[i])
            margin = 0.5 * (ω * dt) ** 2 * (2 * amp * amp + offset * amp)
            bracket = None
            for k in np.flatnonzero(values > -margin):
                lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, grid.size - 1)]
                if values[k] > 0:
                    bracket = (lo, grid[k])
                    break
                if values[k] < values[max(k - 1, 0) : k + 2].max():
                    continue  # the peak is closer to a neighbouring sample
                peak = minimize_scalar(
                    lambda t: -f(t),
                    bounds=(lo, hi),
                    method="bounded",
                    options={"xatol": 1e-9 * dt},
                )
                if peak.fun < 0:
                    bracket = (lo, float(peak.x))
                    break
            if bracket is None:  # never crosses
                continue
            a, b = bracket

            # ----- Brent root ----------------------------------------------
            MAX_ITER = 60
            t0 = brentq(f, a, b, xtol=1e-12, rtol=1e-10, maxiter=MAX_ITER)

            # Position & velocity at impact
            xr, yr = xy(t0)
            if abs(math.hypot(xr, yr) - R) > 1e-8:  # 10 nm tolerance
                continue

            hit[i] = True
            t_hit[i] = t0
            xh[i] = cx[i] + xr
            yh[i] = cy[i] + yr
            zh[i] = z0[i] + vz0[i] * t0 + 0.5 * az * t0 * t0
            vxh[i] = -ω * Ax[i] * math.sin(ω * t0) + ω * Bx[i] * math.cos(ω * t0)
            vyh[i] = -ω * Ay[i] * math.sin(ω * t0) + ω * By[i] * math.cos(ω * t0)
            vzh[i] = vz0[i] + az * t0

        return hit, t_hit, Coordinates(xh, yh, zh), Velocities(vxh, vyh, vzh)
