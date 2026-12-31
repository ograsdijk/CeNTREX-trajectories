import math
from abc import ABC
from dataclasses import dataclass
from typing import ClassVar, Dict, Optional

__all__ = ["Particle", "TlF", "BaF"]

# Atomic mass unit in kg, CODATA 2022
_ATOMIC_MASS_UNIT = 1.66053906892e-27

# Atomic masses in atomic mass units, from the 2020 atomic mass evaluation (AME2020)
_MASS_19F = 18.998403162
_MASSES_TL = {203: 202.972344098, 205: 204.974427318}
_MASSES_BA = {
    130: 129.906326002,
    132: 131.905061231,
    134: 133.904508249,
    135: 134.905688447,
    136: 135.904575800,
    137: 136.905827207,
    138: 137.905247059,
}


@dataclass
class Particle(ABC):
    mass: float
    magnetic_moment: float = math.nan


@dataclass
class _Fluoride(Particle):
    """
    Metal fluoride (with 19F) whose mass in kg follows from the metal isotope.

    Passing `mass` sets the mass directly; `isotope` is then None.
    """

    mass: float = None  # type: ignore[assignment]  # set in __post_init__
    isotope: Optional[int] = None

    _metal_masses: ClassVar[Dict[int, float]] = {}
    _default_isotope: ClassVar[int]

    def __post_init__(self) -> None:
        if self.isotope is None:
            if self.mass is not None:
                return
            self.isotope = self._default_isotope
        name = type(self).__name__
        if self.isotope not in self._metal_masses:
            raise ValueError(
                f"Unknown {name} isotope {self.isotope!r}, "
                f"choose from {sorted(self._metal_masses)}"
            )
        mass = (self._metal_masses[self.isotope] + _MASS_19F) * _ATOMIC_MASS_UNIT
        if self.mass is not None and self.mass != mass:
            raise ValueError(
                f"{name} mass {self.mass} kg does not match isotope {self.isotope}; "
                "pass either mass or isotope"
            )
        self.mass = mass


@dataclass
class TlF(_Fluoride):
    """TlF with thallium isotope 205 (default) or 203."""

    _metal_masses: ClassVar[Dict[int, float]] = _MASSES_TL
    _default_isotope: ClassVar[int] = 205


@dataclass
class BaF(_Fluoride):
    """BaF with barium isotope 137 (default), 130, 132, 134, 135, 136 or 138."""

    magnetic_moment: float = 9.274e-24  # magnetic moment in J/T

    _metal_masses: ClassVar[Dict[int, float]] = _MASSES_BA
    _default_isotope: ClassVar[int] = 137
