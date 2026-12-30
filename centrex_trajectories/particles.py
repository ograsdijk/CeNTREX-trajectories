import math
from abc import ABC
from dataclasses import dataclass

from scipy.constants import atomic_mass

__all__ = ["Particle", "TlF", "BaF"]

# Isotope masses in atomic mass units, from the 2020 atomic mass evaluation (AME2020)
_MASS_205TL = 204.9744275
_MASS_137BA = 136.9058272
_MASS_19F = 18.9984032


@dataclass
class Particle(ABC):
    mass: float
    magnetic_moment: float = math.nan


@dataclass
class TlF(Particle):
    """205Tl19F"""

    mass: float = (_MASS_205TL + _MASS_19F) * atomic_mass  # mass in kg


@dataclass
class BaF(Particle):
    """137Ba19F"""

    mass: float = (_MASS_137BA + _MASS_19F) * atomic_mass  # mass in kg
    magnetic_moment: float = 9.274e-24  # magnetic moment in J/T
