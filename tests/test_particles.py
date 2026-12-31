import pytest

from centrex_trajectories.particles import BaF, TlF

ATOMIC_MASS = 1.66053906892e-27


def test_default_masses_are_isotope_masses():
    assert TlF().isotope == 205 and BaF().isotope == 137
    assert TlF().mass == pytest.approx((204.9744 + 18.9984) * ATOMIC_MASS, rel=1e-6)
    assert BaF().mass == pytest.approx((136.9058 + 18.9984) * ATOMIC_MASS, rel=1e-6)


def test_isotope_and_mass_can_be_chosen():
    assert TlF(isotope=203).mass == pytest.approx((202.9723 + 18.9984) * ATOMIC_MASS, rel=1e-6)
    assert TlF(mass=1e-25).mass == 1e-25 and TlF(mass=1e-25).isotope is None
    with pytest.raises(ValueError, match="isotope"):
        TlF(isotope=204)
    with pytest.raises(ValueError, match="does not match"):
        TlF(mass=1e-25, isotope=203)
