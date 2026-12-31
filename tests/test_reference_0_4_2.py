"""Compare with results saved from 0.4.2, the last release with the old API."""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from centrex_trajectories.differentiable import (  # noqa: E402
    CircularAperture,
    DoubleRichardsProfile,
    Gravity,
    HarmonicForce,
    MagneticHexapole,
    PolynomialElectrostaticLens,
    RectangularAperture,
    Segment,
    StarkQuadrupole,
    propagate_z,
    propagate_z_hard,
)
from centrex_trajectories.lens_data import lens_coeffs_default  # noqa: E402
from centrex_trajectories.particles import BaF, TlF  # noqa: E402
from centrex_trajectories.utils import (  # noqa: E402
    double_richards_symmetric,
    fit_stark_potential,
)
from centrex_trajectories.volume_geometry import Bore, PlateElectrodes  # noqa: E402

REFERENCE = json.loads(
    Path(__file__).with_name("data").joinpath("reference_0_4_2.json").read_text(encoding="utf-8")
)
PROFILE = REFERENCE["profile"]


def polynomial_lens(middle):
    profile = DoubleRichardsProfile(**PROFILE)
    return PolynomialElectrostaticLens(
        30e3, lens_coeffs_default, TlF().mass, potential_z=lambda z: profile(z - middle)
    )


def hexapole(n=3, remanence=1.0):
    return MagneticHexapole.from_geometry(
        0.015, 0.05, 12, BaF().magnetic_moment, BaF().mass, n=n, remanence=remanence
    )


def test_masses_and_lens_data():
    assert TlF().mass == REFERENCE["mass"]["TlF"]
    assert BaF().mass == REFERENCE["mass"]["BaF"]
    assert BaF().magnetic_moment == REFERENCE["mass"]["BaF_moment"]
    np.testing.assert_array_equal(lens_coeffs_default, REFERENCE["lens_coeffs_default"])


def test_numpy_helpers():
    z = np.linspace(-0.4, 0.4, 41)
    np.testing.assert_allclose(
        double_richards_symmetric(z, **PROFILE), REFERENCE["double_richards"], rtol=1e-13, atol=1e-13
    )
    fit = REFERENCE["stark_fit"]
    np.testing.assert_allclose(
        fit_stark_potential(np.array(fit["field"]), np.array(fit["energy"]), 6),
        fit["coefficients"], rtol=1e-6, atol=1e-45,
    )


@pytest.mark.parametrize("name", REFERENCE["acceleration"])
def test_accelerations(name):
    forces = {
        "stark": lambda: StarkQuadrupole(30e3, 0.022, TlF().mass),
        "stark_tilted": lambda: StarkQuadrupole(
            30e3, 0.022, TlF().mass, center=(1e-3, -2e-3), tilt=0.02
        ),
        "polynomial": lambda: polynomial_lens(0.3),
    }
    force = forces[name]() if name in forces else hexapole(int(name[-1]), 1.3)
    points = torch.tensor(REFERENCE["points"], dtype=torch.float64)
    state = torch.cat((points, torch.ones_like(points)), dim=1)
    expected = torch.tensor(REFERENCE["acceleration"][name], dtype=torch.float64)
    actual = force.acceleration(torch.zeros(len(points), dtype=torch.float64), state)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-9)


GRAVITY = Gravity((0.0, -REFERENCE["gravity"], 0.0))
BEAMLINES = {
    "drift": lambda: (1.4, dict(
        forces=(GRAVITY,),
        apertures=(
            CircularAperture(0.2, 9e-3, (1e-3, 0.0)),
            RectangularAperture(1.3, 0.018, 0.02, (0.0, -1e-3)),
        ),
        volumes=(
            Bore(0.0, 1e-3, 0.4, 0.7, 0.012),
            PlateElectrodes(0.0, 0.0, 0.9, 1.1, 0.04, 0.02),
        ),
    )),
    "stark": lambda: (2.1, dict(
        forces=(GRAVITY, Segment(0.5, 1.1, StarkQuadrupole(30e3, 0.018, TlF().mass))),
        apertures=(CircularAperture(0.2, 0.01), RectangularAperture(2.0, 0.018, 0.03)),
        volumes=(Bore(0.0, 0.0, 0.5, 1.1, 0.018),),
    )),
    "polynomial": lambda: (2.1, dict(
        forces=(GRAVITY, Segment(0.5, 1.1, polynomial_lens(0.8))),
        apertures=(CircularAperture(2.0, 0.015),),
        volumes=(Bore(0.0, 0.0, 0.5, 1.1, 0.018),),
    )),
    "hexapole": lambda: (1.0, dict(
        forces=(Segment(0.0, 0.2, hexapole()),),
        apertures=(CircularAperture(0.9, 0.012),),
        volumes=(Bore(0.0, 0.0, 0.0, 0.2, 0.012),),
    )),
    "linear": lambda: (1.0, dict(
        forces=(GRAVITY, Segment(0.0, 0.6, HarmonicForce((3e4, 1e4, 0.0)))),
        apertures=(CircularAperture(0.8, 0.008),),
    )),
}


@pytest.mark.parametrize("name", REFERENCE["beamlines"])
def test_beamlines(name):
    reference = REFERENCE["beamlines"][name]
    initial = torch.tensor(reference["initial"], dtype=torch.float64)
    expected = torch.tensor(reference["final"], dtype=torch.float64)
    survivors = torch.tensor(reference["survivors"])
    z_stop, beamline = BEAMLINES[name]()

    result = propagate_z(initial, z_stop, steps_per_m=256, **beamline)
    torch.testing.assert_close(torch.nonzero(result.hard_survival).flatten(), survivors)
    final = torch.cat((result.final_state, result.final_time[:, None]), dim=1)[survivors]
    # The 0.4.2 integrator has a tolerance of 1e-7
    torch.testing.assert_close(final[:, :3], expected[:, :3], rtol=0, atol=2e-7)
    torch.testing.assert_close(final[:, 3:6], expected[:, 3:6], rtol=0, atol=5e-5)
    torch.testing.assert_close(final[:, 6], expected[:, 6], rtol=0, atol=1e-9)

    hard = propagate_z_hard(initial, z_stop, steps_per_m=256, **beamline)
    torch.testing.assert_close(torch.sort(hard.final_source_indices).values.cpu(), survivors)
