"""Compute reference results with centrex-trajectories 0.4.2, the last old-API release.

``test_reference_0_4_2.py`` compares the current package with the saved results.
Run this only in a separate environment with that release installed::

    pip install centrex-trajectories==0.4.2
    python -P tests/data/make_reference_0_4_2.py
"""

import importlib.metadata
import json
from functools import partial
from pathlib import Path

import numpy as np

import centrex_trajectories as ct
from centrex_trajectories import beamline_objects as bo
from centrex_trajectories.particles import BaF, TlF
from centrex_trajectories.utils import double_richards_symmetric, fit_stark_potential

PROFILE = {
    "c1": -0.2772285477882198,
    "c2": 0.2772285477882198,
    "y0": 0.0,
    "dy": 1.0,
    "Q": 0.17549989486349324,
    "B": 199.16917527732758,
    "nu": 3.3589614392622846,
}
G = 9.81
N = 200


def source(seed, sigma_x, sigma_v, speed=(150.0, 200.0)):
    rng = np.random.default_rng(seed)
    state = np.zeros((N, 6))
    state[:, :2] = rng.normal(scale=sigma_x, size=(N, 2))
    state[:, 3:5] = rng.normal(scale=sigma_v, size=(N, 2))
    state[:, 5] = rng.uniform(*speed, size=N)
    return state


def fly(state, sections, particle, gravity=True):
    force = ct.Force(0.0, -G * particle.mass if gravity else 0.0, 0.0)
    _, trajectories = ct.propagate_trajectories(
        sections,
        ct.Coordinates(*state[:, :3].T.copy()),
        ct.Velocities(*state[:, 3:].T.copy()),
        particle,
        force=force,
        options=ct.PropagationOptions(n_cores=1, verbose=False),
    )
    survivors = sorted(trajectories)
    final = [
        [float(getattr(trajectories[i], name)[-1]) for name in ("x", "y", "z", "vx", "vy", "vz", "t")]
        for i in survivors
    ]
    return {"initial": state.tolist(), "survivors": [int(i) for i in survivors], "final": final}


def drift(name, objects, start, stop):
    return ct.Section(name, objects, start, stop, False, ct.PropagationType.ballistic)


tlf, baf = TlF(), BaF()
rng = np.random.default_rng(0)
points = np.column_stack(
    (rng.uniform(-0.012, 0.012, (12, 2)), rng.uniform(0.0, 0.6, 12))
)
profile = partial(double_richards_symmetric, **PROFILE)
stark = bo.ElectrostaticQuadrupoleLens("lens", [], 0.0, 0.6, 30e3, 0.022)
tilted = bo.ElectrostaticQuadrupoleLens("lens", [], 0.0, 0.6, 30e3, 0.022, 1e-3, -2e-3, 0.02)
polynomial = bo.ElectrostaticLensPolynomial(
    "lens", [], 0.0, 0.6, 30e3, 0.022, potential_z=lambda z: profile(z - 0.3)
)
field = np.linspace(0.0, 5e6, 21)
energy = 3e-24 - 2e-37 * field**2 + 1e-51 * field**4


def forces(lens, mass):
    return [(np.array(lens.force_fast_scalar(0.0, *map(float, p))) / mass).tolist() for p in points]


def hexapole(n):
    lens = bo.MagnetostaticHexapoleLens(
        "lens", [], 0.0, 0.6, baf, 0.015, 0.05, 12, n=n, remanence=1.3
    )
    return (np.array(lens.force(0.0, *points.T)).T / baf.mass).tolist()


reference = {
    "version": importlib.metadata.version("centrex-trajectories"),
    "gravity": G,
    "profile": PROFILE,
    "mass": {"TlF": tlf.mass, "BaF": baf.mass, "BaF_moment": baf.magnetic_moment},
    "points": points.tolist(),
    "acceleration": {
        "stark": forces(stark, tlf.mass),
        "stark_tilted": forces(tilted, tlf.mass),
        "polynomial": forces(polynomial, tlf.mass),
        **{f"hexapole_{n}": hexapole(n) for n in (1, 2, 3, 4)},
    },
    "double_richards": profile(np.linspace(-0.4, 0.4, 41)).tolist(),
    "stark_fit": {
        "field": field.tolist(),
        "energy": energy.tolist(),
        "coefficients": fit_stark_potential(field, energy, 6).tolist(),
    },
    "lens_coeffs_default": bo.lens_coeffs_default.tolist(),
    "beamlines": {
        "drift": fly(
            source(1, 4e-3, 2.0),
            [
                drift("a", [bo.CircularAperture(1e-3, 0.0, 0.2, 9e-3)], 0.0, 0.3),
                drift("b", [bo.Bore(0.0, 1e-3, 0.4, 0.3, 0.012)], 0.3, 0.8),
                drift("c", [bo.PlateElectrodes(0.0, 0.0, 0.9, 0.2, 0.04, 0.02)], 0.8, 1.2),
                drift("d", [bo.RectangularAperture(0.0, -1e-3, 1.3, 0.018, 0.02)], 1.2, 1.4),
            ],
            tlf,
        ),
        "stark": fly(
            source(2, 2e-3, 3.0),
            [
                drift("a", [bo.CircularAperture(0.0, 0.0, 0.2, 0.01)], 0.0, 0.5),
                bo.ElectrostaticQuadrupoleLens(
                    "lens", [bo.Bore(0.0, 0.0, 0.5, 0.6, 0.018)], 0.5, 1.1, 30e3, 0.018
                ),
                drift("b", [bo.RectangularAperture(0.0, 0.0, 2.0, 0.018, 0.03)], 1.1, 2.1),
            ],
            tlf,
        ),
        "polynomial": fly(
            source(3, 2e-3, 3.0),
            [
                drift("a", [], 0.0, 0.5),
                bo.ElectrostaticLensPolynomial(
                    "lens", [bo.Bore(0.0, 0.0, 0.5, 0.6, 0.018)], 0.5, 1.1, 30e3, 0.022,
                    potential_z=lambda z: profile(z - 0.8),
                ),
                drift("b", [bo.CircularAperture(0.0, 0.0, 2.0, 0.015)], 1.1, 2.1),
            ],
            tlf,
        ),
        "hexapole": fly(
            source(4, 2e-3, 3.0),
            [
                bo.MagnetostaticHexapoleLens(
                    "lens", [bo.Bore(0.0, 0.0, 0.0, 0.2, 0.012)], 0.0, 0.2, baf, 0.015, 0.05, 12,
                ),
                drift("a", [bo.CircularAperture(0.0, 0.0, 0.9, 0.012)], 0.2, 1.0),
            ],
            baf,
            gravity=False,
        ),
        "linear": fly(
            source(5, 2e-3, 3.0),
            [
                ct.LinearSection(
                    "spring", [], 0.0, 0.6, False,
                    spring_constant=(3e4 * tlf.mass, 1e4 * tlf.mass, 0.0),
                    propagation_type=ct.PropagationType.linear,
                ),
                drift("a", [bo.CircularAperture(0.0, 0.0, 0.8, 0.008)], 0.6, 1.0),
            ],
            tlf,
        ),
    },
}
assert reference["version"] == "0.4.2"
path = Path(__file__).with_name("reference_0_4_2.json")
path.write_text(json.dumps(reference), encoding="utf-8", newline="\n")
for name, beamline in reference["beamlines"].items():
    print(name, len(beamline["survivors"]), "of", N, "survive")
