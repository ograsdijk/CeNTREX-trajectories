"""Known-answer checks for problems fixed in 0.4.2."""

import unittest

import numpy as np

from centrex_trajectories.beamline_objects import (
    Bore,
    CircularAperture,
    ElectrostaticLensPolynomial,
    LinearSection,
    MagnetostaticHexapoleLens,
    ODESection,
    PlateElectrodes,
    RectangularApertureFinite,
    Section,
)
from centrex_trajectories.data_structures import Coordinates, Force, Velocities
from centrex_trajectories.particles import BaF, Particle, TlF
from centrex_trajectories.propagation import propagate_trajectories
from centrex_trajectories.propagation_ballistic import calculate_time_ballistic
from centrex_trajectories.propagation_options import PropagationOptions


class FreeFlight(ODESection):
    def force(self, t, x, y, z):
        return (0.0, 0.0, 0.0)


def section(objects, start, stop, save=False):
    return Section("s", objects, start, stop, save)


def linear(objects, k, save=False):
    return LinearSection("l", objects, 0.0, 2.0, save, spring_constant=(k, k, 0.0))


def run(sections, x, vx, vz=1.0, fx=0.0, particle=None, **kwargs):
    n = len(x)
    return propagate_trajectories(
        sections,
        Coordinates(np.array(x, dtype=float), np.zeros(n), np.zeros(n)),
        Velocities(np.array(vx, dtype=float), np.zeros(n), np.zeros(n) + vz),
        particle or Particle(mass=1.0),
        t_start=np.zeros(n),
        force=Force(fx, 0.0, 0.0),
        options=PropagationOptions(n_cores=1, verbose=False),
        **kwargs,
    )


def survivors(*args, **kwargs):
    return [int(k) for k in run(*args, **kwargs)[1]]


class RegressionTests(unittest.TestCase):
    def test_particle_masses(self):
        # 223.97283 u and 155.90423 u, with 1 u = 1.66053907e-27 kg
        np.testing.assert_allclose(TlF().mass, 3.7191564e-25, rtol=1e-6)
        np.testing.assert_allclose(BaF().mass, 2.5888506e-25, rtol=1e-6)

    def test_hexapole_runs_and_counts_collisions(self):
        for save in (False, True):
            lens = MagnetostaticHexapoleLens(
                "h", [Bore(0, 0, 0.0, 0.5, 0.02)], 0.0, 0.5, BaF(), 0.02, 0.04, 12,
                save_collisions=save,
            )
            data, trajectories = run([lens], [0, 0], [0, 60], vz=180, particle=BaF())
            self.assertEqual([int(k) for k in trajectories], [0])
            self.assertEqual(data[0].nr_collisions, 1)
            self.assertEqual(len(data[0].saved_collisions), int(save))

    def test_z_save_at_section_ends_gives_finite_trajectories(self):
        vz = np.random.default_rng(0).normal(184, 16, 500)
        _, trajectories = run(
            [section([], 0, 0.7), section([], 0.7, 1.9)],
            np.zeros(500), np.zeros(500), vz=vz, z_save=[0.7, 1.9],
        )
        self.assertEqual(len(trajectories), 500)
        for i, trajectory in trajectories.items():
            np.testing.assert_allclose(trajectory.z, [0, 0.7, 1.9], atol=1e-12)
            np.testing.assert_allclose(trajectory.t, np.array([0, 0.7, 1.9]) / vz[i])

    def test_z_save_in_and_before_ode_section(self):
        _, trajectories = run(
            [section([], 0, 0.7), FreeFlight("o", [], 0.8, 1.0, False)],
            [0.0], [0.0], z_save=[0.75, 0.9],
        )
        self.assertTrue(np.isfinite(trajectories[0].z).all())
        self.assertTrue(np.isclose(trajectories[0].z, 0.75).any())
        self.assertAlmostEqual(trajectories[0].z[-1], 1.0)

    def test_earliest_ballistic_crossing_time(self):
        # Moving back at 1 m/s while accelerating forward at 0.5 m/s^2
        t = calculate_time_ballistic(np.array([-0.5]), np.array([-1.0]), 0.5)
        np.testing.assert_allclose(t, [(1 - np.sqrt(0.5)) / 0.5])

    def test_linear_bore_finds_all_collisions(self):
        rng = np.random.default_rng(0)
        x, vx = rng.uniform(-0.1, 0.1, 1000), rng.uniform(-1, 1, 1000)
        t = np.linspace(0, 2, 20001)[:, None]
        clear = (np.abs(x * np.cos(10 * t) + vx / 10 * np.sin(10 * t)) <= 0.1).all(0)
        for save in (False, True):
            data, trajectories = run(
                [linear([Bore(0, 0, 0.0, 2.0, 0.1)], 100.0, save)], x, vx
            )
            self.assertEqual(list(trajectories), list(np.flatnonzero(clear)))
        hits = data[0].saved_collisions[0][0]
        self.assertEqual(len(hits), int((~clear).sum()))
        np.testing.assert_allclose(np.abs(hits.x), 0.1)

    def test_linear_bore_only_acts_along_its_length(self):
        # x = 0.12 cos(0.84 t) is outside the radius at first, inside from z = 1
        bore = Bore(0, 0, 1.0, 1.0, 0.1)
        self.assertEqual(survivors([linear([bore], 0.7)], [0.12, 0.2], [0, 0]), [0])

    def test_linear_section_with_aperture(self):
        aperture = CircularAperture(0, 0, 1.0, 0.05)
        self.assertEqual(survivors([linear([aperture], 100.0)], [0, 0.09], [0, 0]), [0])

    def test_linear_section_rejects_plates_clearly(self):
        with self.assertRaisesRegex(NotImplementedError, "PlateElectrodes"):
            run([linear([PlateElectrodes(0, 0, 0.5, 1, 1, 0.2)], 1.0)], [0.0], [0.0])

    def test_ode_bore_only_acts_along_its_length(self):
        # stays outside, converges to the inside, diverges after the bore
        sections = [FreeFlight("o", [Bore(0, 0, 0.4, 0.2, 0.1)], 0.0, 1.0, False)]
        self.assertEqual(
            survivors(sections, [0.2, 0.2, -0.06], [0, -0.35, 0.2]), [1, 2]
        )

    def test_ode_bore_rejects_outside_entry_despite_rounding(self):
        # Flight to z = 0.8 leaves many particles a rounding error short of it
        vz = np.random.default_rng(0).normal(184, 16, 200)
        lens = FreeFlight("o", [Bore(0, 0, 0.8, 0.6, 0.022)], 0.8, 1.4, False)
        data, trajectories = run(
            [section([], 0, 0.8), lens], np.full(200, 0.03), np.zeros(200), vz=vz
        )
        self.assertEqual((len(trajectories), data[1].nr_collisions), (0, 200))

    def test_vectorized_bore_check_uses_its_length(self):
        z = np.array([0.1, 0.5, 0.9, 0.5])
        x = np.array([0.2, 0.2, 0.2, 0.0])
        inside = Bore(0, 0, 0.4, 0.2, 0.1).check_in_bounds_vectorized(x, 0 * x, z)
        self.assertEqual(inside.tolist(), [True, False, True, True])

    def test_ballistic_plates_with_transverse_force(self):
        plates = [section([PlateElectrodes(0, 0, 0.2, 0.6, 1.0, 0.2)], 0, 1)]
        self.assertEqual(survivors(plates, [0.0], [0.0], fx=1.0), [])
        self.assertEqual(survivors(plates, [0.0], [-0.3], fx=0.2), [])
        self.assertEqual(survivors(plates, [0.0], [-0.05], fx=1.0), [])
        self.assertEqual(survivors(plates, [0.0], [-0.05], fx=0.1), [0])

    def test_finite_aperture_can_be_passed_on_any_side(self):
        aperture = RectangularApertureFinite(0, 0, 0.5, 0.2, 0.2, 1, 1)
        for sections in (
            [section([aperture], 0, 1)],
            [FreeFlight("o", [aperture], 0.0, 1.0, False)],
        ):
            self.assertEqual(survivors(sections, [0, 0.3, 0.7], [0, 0, 0]), [0, 2])

    def test_polynomial_lens_transverse_force_includes_fringe_field(self):
        def profile(z):
            return 0.5 * (np.tanh(z / 0.02) - np.tanh((z - 0.6) / 0.02))

        def derivative(z):
            return 25 * (np.cosh(z / 0.02) ** -2 - np.cosh((z - 0.6) / 0.02) ** -2)

        lens = ElectrostaticLensPolynomial(
            "e", [], 0.0, 0.6, 27e3, 0.022,
            potential_z=profile, potential_z_derivative=derivative,
        )

        def potential(x, y, z):
            return float(lens.stark_potential(x, y, z))

        h = 1e-6
        for x, y, z in ((0.01, -0.006, 0.02), (-0.008, 0.003, 0.61)):
            expected = [
                -(potential(x + h, y, z) - potential(x - h, y, z)) / (2 * h),
                -(potential(x, y + h, z) - potential(x, y - h, z)) / (2 * h),
            ]
            np.testing.assert_allclose(
                lens.force(0.0, x, y, z)[:2], expected, rtol=1e-4
            )


if __name__ == "__main__":
    unittest.main()
