"""Known-answer checks for problems fixed in 0.4.2."""

import dataclasses
import pickle
import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from centrex_trajectories.beamline_objects import (
    Bore,
    CircularAperture,
    ElectrostaticLensPolynomial,
    LinearSection,
    MagnetostaticHexapoleLens,
    ODESection,
    PlateElectrodes,
    RectangularAperture,
    RectangularApertureFinite,
    Section,
)
from centrex_trajectories.data_structures import Coordinates, Force, Velocities
from centrex_trajectories.particles import BaF, Particle, TlF
from centrex_trajectories.propagation import propagate_trajectories
from centrex_trajectories.propagation_ballistic import calculate_time_ballistic
from centrex_trajectories.propagation_options import (
    ODEVectorizedOptions,
    PropagationOptions,
    PropagationType,
)
from centrex_trajectories.visualization import plot_beamline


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
        # 1 u = 1.66053907e-27 kg
        for particle, mass_u in (
            (TlF(), 223.972830),
            (TlF(isotope=203), 221.970747),
            (BaF(), 155.904230),
            (BaF(isotope=138), 156.903650),
        ):
            np.testing.assert_allclose(
                particle.mass, mass_u * 1.66053907e-27, rtol=1e-8
            )
        self.assertEqual((TlF().isotope, BaF().isotope), (205, 137))
        self.assertEqual(BaF(isotope=138).magnetic_moment, 9.274e-24)

    def test_particle_mass_can_be_set_directly(self):
        for particle in (TlF(3.7e-25), TlF(mass=3.7e-25)):
            self.assertEqual((particle.mass, particle.isotope), (3.7e-25, None))

    def test_inconsistent_isotope_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "203, 205"):
            TlF(isotope=204)
        with self.assertRaisesRegex(ValueError, "either mass or isotope"):
            TlF(mass=3.7e-25, isotope=203)
        with self.assertRaisesRegex(ValueError, "either mass or isotope"):
            dataclasses.replace(TlF(), isotope=203)
        for particle in (TlF(isotope=203), BaF(), TlF(mass=3.7e-25)):
            self.assertEqual(repr(dataclasses.replace(particle)), repr(particle))
            restored = pickle.loads(pickle.dumps(particle))
            self.assertEqual(repr(restored), repr(particle))

    def test_default_force_is_gravity_for_the_particle(self):
        for particle in (TlF(), TlF(isotope=203), BaF(isotope=138)):
            for s in (section([], 0, 1), FreeFlight("o", [], 0.0, 1.0, False)):
                zero = np.zeros(1)
                _, trajectories = propagate_trajectories(
                    [s],
                    Coordinates(zero, zero, zero),
                    Velocities(zero, zero, zero + 2.0),
                    particle,
                    options=PropagationOptions(n_cores=1, verbose=False),
                )
                np.testing.assert_allclose(trajectories[0].y[-1], -9.81 / 8, rtol=1e-6)

    def test_hexapole_runs_and_counts_collisions(self):
        for save in (False, True):
            lens = MagnetostaticHexapoleLens(
                "h", [Bore(0, 0, 0.0, 0.5, 0.02)], 0.0, 0.5, BaF(), 0.02, 0.04, 12,
                save_collisions=save,
            )
            data, trajectories = run([lens], [0, 0], [0, 60], vz=180, particle=BaF())
            self.assertEqual([int(k) for k in trajectories], [0])
            self.assertEqual(data[0].nr_collisions, 1)
            # an empty entry for the entrance, then the hit inside
            sizes = [len(c[0]) for c in data[0].saved_collisions]
            self.assertEqual(sizes, [0, 1] if save else [])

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

    def test_linear_bore_with_axial_deceleration(self):
        # Leaves the bore at t = 0.51, before the spring takes it to the wall. The
        # trap centre is far off axis; z = 1 would be crossed again much later.
        trap = LinearSection(
            "l", [Bore(0, 0, 0.0, 1.0, 0.1)], 0.0, 1.0, False,
            x=0.5, spring_constant=(1.0, 1.0, 0.0),
        )
        particles = Coordinates(np.zeros(1), np.zeros(1), np.zeros(1))
        _, trajectories = propagate_trajectories(
            [trap], particles, Velocities(np.zeros(1), np.zeros(1), np.array([2.0])),
            Particle(mass=1.0), t_start=np.zeros(1), force=Force(0.0, 0.0, -0.2),
            options=PropagationOptions(n_cores=1, verbose=False),
        )
        self.assertEqual(len(trajectories), 1)
        self.assertAlmostEqual(trajectories[0].z[-1], 1.0)

    def test_ode_wall_end_never_falls_on_a_solver_step(self):
        # These flights raised an error when the last step ended exactly at the wall end
        flights = [
            (1.289, 1.796, 163.9),
            (0.104, 0.259, 217.7),
            (0.327, 1.71, 16.3),
            (0.567, 1.349, 133.4),
            (0.157, 0.889, 115.3),
            (2.573, 1.727, 130.4),
        ]
        for start, length, vz in flights:
            section = FreeFlight(
                "o", [Bore(0, 0, start, length, 0.1)], start, start + length, False
            )
            _, trajectories = propagate_trajectories(
                [section],
                Coordinates(np.zeros(1), np.zeros(1), np.array([start])),
                Velocities(np.zeros(1), np.zeros(1), np.array([vz])),
                Particle(mass=1.0), t_start=np.zeros(1), force=Force(0.0, 0.0, 0.0),
                options=PropagationOptions(n_cores=1, verbose=False),
            )
            self.assertEqual(len(trajectories), 1)

    def test_ode_bore_catches_brief_excursion(self):
        # x = 0.3 t - 0.4 t**2 peaks at 0.05625 for t = 0.375 and returns to the axis
        for radius, expected in ((0.056, []), (0.0565, [0])):
            bore = Bore(0, 0, 0.0, 0.7, radius)
            s = FreeFlight("o", [bore], 0.0, 0.7, False)
            self.assertEqual(survivors([s], [0.0], [0.3], fx=-0.8), expected)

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


    def test_multipole_force_is_gradient_of_field(self):
        h = 1e-7
        for n in (2, 3, 4):
            lens = MagnetostaticHexapoleLens(
                "m", [], 0.0, 0.5, BaF(), 0.02, 0.04, 12, n=n
            )

            def energy(x, y):
                field = lens.magnetic_field_cartesian(x, y, 0.0)
                return BaF().magnetic_moment * np.hypot(*field[:2])

            x, y = 0.004, 0.007
            expected = [
                -(energy(x + h, y) - energy(x - h, y)) / (2 * h),
                -(energy(x, y + h) - energy(x, y - h)) / (2 * h),
                0,
            ]
            np.testing.assert_allclose(lens.force(0, x, y, 0), expected, rtol=1e-5)
            np.testing.assert_allclose(lens.force(0, 0.0, 0.0, 0), 0)
            # scales as r**(n - 1)
            ratio = energy(2 * x, 2 * y) / energy(x, y)
            self.assertAlmostEqual(ratio, 2 ** (n - 1))

    def test_magnet_remanence_scales_field_and_force(self):
        def lens(**kwargs):
            return MagnetostaticHexapoleLens(
                "m", [], 0.0, 0.5, BaF(), 0.02, 0.04, 12, **kwargs
            )

        point = (0.004, 0.007, 0.1)
        default, strong = lens(), lens(remanence=1.4)
        self.assertEqual(default.Bar, lens(remanence=1.0).Bar)
        np.testing.assert_allclose(
            strong.magnetic_field_cartesian(*point),
            1.4 * np.array(default.magnetic_field_cartesian(*point)),
        )
        np.testing.assert_allclose(
            strong.force(0, *point), 1.4 * np.array(default.force(0, *point))
        )

    def test_vectorized_section_with_axial_force(self):
        class AxialForce(ODESection):
            def __init__(self, fz, objects=()):
                super().__init__("o", list(objects), 0.0, 1.0, False)
                self.propagation_type = PropagationType.ode_vectorized
                self.fz = fz

            def force(self, t, x, y, z):
                return 0 * x, 0 * y, 0 * z + self.fz

        def fly(s):
            z = np.zeros(2)
            return propagate_trajectories(
                [s],
                Coordinates(z, z, z),
                Velocities(z, z, np.array([1.0, 3.0])),
                Particle(mass=1.0),
                force=Force(0.0, 0.0, 0.0),
                options=PropagationOptions(
                    1, False, {"o": ODEVectorizedOptions(200, 20)}
                ),
            )

        for fz in (0.2, -0.2):
            _, trajectories = fly(AxialForce(fz))
            for trajectory, v0 in zip(trajectories.values(), (1.0, 3.0)):
                v = np.sqrt(v0**2 + 2 * fz)
                self.assertAlmostEqual(trajectory.z[-1], 1.0, places=12)
                self.assertAlmostEqual(trajectory.vz[-1], v, places=9)
                self.assertAlmostEqual(trajectory.t[-1], (v - v0) / fz, places=9)
                self.assertTrue((np.diff(trajectory.t) > 0).all())
        # 1 m/s is turned around before the end, 3 m/s is not
        data, trajectories = fly(AxialForce(-0.6))
        self.assertEqual((list(trajectories), data[0].nr_collisions), ([1], 1))
        with self.assertRaisesRegex(NotImplementedError, "CircularAperture"):
            fly(AxialForce(0.0, [CircularAperture(0, 0, 0.5, 0.1)]))

    def test_entrance_and_later_collisions_are_saved_separately(self):
        bore = Bore(0, 0, 0.0, 1.0, 0.1)
        data, _ = run([FreeFlight("o", [bore], 0.0, 1.0, True)], [0, 0.2, 0], [0, 0, 0.4])
        entrance, inside = data[0].saved_collisions
        np.testing.assert_allclose(entrance[0].x, [0.2])
        np.testing.assert_allclose(entrance[0].z, [0.0])
        np.testing.assert_allclose(inside[0].x, [0.1])
        np.testing.assert_allclose(inside[0].z, [0.25])
        self.assertEqual(data[0].nr_collisions, 2)

    def test_zero_length_ode_section(self):
        for first in ([], [section([], 0, 0.3)], [FreeFlight("a", [], 0, 0.3, False)]):
            data, trajectories = run(
                [*first, FreeFlight("o", [], 0.5, 0.5, False), section([], 0.5, 1)],
                [0.0, 0.1], [0.1, 0.0], z_save=[0.4],
            )
            self.assertEqual((len(trajectories), data[-2].nr_collisions), (2, 0))
            self.assertAlmostEqual(trajectories[0].x[-1], 0.1)
            self.assertTrue(np.isclose(trajectories[0].z, 0.4).any())

    def test_star_import(self):
        namespace = {}
        exec("from centrex_trajectories import *", namespace)
        for name in ("Section", "Bore", "TlF", "Trajectories", "plot_beamline"):
            self.assertIn(name, namespace)

    def test_plot_limits_cover_apertures(self):
        for objects, extent in (
            ([CircularAperture(-0.03, 0, 0.5, 0.01)], 0.04),
            ([RectangularAperture(-0.03, 0, 0.5, 0.1, 0.1)], 0.08),
            ([], 0),
        ):
            ax = plot_beamline([section(objects, 0, 1)])
            low, high = ax.get_ylim()
            self.assertTrue(low < -extent and high > extent)
            plt.close(ax.figure)


if __name__ == "__main__":
    unittest.main()
