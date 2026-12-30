import unittest

import numpy as np

from centrex_trajectories.beamline_objects import (
    Bore,
    CircularAperture,
    ODESection,
    PlateElectrodes,
    RectangularAperture,
    RectangularApertureFinite,
    Section,
)
from centrex_trajectories.data_structures import (
    Acceleration,
    Coordinates,
    Force,
    Velocities,
)
from centrex_trajectories.particles import Particle
from centrex_trajectories.propagation import propagate_trajectories
from centrex_trajectories.propagation_ode import (
    collision_event_generator,
    propagate_ODE_trajectories,
    solve_ode,
)
from centrex_trajectories.propagation_ode_vectorized import (
    ode_fun_batch,
    rk4_batch_fixed_steps,
)
from centrex_trajectories.propagation_options import (
    ODEVectorizedOptions,
    PropagationOptions,
    PropagationType,
)


def zero_force_scalar(t, x, y, z):
    return (0.0, 0.0, 0.0)


def zero_force_batch(t, x, y, z):
    return (np.zeros_like(x), np.zeros_like(y), np.zeros_like(z))


class ReferencePropagationTests(unittest.TestCase):
    def test_ode_uses_each_particle_start_time(self):
        starts = np.array([0.0, 0.25, 1.0])
        origin = Coordinates(np.zeros(3), np.zeros(3), np.zeros(3))
        velocities = Velocities(np.zeros(3), np.zeros(3), np.ones(3))

        solutions = propagate_ODE_trajectories(
            starts,
            origin,
            velocities,
            z_stop=1.0,
            mass=1.0,
            force_fun=zero_force_scalar,
            force_cst=Force(0.0, 0.0, 0.0),
            options=PropagationOptions(n_cores=1, verbose=False),
        )

        np.testing.assert_allclose([sol.t[0] for sol in solutions], starts)
        np.testing.assert_allclose([sol.t[-1] for sol in solutions], starts + 1.0)
        np.testing.assert_allclose([sol.y[2, -1] for sol in solutions], 1.0)

    def test_ode_rejects_particles_moving_away_from_target(self):
        with self.assertRaisesRegex(ValueError, "Invalid integration direction"):
            propagate_ODE_trajectories(
                np.array([0.0]),
                Coordinates(np.array([0.0]), np.array([0.0]), np.array([0.0])),
                Velocities(np.array([0.0]), np.array([0.0]), np.array([-1.0])),
                z_stop=1.0,
                mass=1.0,
                force_fun=zero_force_scalar,
                force_cst=Force(0.0, 0.0, 0.0),
                options=PropagationOptions(n_cores=1, verbose=False),
            )

    def test_ode_stops_on_terminal_collision_event(self):
        collision = lambda x, y, z: x - 0.5
        solution = solve_ode(
            t=0.0,
            x=Coordinates(np.array(0.0), np.array(0.0), np.array(0.0)),
            v=Velocities(np.array(1.0), np.array(0.0), np.array(1.0)),
            z_stop=1.0,
            mass=1.0,
            force=zero_force_scalar,
            force_cst=Force(0.0, 0.0, 0.0),
            events=list(collision_event_generator([collision])),
        )

        self.assertEqual(len(solution.t_events[0]), 1)
        self.assertAlmostEqual(solution.y[0, -1], 0.5)
        self.assertLess(solution.y[2, -1], 1.0)

    def test_batch_rk4_tracks_per_particle_time_and_endpoint(self):
        t0 = np.array([0.0, 0.5])
        d0 = np.array(
            [
                [0.0, 0.0, 0.0, 1.0, 0.0, 2.0],
                [1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
            ]
        )
        times, states, alive = rk4_batch_fixed_steps(
            ode_fun_batch,
            t0,
            z_stop=1.0,
            d0=d0,
            n_steps=8,
            n_save=3,
            mass=1.0,
            force_fn=zero_force_batch,
            force_cst=Force(0.0, 0.0, 0.0),
            check_bounds_functions=[],
        )

        self.assertTrue(np.all(alive))
        np.testing.assert_allclose(times[-1], [0.5, 1.5])
        np.testing.assert_allclose(states[-1, :, 0], [0.5, 0.0])
        np.testing.assert_allclose(states[-1, :, 2], [1.0, 1.0])

    def test_vectorized_section_stats_count_particles_and_accumulate(self):
        class VectorSection(ODESection):
            def __init__(self):
                super().__init__("vector", [], 0.0, 1.0, False)
                self.propagation_type = PropagationType.ode_vectorized

            def force(self, t, x, y, z):
                return zero_force_batch(t, x, y, z)

        options = PropagationOptions(
            verbose=False,
            section_options={"vector": ODEVectorizedOptions(n_steps=8, n_save=2)},
        )
        section_data, trajectories = propagate_trajectories(
            [VectorSection()],
            Coordinates(np.array([0.0, 1.0]), np.zeros(2), np.zeros(2)),
            Velocities(np.array([1.0, -1.0]), np.zeros(2), np.ones(2)),
            Particle(mass=1.0),
            t_start=np.array([0.0, 0.5]),
            force=Force(0.0, 0.0, 0.0),
            options=options,
        )

        self.assertEqual(len(section_data), 1)
        self.assertEqual(section_data[0].nr_trajectories, 2)
        self.assertEqual(section_data[0].nr_collisions, 0)
        self.assertEqual(section_data[0].survived, 2)
        self.assertEqual(len(trajectories), 2)
        np.testing.assert_allclose([trajectories[i].t[-1] for i in (0, 1)], [1.0, 1.5])

    def test_ode_does_not_apply_aperture_acceptance_at_section_entrance(self):
        class InteriorObject:
            z = 0.5
            z_stop = 0.5

            def check_in_bounds(self, start, stop):
                return start <= self.z <= stop

            def get_acceptance(self, start, stop, vels, acceleration):
                raise AssertionError("acceptance must be checked at the object's z")

            def collision_event_function(self, x, y, z):
                return 1.0

        class ForceSection(ODESection):
            def force(self, t, x, y, z):
                return zero_force_scalar(t, x, y, z)

        section = ForceSection("ode", [InteriorObject()], 0.0, 1.0, False)
        _, trajectories = propagate_trajectories(
            [section],
            Coordinates(np.array([0.0]), np.array([0.0]), np.array([0.0])),
            Velocities(np.array([0.0]), np.array([0.0]), np.array([1.0])),
            Particle(mass=1.0),
            t_start=np.array([0.0]),
            force=Force(0.0, 0.0, 0.0),
            options=PropagationOptions(n_cores=1, verbose=False),
        )

        self.assertIn(0, trajectories)
        self.assertAlmostEqual(trajectories[0].z[-1], 1.0)

    def test_ode_checks_thin_apertures_at_their_interior_plane(self):
        class ForceSection(ODESection):
            def force(self, t, x, y, z):
                return zero_force_scalar(t, x, y, z)

        apertures = (
            CircularAperture(x=0.0, y=0.0, z=0.5, r=0.1),
            RectangularAperture(x=0.0, y=0.0, z=0.5, wx=0.2, wy=0.2),
        )
        for aperture in apertures:
            with self.subTest(aperture=type(aperture).__name__):
                section = ForceSection("ode", [aperture], 0.0, 1.0, False)
                section_data, trajectories = propagate_trajectories(
                    [section],
                    Coordinates(
                        np.array([0.0, 0.2]), np.array([0.0, 0.0]), np.array([0.0, 0.0])
                    ),
                    Velocities(
                        np.array([0.0, 0.0]), np.array([0.0, 0.0]), np.array([1.0, 1.0])
                    ),
                    Particle(mass=1.0),
                    t_start=np.array([0.0, 0.25]),
                    force=Force(0.0, 0.0, 0.0),
                    options=PropagationOptions(n_cores=2, verbose=False),
                )

                self.assertEqual(section_data[0].nr_trajectories, 2)
                self.assertEqual(section_data[0].nr_collisions, 1)
                self.assertEqual(section_data[0].survived, 1)
                self.assertEqual(list(trajectories), [0])
                self.assertAlmostEqual(trajectories[0].z[-1], 1.0)

    def test_ode_counts_rejection_at_section_endpoint(self):
        class ForceSection(ODESection):
            def force(self, t, x, y, z):
                return zero_force_scalar(t, x, y, z)

        section = ForceSection(
            "ode", [CircularAperture(x=0.0, y=0.0, z=1.0, r=0.1)], 0.0, 1.0, False
        )
        section_data, trajectories = propagate_trajectories(
            [section],
            Coordinates(np.array([0.0, 0.2]), np.zeros(2), np.zeros(2)),
            Velocities(np.zeros(2), np.zeros(2), np.ones(2)),
            Particle(mass=1.0),
            t_start=np.array([0.0, 0.25]),
            force=Force(0.0, 0.0, 0.0),
            options=PropagationOptions(n_cores=2, verbose=False),
        )

        self.assertEqual(section_data[0].nr_trajectories, 2)
        self.assertEqual(section_data[0].nr_collisions, 1)
        self.assertEqual(section_data[0].survived, 1)
        self.assertEqual(list(trajectories), [0])

    def _run_object(self, obj, x, vx, lead_in, save_collisions=False):
        class ForceSection(ODESection):
            def force(self, t, x, y, z):
                return zero_force_scalar(t, x, y, z)

        n = len(x)
        sections = [ForceSection("ode", [obj], 0.0, 1.0, save_collisions)]
        if lead_in:
            sections.insert(
                0,
                Section("lead", [], -0.5, 0.0, False, PropagationType.ballistic),
            )
        section_data, trajectories = propagate_trajectories(
            sections,
            Coordinates(np.array(x), np.zeros(n), np.full(n, -0.5 if lead_in else 0.0)),
            Velocities(np.array(vx), np.zeros(n), np.ones(n)),
            Particle(mass=1.0),
            t_start=np.zeros(n),
            force=Force(0.0, 0.0, 0.0),
            options=PropagationOptions(n_cores=1, verbose=False),
        )
        return section_data[-1], [int(k) for k in trajectories]

    def test_ode_bore_rejects_particles_entering_outside_radius(self):
        for lead_in in (False, True):
            with self.subTest(lead_in=lead_in):
                data, survivors = self._run_object(
                    Bore(0.0, 0.0, 0.0, 1.0, 0.1),
                    [0.0, 0.2, 0.0],
                    [0.0, 0.0, 0.15],
                    lead_in,
                    save_collisions=True,
                )
                self.assertEqual(survivors, [0])
                self.assertEqual((data.nr_collisions, data.nr_trajectories), (2, 3))
                self.assertEqual(sum(np.size(c[0].x) for c in data.saved_collisions), 2)

    def test_ode_finite_rectangular_aperture_passes_hole_and_stops_plate(self):
        for z in (0.0, 0.5, 1.0):
            with self.subTest(z=z):
                data, survivors = self._run_object(
                    RectangularApertureFinite(0.0, 0.0, z, 0.2, 0.2, 1.0, 1.0),
                    [0.0, 0.2],
                    [0.0, 0.0],
                    lead_in=False,
                )
                self.assertEqual(survivors, [0])
                self.assertEqual(data.nr_collisions, 1)

    def test_ode_plates_stop_only_particles_that_hit_them(self):
        for z, length in ((0.0, 1.0), (0.2, 0.6)):
            with self.subTest(z=z):
                data, survivors = self._run_object(
                    PlateElectrodes(0.0, 0.0, z, length, 1.0, 0.2),
                    # clear, hits wall, hits front edge
                    [0.0, 0.0, 0.2],
                    [0.0, 0.3, 0.0],
                    lead_in=False,
                )
                self.assertEqual(survivors, [0])
                self.assertEqual((data.nr_collisions, data.nr_trajectories), (2, 3))

        # Crosses x = 0.1 at z = 0.9, after the plates have ended
        _, survivors = self._run_object(
            PlateElectrodes(0.0, 0.0, 0.2, 0.6, 1.0, 0.2), [0.0], [1 / 9], False
        )
        self.assertEqual(survivors, [0])

    def test_ode_plates_catch_short_corner_clip(self):
        class ForceSection(ODESection):
            def force(self, t, x, y, z):
                return zero_force_scalar(t, x, y, z)

        # Crosses the inner face x = 0.1 at t = 0.5 and leaves past the side edge
        # y = 0.15 at t = 0.501. The second ray is already past the edge.
        section_data, trajectories = propagate_trajectories(
            [
                ForceSection(
                    "s", [PlateElectrodes(0.0, 0.0, 0.0, 1.0, 0.3, 0.2)], 0.0, 1.0, True
                )
            ],
            Coordinates(
                np.zeros(2), np.array([0.15 - 0.501 * 0.2, 0.15 - 0.499 * 0.2]), np.zeros(2)
            ),
            Velocities(np.full(2, 0.2), np.full(2, 0.2), np.ones(2)),
            Particle(mass=1.0),
            t_start=np.zeros(2),
            force=Force(0.0, 0.0, 0.0),
            options=PropagationOptions(n_cores=1, verbose=False),
        )
        self.assertEqual([int(k) for k in trajectories], [1])
        hit = section_data[0].saved_collisions[-1][0]
        np.testing.assert_allclose([float(hit.x[0]), float(hit.z[0])], [0.1, 0.5])

    def test_ode_plates_match_ballistic_plates(self):
        class ForceSection(ODESection):
            def force(self, t, x, y, z):
                return zero_force_scalar(t, x, y, z)

        rng = np.random.default_rng(1)
        n = 400
        x = rng.uniform(-0.04, 0.04, n)
        y = rng.uniform(-0.14, 0.14, n)
        # Every ray is between the plates at their entrance, z = 0.2. Ballistic
        # sections do not check the front and side edges.
        vx = rng.uniform(-0.25, 0.25, n)
        vy = rng.uniform(-0.6, 0.6, n)
        plates = PlateElectrodes(0.0, 0.0, 0.2, 0.6, 0.3, 0.2)
        survivors = []
        for section in (
            ForceSection("s", [plates], 0.0, 1.0, False),
            Section("s", [plates], 0.0, 1.0, False, PropagationType.ballistic),
        ):
            _, trajectories = propagate_trajectories(
                [section],
                Coordinates(x - 0.2 * vx, y - 0.2 * vy, np.zeros(n)),
                Velocities(vx, vy, np.ones(n)),
                Particle(mass=1.0),
                t_start=np.zeros(n),
                force=Force(0.0, -0.1, 0.0),
                options=PropagationOptions(n_cores=1, verbose=False),
            )
            survivors.append(sorted(int(k) for k in trajectories))
        self.assertEqual(*survivors)
        self.assertTrue(50 < len(survivors[0]) < n - 50)

    def test_ode_force_can_steer_particles_away_from_plates(self):
        class ForceFree(ODESection):
            def force(self, t, x, y, z):
                return zero_force_scalar(t, x, y, z)

        class Kick(ODESection):
            def force(self, t, x, y, z):
                return (-0.8, 0.0, 0.0)

        # Free flight reaches x = 0.1 and hits the plate at x = 0.05. The force
        # turns the particle around at x = 0.025.
        for section_type, expected in ((ForceFree, []), (Kick, [0])):
            _, trajectories = propagate_trajectories(
                [
                    section_type(
                        "s",
                        [PlateElectrodes(0.0, 0.0, 0.0, 0.5, 1.0, 0.1)],
                        0.0,
                        0.5,
                        False,
                    )
                ],
                Coordinates(np.zeros(1), np.zeros(1), np.zeros(1)),
                Velocities(np.array([0.2]), np.zeros(1), np.ones(1)),
                Particle(mass=1.0),
                t_start=np.zeros(1),
                force=Force(0.0, 0.0, 0.0),
                options=PropagationOptions(n_cores=1, verbose=False),
            )
            self.assertEqual([int(k) for k in trajectories], expected)

    def test_sections_after_all_particles_are_lost(self):
        class ForceSection(ODESection):
            def force(self, t, x, y, z):
                return zero_force_scalar(t, x, y, z)

        class VectorSection(ForceSection):
            propagation_type = PropagationType.ode_vectorized

        def ballistic(name, objects, start, stop):
            return Section(
                name, objects, start, stop, False, PropagationType.ballistic
            )

        stoppers = {
            "ballistic aperture": ballistic(
                "stop", [CircularAperture(0.0, 0.0, 0.5, 0.1)], 0.0, 1.0
            ),
            "ode bore": ForceSection(
                "stop", [Bore(0.0, 0.0, 0.0, 1.0, 0.1)], 0.0, 1.0, False
            ),
            "ode aperture": ForceSection(
                "stop", [CircularAperture(0.0, 0.0, 0.5, 0.1)], 0.0, 1.0, False
            ),
            "ode plates": ForceSection(
                "stop", [PlateElectrodes(0.0, 0.0, 0.0, 1.0, 1.0, 0.1)], 0.0, 1.0, False
            ),
        }
        for name, stopper in stoppers.items():
            with self.subTest(stopper=name):
                section_data, trajectories = propagate_trajectories(
                    [
                        stopper,
                        ballistic("ballistic", [], 1.0, 2.0),
                        ForceSection("ode", [], 2.0, 3.0, False),
                        VectorSection("vector", [], 3.0, 4.0, False),
                    ],
                    Coordinates(np.array([0.2, 0.3]), np.zeros(2), np.zeros(2)),
                    Velocities(np.zeros(2), np.zeros(2), np.ones(2)),
                    Particle(mass=1.0),
                    t_start=np.zeros(2),
                    force=Force(0.0, 0.0, 0.0),
                    options=PropagationOptions(n_cores=1, verbose=False),
                )
                self.assertEqual(len(trajectories), 0)
                self.assertEqual(
                    [(d.nr_collisions, d.nr_trajectories) for d in section_data],
                    [(2, 2), (0, 0), (0, 0), (0, 0)],
                )
                self.assertEqual([d.throughput for d in section_data], [0.0] * 4)


if __name__ == "__main__":
    unittest.main()
