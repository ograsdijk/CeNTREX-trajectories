"""Integration checks for separated field and mechanical lens regions."""

import pytest

torch = pytest.importorskip("torch")

from centrex_trajectories.differentiable import (  # noqa: E402
    Gravity, LensFrameSegment, TiltedBore, propagate_z, propagate_z_hard,
)
from centrex_trajectories.adaptive_integrators import integrate_adaptive_z  # noqa: E402
from argparse import Namespace
from Examples.inverse.production_scale_laser_fit import make_physics  # noqa: E402


@pytest.mark.parametrize("integrator", ["rk4", "rk45", "dop853"])
def test_field_region_extends_beyond_mechanical_bore(integrator):
    initial = torch.tensor([[0., 0., 0., 0., 0., 10.]], dtype=torch.float64)
    field = LensFrameSegment(
        Gravity((0., 2., 0.)),
        TiltedBore(0., 0., 0.2, 0.8, 0.1),
    )
    bore = TiltedBore(0., 0., 0.25, 0.75, 0.05)
    dense = propagate_z(initial, 1., forces=(field,), volumes=(bore,),
                        integrator=integrator, steps_per_m=64)
    hard = propagate_z_hard(initial, 1., forces=(field,), volumes=(bore,),
                            integrator=integrator, steps_per_m=64)
    expected_vy = torch.tensor(0.12, dtype=torch.float64)
    torch.testing.assert_close(dense.final_state[0, 4], expected_vy, atol=2e-4, rtol=0)
    torch.testing.assert_close(hard.final_state[0, 4], expected_vy, atol=2e-4, rtol=0)
    assert dense.hard_survival.item() and hard.hard_survival.item()


@pytest.mark.parametrize("integrator", ["rk4", "rk45", "dop853"])
def test_longitudinal_force_changes_arrival_time(integrator):
    initial = torch.tensor([[0., 0., 0., 0., 0., 10.]], dtype=torch.float64)
    strength = torch.tensor(4., dtype=torch.float64, requires_grad=True)

    class AxialForce:
        def acceleration(self, time, state):
            return torch.stack((torch.zeros_like(time), torch.zeros_like(time),
                                strength.expand_as(time)), dim=1)

    result = propagate_z(initial, 1., forces=(AxialForce(),), steps_per_m=12,
                         integrator=integrator)
    expected_time = (torch.sqrt(torch.tensor(108., dtype=torch.float64)) - 10.) / 4.
    torch.testing.assert_close(result.final_time[0], expected_time, atol=2e-8, rtol=0)
    result.final_time[0].backward()
    assert torch.isfinite(strength.grad) and strength.grad < 0


def test_tilted_bore_collision_is_recorded_in_both_modes():
    initial = torch.tensor([[0., 0., 0., 0., 0., 30.],
                            [0., 0.03, 0., 0., 0., 30.]], dtype=torch.float64)
    bore = TiltedBore(0., 0., 0.25, 0.75, 0.02, tilt=0.01)
    dense = propagate_z(initial, 1., volumes=(bore,), forces=(Gravity((0., -9.81, 0.)),))
    hard = propagate_z_hard(initial, 1., volumes=(bore,), forces=(Gravity((0., -9.81, 0.)),))
    assert dense.hard_survival.tolist() == [True, False]
    assert hard.hard_survival.tolist() == [True, False]
    assert hard.rejection_kind.tolist() == [0, 2]
    assert 0.2 < hard.rejection_z[1].item() < 0.3


def test_adaptive_last_step_preserves_observation_plane_gradient():
    initial = torch.tensor([[0., 0., 0., 2., 0., 10., 0.]], dtype=torch.float64)
    stop_z = torch.tensor(1., dtype=torch.float64, requires_grad=True)

    def zero_force(time, state):
        return torch.zeros_like(state[:, 3:6])

    result = integrate_adaptive_z(zero_force, initial, stop_z, method="rk45")
    result.final_state[0, 0].backward()
    torch.testing.assert_close(stop_z.grad, torch.tensor(0.2, dtype=torch.float64))


def test_tilted_bore_records_axial_entry_outside_radial_bound_projection():
    initial = torch.tensor([[0., 0.1, 0., 0., 0., 10.]], dtype=torch.float64)
    bore = TiltedBore(0., 0., 0.25, 0.75, 0.02, tilt=0.1)
    result = propagate_z_hard(initial, 1., volumes=(bore,))
    expected_z = (0.25 - 0.1 * torch.sin(torch.tensor(0.1))) / torch.cos(torch.tensor(0.1))
    assert not result.hard_survival[0]
    torch.testing.assert_close(result.rejection_z[0], expected_z.to(torch.float64), atol=1e-8, rtol=0)


def test_tilted_region_can_extend_beyond_propagation_endpoints():
    initial = torch.tensor([[0., 0., 0., 0., 0., 10.]], dtype=torch.float64)
    region = TiltedBore(0., 0., 0., 1., 0.2, tilt=0.1)
    force = LensFrameSegment(Gravity((0., 0., 0.)), region)
    dense = propagate_z(initial, 1., forces=(force,), volumes=(region,), steps_per_m=4)
    assert dense.hard_survival.item()


def test_production_fringe_tilt_gradient_matches_small_perturbation():
    args = Namespace(force_model="full_potential", lens_tilt_mrad=5.,
                     field_start=0.05, field_stop=0.95,
                     field_evaluation_buffer_mm=1.0)
    source = torch.tensor([[0.001, 0.002, 0., 0.1, 0., 150.]], dtype=torch.float64)
    angle = torch.tensor(0.005, dtype=torch.float64, requires_grad=True)

    def final_y(tilt):
        field = make_physics(torch.tensor(30_000., dtype=torch.float64), args)
        field.force.tilt = tilt
        field.region.tilt = tilt
        result = propagate_z(source, 1., forces=(Gravity(), field), steps_per_m=32)
        return result.final_state[0, 1]

    derivative = torch.autograd.grad(final_y(angle), angle)[0]
    delta = 1e-5
    with torch.no_grad():
        centered = (final_y(angle + delta) - final_y(angle - delta)) / (2 * delta)
    torch.testing.assert_close(derivative, centered, atol=1e-5, rtol=2e-3)
