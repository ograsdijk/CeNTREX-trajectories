"""Integration coverage for analytic collision events in propagation APIs."""

import pytest

torch = pytest.importorskip("torch")

from centrex_trajectories.differentiable import (  # noqa: E402
    Gravity,
    propagate_z,
    propagate_z_hard,
)
from centrex_trajectories.volume_geometry import Bore, PlateElectrodes  # noqa: E402


def test_dense_bore_uses_exact_excursion_and_differentiable_margin():
    initial = torch.tensor([[-0.64, 0.0, 0.0, 4.0, 0.0, 1.0]], dtype=torch.float64)
    radius = torch.tensor(0.35, dtype=torch.float64, requires_grad=True)
    result = propagate_z(
        initial,
        1.0,
        steps_per_m=1,
        forces=(Gravity((-8.0, 0.0, 0.0)),),
        volumes=(Bore(0.0, 0.0, 0.2, 0.8, radius),),
        z_save=[0.5],
        smooth_width=0.02,
    )

    assert result.hard_survival.tolist() == [False]
    assert result.smooth_survival.item() < 0.5
    torch.testing.assert_close(result.sampled_z, torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64))
    result.smooth_survival.sum().backward()
    assert radius.grad is not None and radius.grad > 0


def test_hard_plate_collision_reports_first_volume_and_exact_contact():
    initial = torch.tensor([[0.05, 0.0, 0.0, 1.0, 0.0, 5.0]], dtype=torch.float64)
    later_plate = PlateElectrodes(0.0, 0.0, 0.4, 0.8, 0.4, 0.2)
    earlier_plate = PlateElectrodes(0.0, 0.0, 0.2, 0.6, 0.4, 0.2)
    result = propagate_z_hard(
        initial,
        1.0,
        steps_per_m=1,
        forces=(Gravity((0.0, 0.0, 2.0)),),
        volumes=(later_plate, earlier_plate),
        z_save=[0.3],
    )

    assert result.hard_survival.tolist() == [False]
    assert result.rejection_kind.tolist() == [2]
    assert result.rejection_index.tolist() == [1]
    expected_time = torch.tensor(0.05, dtype=torch.float64)
    expected_vz = torch.tensor(5.1, dtype=torch.float64)
    torch.testing.assert_close(result.rejection_time[0], expected_time)
    torch.testing.assert_close(result.rejection_z[0], torch.tensor(0.2525, dtype=torch.float64))
    torch.testing.assert_close(result.rejection_state[0, 5], expected_vz)


def test_node_mode_keeps_node_collision_semantics_for_builtin_geometry():
    initial = torch.tensor([[0.2, -0.5, 0.0, 0.0, 1.0, 1.0]], dtype=torch.float64)
    plate = PlateElectrodes(0.0, 0.0, 0.2, 0.8, 0.4, 0.2)
    # With a single propagation step, nodes mode only sees the clear endpoint.
    result = propagate_z_hard(
        initial,
        1.0,
        steps_per_m=1,
        forces=(),
        volumes=(plate,),
        collision_detection="nodes",
    )
    assert result.hard_survival.tolist() == [True]


def test_narrow_plate_entry_affects_dense_smooth_and_hard_survival():
    # The material is crossed midway between two of the former 17 uniform
    # samples, so event-adaptive plate margins must see the short excursion.
    initial = torch.tensor([[0.2, -0.28125, 0.0, 0.0, 1.0, 1.0]], dtype=torch.float64)
    plate = PlateElectrodes(0.0, 0.0, 0.0, 1.0, 0.01, 0.2)
    options = dict(steps_per_m=1, forces=(Gravity((0.0, 0.0, 0.0)),), volumes=(plate,))
    dense = propagate_z(initial, 1.0, smooth_width=0.001, **options)
    hard = propagate_z_hard(initial, 1.0, **options)

    assert dense.hard_survival.tolist() == hard.hard_survival.tolist() == [False]
    assert dense.smooth_survival.item() < 0.5
    torch.testing.assert_close(
        hard.rejection_time[0], torch.tensor(0.27625, dtype=torch.float64)
    )


def test_plate_smooth_survival_gravity_gradient_matches_finite_difference():
    initial = torch.tensor([[0.003, 0.0051, 0.0, 0.0, 0.0, 100.0]], dtype=torch.float64)
    plate = PlateElectrodes(0.0, 0.0, 0.2, 0.8, 0.010, 0.004)

    def smooth_weight(gravity_y):
        return propagate_z(
            initial, 1.0, steps_per_m=1,
            forces=(Gravity((0.0, gravity_y, 0.0)),),
            volumes=(plate,), smooth_width=1.0e-4,
        ).smooth_survival.sum()

    gravity_y = torch.tensor(-9.80665, dtype=torch.float64, requires_grad=True)
    smooth_weight(gravity_y).backward()
    step = 1.0e-3
    finite_difference = (
        smooth_weight(gravity_y.detach() + step)
        - smooth_weight(gravity_y.detach() - step)
    ) / (2 * step)
    torch.testing.assert_close(gravity_y.grad, finite_difference, atol=1e-8, rtol=1e-4)
