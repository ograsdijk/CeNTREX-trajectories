"""Checks for finite tensor-native collision geometry."""

import pytest

torch = pytest.importorskip("torch")

from centrex_trajectories.volume_geometry import Bore, PlateElectrodes  # noqa: E402
from centrex_trajectories.differentiable import Gravity, propagate_z  # noqa: E402


def _state(*xyz):
    rows = [[x, y, z, 0.0, 0.0, 10.0] for x, y, z in xyz]
    return torch.tensor(rows, dtype=torch.float64)


def test_bore_margin_matches_open_ended_finite_length_clearance():
    bore = Bore(x=0.1, y=-0.2, start=1.0, stop=2.0, radius=0.5)
    state = _state((0.1, -0.2, 1.5), (0.4, -0.2, 1.5), (0.7, -0.2, 1.5), (0.7, -0.2, 2.1))

    margin = bore.signed_margin(state)

    torch.testing.assert_close(
        margin,
        torch.tensor([0.5, 0.2, -0.1, 1.0e6], dtype=torch.float64),
    )


def test_plate_margin_matches_gap_and_finite_z_y_footprint():
    plates = PlateElectrodes(
        x=0.0, y=0.0, start=1.0, stop=3.0, width=0.4, separation=0.2
    )
    state = _state(
        (0.0, 0.0, 2.0),  # centre of clear gap
        (0.15, 0.0, 2.0),  # 5 cm inside right plate
        (0.15, 0.0, 3.1),  # beyond finite z end
        (0.0, 0.25, 2.0),  # beyond finite y edge
    )

    margin = plates.signed_margin(state)

    torch.testing.assert_close(
        margin,
        torch.tensor([0.1, -0.05, 0.1, (0.1**2 + 0.05**2) ** 0.5], dtype=torch.float64),
    )


def test_bore_geometry_tensors_retain_autograd():
    radius = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    center_x = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    state = _state((0.3, 0.0, 1.5))

    margin = Bore(center_x, 0.0, 1.0, 2.0, radius).signed_margin(state)
    margin.sum().backward()

    torch.testing.assert_close(radius.grad, torch.tensor(1.0, dtype=torch.float64))
    torch.testing.assert_close(center_x.grad, torch.tensor(1.0, dtype=torch.float64))


def test_plate_gap_and_width_tensors_retain_autograd():
    separation = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
    width = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
    state = _state((0.03, 0.0, 2.0))

    margin = PlateElectrodes(0.0, 0.0, 1.0, 3.0, width, separation).signed_margin(state)
    margin.sum().backward()

    torch.testing.assert_close(separation.grad, torch.tensor(0.5, dtype=torch.float64))
    torch.testing.assert_close(width.grad, torch.tensor(0.0, dtype=torch.float64))


def test_volume_geometry_rejects_non_state_shapes():
    with pytest.raises(ValueError, match=r"\[N, 6\]"):
        Bore(0.0, 0.0, 0.0, 1.0, 0.1).signed_margin(torch.zeros((2, 3)))


def test_bore_detects_mid_lens_excursion_and_has_radius_gradient():
    # x(z) = -0.64 + 4z - 4z²: both bore ends pass at x=0, while the
    # trajectory reaches x=0.36 halfway through the bore.
    initial = torch.tensor([[-0.64, 0.0, 0.0, 4.0, 0.0, 1.0]], dtype=torch.float64)
    radius = torch.tensor(0.35, dtype=torch.float64, requires_grad=True)
    result = propagate_z(
        initial,
        1.0,
        steps_per_m=40,
        forces=(Gravity((-8.0, 0.0, 0.0)),),
        volumes=(Bore(0.0, 0.0, 0.2, 0.8, radius),),
        smooth_width=0.02,
    )
    assert not result.hard_survival.item()
    assert result.smooth_survival.item() < 0.5
    result.smooth_survival.sum().backward()
    assert radius.grad is not None and radius.grad > 0


def test_plate_detects_collision_inside_length_with_clear_endpoints():
    # At the plate ends y is outside its finite width; midway it crosses
    # the plate material at x beyond the clear gap.
    initial = torch.tensor([[0.2, -0.5, 0.0, 0.0, 1.0, 1.0]], dtype=torch.float64)
    result = propagate_z(
        initial,
        1.0,
        steps_per_m=8,
        volumes=(PlateElectrodes(0.0, 0.0, 0.2, 0.8, 0.4, 0.2),),
    )
    assert not result.hard_survival.item()
