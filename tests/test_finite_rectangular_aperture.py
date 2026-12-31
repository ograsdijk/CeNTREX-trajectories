"""A finite plate must let particles go around either outer edge."""

import pytest

torch = pytest.importorskip("torch")

from centrex_trajectories.differentiable import (  # noqa: E402
    RectangularApertureFinite,
    propagate_z,
    propagate_z_hard,
)


def _states(*xy):
    return torch.tensor(
        [[x, y, 0.0, 0.0, 0.0, 10.0] for x, y in xy], dtype=torch.float64
    )


def test_finite_plate_accepts_hole_and_either_outer_edge():
    aperture = RectangularApertureFinite(
        0.5, width_x=0.002, width_y=0.002,
        plate_width_x=0.010, plate_width_y=0.010,
    )
    source = _states(
        (0.0, 0.0),      # through hole
        (0.003, 0.0),    # through plate material
        (0.006, 0.0),    # around x edge only
        (0.0, -0.006),   # around y edge only
        (0.006, 0.006),  # around both edges
        (0.005, 0.0),    # outer edge is accepted
        (0.0049, 0.0),   # just inside outer edge is material
    )
    expected = [True, False, True, True, True, True, False]
    assert aperture.hard_acceptance(source).tolist() == expected

    dense = propagate_z(source, 1.0, steps_per_m=8, apertures=(aperture,))
    hard = propagate_z_hard(source, 1.0, steps_per_m=8, apertures=(aperture,))
    assert dense.hard_survival.tolist() == expected
    assert hard.hard_survival.tolist() == expected
    assert hard.final_source_indices.tolist() == [0, 2, 3, 4, 5]
    assert hard.rejection_kind.tolist() == [0, 1, 0, 0, 0, 0, 1]


def test_finite_plate_soft_acceptance_has_hole_and_outer_width_gradients():
    hole_width_x = torch.tensor(0.002, dtype=torch.float64, requires_grad=True)
    plate_width_x = torch.tensor(0.010, dtype=torch.float64, requires_grad=True)
    aperture = RectangularApertureFinite(
        0.5, hole_width_x, 0.002, plate_width_x, 0.010
    )
    source = _states((0.0009, 0.0), (0.0045, 0.0))
    margin = aperture.signed_margin(source)
    torch.testing.assert_close(
        margin, torch.tensor([0.0001, -0.0005], dtype=torch.float64)
    )
    inner_grad = torch.autograd.grad(margin[0], hole_width_x, retain_graph=True)[0]
    outer_grad = torch.autograd.grad(margin[1], plate_width_x)[0]
    torch.testing.assert_close(inner_grad, torch.tensor(0.5, dtype=torch.float64))
    torch.testing.assert_close(outer_grad, torch.tensor(-0.5, dtype=torch.float64))

    result = propagate_z(source, 1.0, steps_per_m=8, apertures=(aperture,), smooth_width=0.0005)
    gradients = torch.autograd.grad(result.smooth_survival.sum(), (hole_width_x, plate_width_x))
    assert all(torch.isfinite(gradient) and gradient.abs() > 0 for gradient in gradients)


@pytest.mark.parametrize(
    "widths", [(0.0, 0.002, 0.010, 0.010), (0.002, 0.002, 0.002, 0.010),
               (0.002, 0.002, 0.010, 0.001)],
)
def test_finite_plate_rejects_nonphysical_dimensions(widths):
    with pytest.raises(ValueError, match="plate widths"):
        RectangularApertureFinite(0.5, *widths)
