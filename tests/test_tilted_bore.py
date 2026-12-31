import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")

from centrex_trajectories.analytic_collisions import (  # noqa: E402
    constant_acceleration_state,
    first_hit_constant_acceleration,
    minimum_margin_constant_acceleration,
)
from centrex_trajectories.differentiable import Gravity, propagate_z  # noqa: E402
from centrex_trajectories.volume_geometry import Bore, TiltedBore  # noqa: E402


def state_from_lens_frame(
    *, x, y, z, vx=0.0, vy=0.0, vz=0.0, center=(0.0, 0.0), tilt=0.0, pivot_z=0.0
):
    c, s = math.cos(tilt), math.sin(tilt)
    x0, y0 = center
    return torch.tensor(
        [[
            x0 + x,
            y0 + c * y + s * z,
            pivot_z - s * y + c * z,
            vx,
            c * vy + s * vz,
            -s * vy + c * vz,
        ]],
        dtype=torch.float64,
    )


def test_zero_tilt_matches_bore_and_preserves_open_ends():
    state = torch.tensor(
        [[0.1, -0.2, 1.5, 0.0, 0.0, 1.0], [0.1, 0.0, 2.1, 0, 0, 1]],
        dtype=torch.float64,
    )
    bore = Bore(0.0, -0.2, 1.0, 2.0, 0.5)
    tilted = TiltedBore(0.0, -0.2, 1.0, 2.0, 0.5)

    assert torch.equal(tilted.signed_margin(state), bore.signed_margin(state))
    low, high = tilted.lab_z_bounds()
    assert low.item() == pytest.approx(1.0)
    assert high.item() == pytest.approx(2.0)


def test_tilted_margin_uses_lens_coordinates_and_reports_lab_extent():
    angle = math.pi / 4
    volume = TiltedBore(
        0.1, -0.2, 0.0, 1.0, 0.5, tilt=angle, pivot_z=2.0
    )
    state = state_from_lens_frame(
        x=0.3,
        y=0.4,
        z=0.5,
        center=(0.1, -0.2),
        tilt=angle,
        pivot_z=2.0,
    )

    assert volume.signed_margin(state).item() == pytest.approx(0.0, abs=1e-14)
    low, high = volume.lab_z_bounds()
    radial_projection = math.sin(angle) * 0.5
    assert low.item() == pytest.approx(2.0 - radial_projection)
    assert high.item() == pytest.approx(2.0 + math.cos(angle) + radial_projection)

    outside_end = state_from_lens_frame(
        x=0.0, y=0.0, z=1.1, center=(0.1, -0.2), tilt=angle, pivot_z=2.0
    )
    assert volume.signed_margin(outside_end).item() == pytest.approx(1.0e6)


def test_analytic_tilted_bore_side_and_axial_entry_events_preserve_lab_state():
    tilt, pivot = 0.37, 1.4
    volume = TiltedBore(0.1, -0.2, 0.0, 1.0, 0.5, tilt=tilt, pivot_z=pivot)

    side_state = state_from_lens_frame(
        x=0.0,
        y=0.0,
        z=0.5,
        vx=1.0,
        center=(0.1, -0.2),
        tilt=tilt,
        pivot_z=pivot,
    )
    hit, tau = first_hit_constant_acceleration(
        volume, side_state, 0.0, 1.0, (0.0, 0.0, 0.0)
    )
    assert hit.tolist() == [True]
    assert tau.item() == pytest.approx(0.5, abs=1e-10)
    event_state = constant_acceleration_state(side_state, (0.0, 0.0, 0.0), tau)
    assert event_state[0, 0].item() == pytest.approx(0.6, abs=1e-10)
    assert volume.signed_margin(event_state).item() == pytest.approx(0.0, abs=1e-9)

    end_state = state_from_lens_frame(
        x=0.6,
        y=0.0,
        z=-0.5,
        vz=1.0,
        center=(0.1, -0.2),
        tilt=tilt,
        pivot_z=pivot,
    )
    end_hit, end_tau = first_hit_constant_acceleration(
        volume, end_state, 0.0, 1.0, (0.0, 0.0, 0.0)
    )
    assert end_hit.tolist() == [True]
    assert end_tau.item() == pytest.approx(0.5, abs=1e-10)


def test_tilted_bore_rotates_constant_acceleration_into_lens_frame():
    tilt = 0.42
    volume = TiltedBore(0.0, 0.0, 0.0, 1.0, 0.5, tilt=tilt)
    state = state_from_lens_frame(x=0.0, y=0.0, z=0.5, vy=1.0, tilt=tilt)
    # Lens-frame acceleration (0, -0.2, 0), rotated back into lab y/z.
    acceleration = (0.0, -0.2 * math.cos(tilt), 0.2 * math.sin(tilt))
    hit, tau = first_hit_constant_acceleration(
        volume, state, 0.0, 1.0, acceleration
    )
    expected = (1.0 - math.sqrt(0.8)) / 0.2

    assert hit.tolist() == [True]
    assert tau.item() == pytest.approx(expected, abs=1e-9)
    event_state = constant_acceleration_state(state, acceleration, tau)
    assert volume.signed_margin(event_state).item() == pytest.approx(0.0, abs=1e-8)


def test_tilted_bore_near_grazing_event_and_angle_radius_gradients():
    radius = 0.5
    impact = radius - 1e-7
    volume = TiltedBore(0.0, 0.0, 0.0, 1.0, radius, tilt=0.0)
    state = state_from_lens_frame(x=0.0, y=impact, z=0.5, vx=1.0)
    hit, tau = first_hit_constant_acceleration(volume, state, 0.0, 1.0, (0, 0, 0))
    expected = math.sqrt(radius**2 - impact**2)
    assert hit.tolist() == [True]
    assert tau.item() == pytest.approx(expected, abs=2e-7)

    angle = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
    grad_radius = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    grad_volume = TiltedBore(
        0.0,
        0.0,
        -2.0,
        2.0,
        grad_radius,
        tilt=angle,
        pivot_z=0.0,
    )
    stationary = torch.tensor([[0.2, 0.3, 0.5, 0, 0, 0]], dtype=torch.float64)
    margin = minimum_margin_constant_acceleration(
        grad_volume, stationary, 1.0, (0.0, 0.0, 0.0)
    )
    margin.sum().backward()

    assert grad_radius.grad.item() == pytest.approx(1.0, abs=1e-10)
    assert angle.grad is not None and torch.isfinite(angle.grad)
    assert abs(angle.grad.item()) > 1e-3


def test_smooth_survival_sees_hits_at_the_ends_of_a_tilted_bore():
    # Many of these particles hit exactly where they cross an end of the bore
    generator = torch.Generator().manual_seed(0)
    n = 500
    state = torch.zeros(n, 6, dtype=torch.float64)
    state[:, :2] = 0.24 * torch.rand(n, 2, dtype=torch.float64, generator=generator) - 0.12
    state[:, 3:5] = 0.12 * torch.randn(n, 2, dtype=torch.float64, generator=generator)
    state[:, 5] = 1.0 + torch.rand(n, dtype=torch.float64, generator=generator)
    bore = TiltedBore(0.0, 0.0, -0.3, 0.3, 0.1, tilt=0.05, pivot_z=0.6)
    result = propagate_z(
        state, 1.3, volumes=(bore,), forces=(Gravity((0.0, -0.1, 0.0)),)
    )
    assert 0 < int(result.hard_survival.sum()) < n
    assert torch.equal(result.smooth_survival >= 0.5, result.hard_survival)
