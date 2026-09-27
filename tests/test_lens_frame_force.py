"""Field activation and safety in a finite tilted lens-frame region."""

import pytest

torch = pytest.importorskip("torch")

from centrex_trajectories.lens_frame_force import LensFrameSegment  # noqa: E402
from centrex_trajectories.volume_geometry import TiltedBore  # noqa: E402


def test_tilted_field_region_masks_by_local_axial_coordinate_and_radius():
    tilt = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
    region = TiltedBore(0.0, 0.0, 0.0, 0.4, 0.02, tilt=tilt, pivot_z=0.5)

    class CoordinateForce:
        def acceleration(self, time, state):
            del time
            assert bool((state[:, 0].abs() <= 0.02).all())
            return state[:, :3]

    force = LensFrameSegment(CoordinateForce(), region)
    local_z = torch.tensor(0.2, dtype=torch.float64)
    c, s = torch.cos(tilt.detach()), torch.sin(tilt.detach())
    on_axis = torch.tensor(
        [[0.0, s * local_z, 0.5 + c * local_z, 0.0, 0.0, 10.0]],
        dtype=torch.float64,
    )
    before = on_axis.clone()
    before[:, 2] = 0.1
    off_axis = on_axis.clone()
    off_axis[:, 0] = 1.0
    states = torch.cat((on_axis, before, off_axis), dim=0)
    acceleration = force.acceleration(torch.zeros(3, dtype=torch.float64), states)
    torch.testing.assert_close(acceleration[0], on_axis[0, :3])
    torch.testing.assert_close(acceleration[1:], torch.zeros((2, 3), dtype=torch.float64))
    acceleration[0, 1].backward()
    assert torch.isfinite(tilt.grad)


def test_tilted_field_region_bounds_cover_local_cylinder():
    region = TiltedBore(0.0, 0.0, 0.1, 0.5, 0.02, tilt=0.2, pivot_z=0.3)
    low, high = region.lab_z_bounds()
    assert low < 0.3 + 0.1 * torch.cos(torch.tensor(0.2))
    assert high > 0.3 + 0.5 * torch.cos(torch.tensor(0.2))
