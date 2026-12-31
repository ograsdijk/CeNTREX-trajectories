import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")

from centrex_trajectories.assembly import (  # noqa: E402
    Alignment,
    Assembly,
    FittedPolynomialLens,
    TiltedCircularAperture,
    compile_components,
)
from centrex_trajectories.differentiable import (  # noqa: E402
    Aperture,
    CircularAperture,
    DoubleRichardsProfile,
)
from centrex_trajectories.volume_geometry import Bore, TiltedBore  # noqa: E402


def _lens():
    profile = DoubleRichardsProfile(-0.2, 0.2, 0.0, 1.0, 0.2, 20.0, 3.0)
    return FittedPolynomialLens(
        voltage=torch.tensor(100.0, dtype=torch.float64, requires_grad=True),
        potential_xy_coefficients=torch.tensor([[0.0, 0.0], [0.0, 2.0]], dtype=torch.float64),
        axial_profile=profile,
        field_start=0.1,
        field_stop=0.9,
        field_radius=0.01,
        bore_radius=0.02,
        bore_start=0.2,
        bore_stop=0.8,
        mass=1.0,
    )


def test_fitted_lens_expands_force_guard_and_distinct_physical_bore():
    lens = _lens()
    assembly = Assembly(
        (lens,),
        Alignment(pivot_z=0.5, offset_x=0.001, offset_y=-0.002, tilt_x=0.2),
    )
    forces, apertures, volumes = compile_components((assembly,))

    assert len(forces) == 1
    assert not apertures
    assert len(volumes) == 1
    field = forces[0]
    assert field.region.radius == lens.field_radius
    assert field.region.radius != volumes[0].radius
    assert field.region.tilt == pytest.approx(0.2)
    assert volumes[0].tilt == pytest.approx(0.2)
    low, high = field.lab_z_bounds()
    radial_extent = math.sin(0.2) * lens.field_radius
    assert low.item() == pytest.approx(0.5 - 0.4 * math.cos(0.2) - radial_extent, abs=1e-12)
    assert high.item() == pytest.approx(0.5 + 0.4 * math.cos(0.2) + radial_extent, abs=1e-12)

    # A field evaluation stays attached to the optimized voltage.
    state = torch.tensor([[0.001, -0.002, 0.5, 0.0, 0.0, 10.0]], dtype=torch.float64)
    acceleration = field.acceleration(torch.zeros(1, dtype=torch.float64), state)
    acceleration.square().sum().backward()
    assert lens.voltage.grad is not None
    assert torch.isfinite(lens.voltage.grad)


def test_aligned_circular_aperture_exposes_oblique_plane_event_geometry():
    alignment = Alignment(
        pivot_z=1.0,
        offset_x=0.003,
        offset_y=-0.004,
        tilt_x=0.2,
        tilt_y=-0.1,
    )
    aperture = CircularAperture(1.5, 0.01, center=(0.0, 0.0))
    _, apertures, _ = Assembly((aperture,), alignment).expand()
    assert len(apertures) == 1
    tilted = apertures[0]
    assert isinstance(tilted, TiltedCircularAperture)

    # A point on the transformed axis at the aperture station lies in the
    # opening; points displaced in either local transverse direction do not.
    rotation = tilted._rotation(torch.zeros((), dtype=torch.float64))
    center = tilted._plane_center(torch.zeros((), dtype=torch.float64))
    axis = torch.cat((center, torch.zeros(3, dtype=torch.float64))).reshape(1, 6)
    assert tilted.plane_signed_distance(axis).item() == pytest.approx(0.0, abs=1e-14)
    assert tilted.signed_margin(axis).item() == pytest.approx(0.01)
    local_x = torch.tensor([0.02, 0.0, 0.0], dtype=torch.float64)
    outside = (center + rotation @ local_x).reshape(1, 3)
    outside = torch.cat((outside, torch.zeros((1, 3), dtype=torch.float64)), dim=1)
    assert tilted.signed_margin(outside).item() == pytest.approx(-0.01)

    upstream = center - rotation[:, 2] * 0.1
    downstream = center + rotation[:, 2] * 0.1
    state0 = torch.cat((upstream, torch.zeros(3, dtype=torch.float64))).reshape(1, 6)
    state1 = torch.cat((downstream, torch.zeros(3, dtype=torch.float64))).reshape(1, 6)
    crossed, fraction = tilted.crossing_fraction(state0, state1)
    assert crossed.tolist() == [True]
    assert fraction.item() == pytest.approx(0.5)
    z_low, z_high = tilted.lab_z_bounds()
    assert z_low.item() < center[2].item() < z_high.item()


def test_assembly_fails_explicitly_for_unsupported_transforms():
    class Custom(Aperture):
        pass

    with pytest.raises(NotImplementedError, match="Custom"):
        Assembly((Custom(0.5),), Alignment(pivot_z=0.5, offset_x=0.01)).expand()

    from centrex_trajectories.differentiable import Gravity, Segment

    with pytest.raises(NotImplementedError, match="translated or tilted"):
        Assembly(
            (Segment(0.2, 0.8, Gravity()),),
            Alignment(offset_x=0.01),
        ).expand()


def test_assembly_aligns_transport_bore_with_lens_and_aperture():
    offset_x = torch.tensor(0.003, dtype=torch.float64, requires_grad=True)
    offset_y = torch.tensor(-0.002, dtype=torch.float64, requires_grad=True)
    transport_bore = Bore(0.001, 0.004, 1.0, 1.5, 0.02)
    aperture = CircularAperture(1.2, 0.01)
    assembly = Assembly(
        (_lens(), transport_bore, aperture),
        Alignment(
            pivot_z=1.0,
            offset_x=offset_x,
            offset_y=offset_y,
            tilt_x=0.15,
        ),
    )
    forces, apertures, volumes = assembly.expand()

    assert len(forces) == 1
    assert len(apertures) == 1
    assert isinstance(apertures[0], TiltedCircularAperture)
    assert len(volumes) == 2  # fitted lens bore and the transport bore
    fitted_bore, aligned_transport_bore = volumes
    assert isinstance(fitted_bore, TiltedBore)
    assert isinstance(aligned_transport_bore, TiltedBore)
    assert aligned_transport_bore.x is not None
    assert aligned_transport_bore.tilt == pytest.approx(0.15)
    assert aligned_transport_bore.pivot_z == 1.0
    assert aligned_transport_bore.start == pytest.approx(0.0)
    assert aligned_transport_bore.stop == pytest.approx(0.5)

    # Translation parameters remain connected through assembly expansion and
    # the transformed bore margin.
    local_z = 0.25
    aligned_y = -0.002 + 0.004 + math.tan(0.15) * local_z
    state = torch.tensor(
        [[0.009, aligned_y, 1.25, 0.0, 0.0, 1.0]], dtype=torch.float64
    )
    aligned_transport_bore.signed_margin(state).sum().backward()
    assert offset_x.grad is not None
    assert offset_x.grad.item() == pytest.approx(1.0, abs=1e-12)


def test_pretilted_bore_allows_translation_but_rejects_second_tilt():
    bore = TiltedBore(0.0, 0.0, -0.2, 0.2, 0.02, tilt=0.1, pivot_z=0.5)
    translated = Assembly(
        (bore,), Alignment(pivot_z=0.5, offset_x=0.003, offset_y=-0.002)
    ).expand()[2][0]
    assert translated.tilt == pytest.approx(0.1)
    assert translated.pivot_z == 0.5
    assert translated.x == pytest.approx(0.003)

    with pytest.raises(NotImplementedError, match="already tilted"):
        Assembly((bore,), Alignment(pivot_z=0.5, tilt_x=0.2)).expand()
