"""Guard the lens-frame convention in the production inverse example."""

from argparse import Namespace

import pytest

torch = pytest.importorskip("torch")

from Examples.inverse.production_scale_laser_fit import (  # noqa: E402
    LENS_BORE_RADIUS_M, make_physics,
)


def test_example_force_and_field_region_share_tilt_and_profile_origin():
    args = Namespace(force_model="full_potential", lens_tilt_mrad=5.0,
                     field_start=0.05, field_stop=0.95,
                     field_evaluation_buffer_mm=1.0)
    voltage = torch.tensor(30_000.0, dtype=torch.float64, requires_grad=True)
    segment = make_physics(voltage, args)
    force, region = segment.force, segment.region
    assert abs(force.tilt - 0.005) < 1e-15
    assert abs(region.tilt - force.tilt) < 1e-15
    assert force.pivot_z == region.pivot_z == 0.5
    assert region.radius - LENS_BORE_RADIUS_M == pytest.approx(0.001)
    assert float(force.potential_z(torch.tensor(0., dtype=torch.float64))) > 0.99
    assert float(force.potential_z(torch.tensor(-0.45, dtype=torch.float64))) < 1e-3
