"""Ensure comparison runs use the corrected production lens coordinates."""

import pytest

torch = pytest.importorskip("torch")

from benchmarks.run_integrator_accuracy_benchmark import (  # noqa: E402
    BORE_RADIUS_M, FIELD_EVALUATION_BUFFER_M, _make_physics,
)
from benchmarks.compare_field_cutoffs import (  # noqa: E402
    FIELD_EVALUATION_GUARD_M, make_force_region,
)
from centrex_trajectories import differentiable as backend  # noqa: E402


@pytest.mark.parametrize("tilt", [0.0, 0.005])
def test_benchmark_profile_is_centered_on_mechanical_lens(tilt):
    model = _make_physics(torch, backend, "cpu", torch.float64,
                          "full_potential", "dop853", 0.05, 0.95, tilt)
    segment = model["forces"][1]
    assert isinstance(segment, backend.LensFrameSegment)
    assert segment.force.pivot_z == pytest.approx(0.5)
    assert segment.region.pivot_z == pytest.approx(0.5)
    assert segment.region.radius - BORE_RADIUS_M == pytest.approx(FIELD_EVALUATION_BUFFER_M)
    assert float(segment.force.potential_z(torch.tensor(0., dtype=torch.float64))) > 0.99
    assert float(segment.force.potential_z(torch.tensor(-0.45, dtype=torch.float64))) < 1e-3


def test_near_wall_contact_converges_with_field_evaluation_guard():
    # A ray that reaches the side wall after entering the tilted bore.
    source = torch.tensor([[-0.01626887720298571, -0.01526246942349552,
                            0., -0.8239518485951187, 0.2904894049668727,
                            179.5204571162596]], dtype=torch.float64)
    results = []
    for method, steps in (("rk4", 256), ("dop853", 64)):
        model = _make_physics(torch, backend, "cpu", torch.float64,
                              "full_potential", method, 0.05, 0.95, 0.005)
        result = backend.propagate_z_hard(
            source, 1., steps_per_m=steps, integrator=method,
            forces=model["forces"], volumes=(model["bore"],),
            z_save=(0.1, 0.25, 0.75, 1.),
        )
        assert result.rejection_kind.item() == 2
        results.append(result)
    assert abs(results[0].rejection_z.item() - results[1].rejection_z.item()) < 2e-5


def test_cutoff_comparison_keeps_force_guard_beyond_physical_bore():
    segment = make_force_region(0.05, 0.95, 30_000.0, 0.005)
    assert segment.region.radius - BORE_RADIUS_M == pytest.approx(FIELD_EVALUATION_GUARD_M)
    assert segment.region.pivot_z == pytest.approx(0.5)
