"""Small physical checks for the two-pass inverse laser objective.

These tests exercise the same propagation and measurement adapter used by the
chunked fitting example. They stay deliberately small so they can run in the
normal test suite while checking gradients, chunk boundaries, and survival at
the actual observation plane.
"""

from __future__ import annotations

from argparse import Namespace

import pytest

torch = pytest.importorskip("torch")

from centrex_trajectories.differentiable import (  # noqa: E402
    Bore,
    CircularAperture,
    ElectricQuadrupole,
    Segment,
    propagate_z,
)
from Examples.inverse.chunked_laser_fit import two_pass_additive_objective  # noqa: E402
from Examples.inverse.laser_scan_adapter import (  # noqa: E402
    laser_height_traces_from_result,
)
from Examples.inverse.source_generation import make_torch_source  # noqa: E402
from Examples.inverse.production_scale_laser_fit import (  # noqa: E402
    SEED as INVERSE_SEED,
    make_physics as make_inverse_physics,
    make_source as make_inverse_source,
)
from benchmarks.run_pruning_benchmark import (  # noqa: E402
    SEED as FORWARD_SEED,
    _initial_states as make_forward_source,
    _make_physics as make_forward_physics,
)


DTYPE = torch.float64


def test_production_inverse_uses_the_benchmarked_source_and_lens_force():
    import numpy as np

    assert INVERSE_SEED == FORWARD_SEED
    for severity in ("severe", "mild"):
        actual = make_inverse_source(256, INVERSE_SEED, severity, DTYPE).numpy()
        np.testing.assert_array_equal(
            actual, make_forward_source(256, FORWARD_SEED, severity)
        )

    states = torch.tensor(
        [[0.001, -0.002, 0.3, 0.0, 0.0, 150.0],
         [0.030, 0.0, 0.5, 0.0, 0.0, 150.0]],
        dtype=DTYPE,
    )
    times = torch.zeros(2, dtype=DTYPE)
    legacy_compatible = Namespace(
        force_model="fast", lens_tilt_mrad=0.0,
        field_start=0.25, field_stop=0.75,
        field_evaluation_buffer_mm=0.0,
    )
    inverse_force = make_inverse_physics(
        torch.tensor(30_000.0, dtype=DTYPE), legacy_compatible
    )
    forward_force = make_forward_physics()["force"]
    torch.testing.assert_close(
        inverse_force.acceleration(times, states),
        forward_force.acceleration(times, states),
        rtol=1e-12, atol=1e-12,
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
)])
def test_torch_source_is_device_native_reproducible_and_distribution_equivalent(device):
    count = 20_000
    source = make_torch_source(count, 2468, "mild", DTYPE, device=device)
    repeated = make_torch_source(count, 2468, "mild", DTYPE, device=device)
    assert source.shape == (count, 6)
    assert source.device.type == torch.device(device).type
    torch.testing.assert_close(source, repeated, rtol=0.0, atol=0.0)
    assert torch.count_nonzero(source[:, 2]) == 0
    assert source[:, 5].min() >= 120.0
    assert source[:, 5].max() < 180.0

    # Loose population checks verify the intended independent Gaussian and
    # uniform distributions without comparing unlike NumPy/Torch sequences.
    assert source[:, 0].std().item() == pytest.approx(0.001, rel=0.04)
    assert source[:, 3].std().item() == pytest.approx(0.50, rel=0.04)
    assert source[:, 5].mean().item() == pytest.approx(150.0, abs=0.5)


def _source_batch() -> torch.Tensor:
    """Deterministic beamlet spanning clear and soft-edge bore trajectories."""
    x = torch.tensor(
        [-0.0090, -0.0070, -0.0045, -0.0020, 0.0010, 0.0035, 0.0055, 0.0075, 0.0090],
        dtype=DTYPE,
    )
    y = torch.tensor(
        [-0.0012, 0.0008, 0.0015, -0.0004, 0.0002, -0.0010, 0.0011, -0.0007, 0.0005],
        dtype=DTYPE,
    )
    vx = torch.tensor([-0.03, 0.01, 0.02, -0.01, 0.00, 0.03, -0.02, 0.01, -0.01], dtype=DTYPE)
    vy = torch.tensor([0.01, -0.02, 0.00, 0.02, -0.01, 0.01, -0.01, 0.00, 0.02], dtype=DTYPE)
    zeros = torch.zeros_like(x)
    vz = torch.full_like(x, 20.0)
    return torch.stack((x, y, zeros, vx, vy, vz), dim=1)


def _prediction(
    batch: torch.Tensor,
    source_offset: torch.Tensor,
    lens_gradient: torch.Tensor,
    bore_radius: torch.Tensor,
) -> torch.Tensor:
    initial = batch.clone()
    initial[:, 0] = initial[:, 0] + source_offset
    lens = ElectricQuadrupole(lens_gradient)
    result = propagate_z(
        initial,
        1.0,
        steps_per_m=32,
        forces=(Segment(0.18, 0.68, lens),),
        apertures=(CircularAperture(0.12, 0.014),),
        volumes=(Bore(0.0, 0.0, 0.25, 0.62, bore_radius),),
        z_save=(0.82,),
        smooth_width=0.0015,
        collision_substeps=4,
    )
    measured = laser_height_traces_from_result(
        result,
        scan_heights=torch.tensor([-0.0005, 0.0007], dtype=DTYPE),
        time_edges=torch.linspace(0.035, 0.075, 21, dtype=DTYPE),
        plane_index=1,
        physical_survival="smooth",
        footprint_width_x=0.014,
        footprint_width_y=0.003,
        smooth=True,
        spatial_edge_width=0.0005,
        time_edge_width=0.0003,
    )
    return measured["traces"]


def _target_trace() -> torch.Tensor:
    source = _source_batch()
    with torch.no_grad():
        return sum(
            (
                _prediction(chunk, torch.tensor(0.0004, dtype=DTYPE),
                            torch.tensor(900.0, dtype=DTYPE),
                            torch.tensor(0.0085, dtype=DTYPE))
                for chunk in source.split(3)
            ),
            torch.zeros((2, 20), dtype=DTYPE),
        )


def _objective_for_chunks(
    chunks: tuple[torch.Tensor, ...],
    source_offset: torch.Tensor,
    lens_gradient: torch.Tensor,
    bore_radius: torch.Tensor,
    target: torch.Tensor,
):
    def predict(batch):
        return _prediction(batch, source_offset, lens_gradient, bore_radius)

    def loss_from_total(trace):
        return (trace - target).square().mean()

    return two_pass_additive_objective(
        chunks, predict, loss_from_total,
        (source_offset, lens_gradient, bore_radius),
    )


def test_physical_two_pass_trace_gradient_matches_full_batch_and_finite_difference():
    source = _source_batch()
    target = _target_trace()
    source_offset = torch.tensor(-0.0002, dtype=DTYPE, requires_grad=True)
    lens_gradient = torch.tensor(650.0, dtype=DTYPE, requires_grad=True)
    bore_radius = torch.tensor(0.0080, dtype=DTYPE, requires_grad=True)

    chunked = _objective_for_chunks(
        tuple(source.split(3)), source_offset, lens_gradient, bore_radius, target
    )

    # The equivalent full-batch graph is the reference for exact chunked
    # reverse-mode accumulation, including all three trainable quantities.
    full_trace = _prediction(source, source_offset, lens_gradient, bore_radius)
    full_loss = (full_trace - target).square().mean()
    full_gradients = torch.autograd.grad(full_loss, (source_offset, lens_gradient, bore_radius))
    torch.testing.assert_close(chunked.prediction, full_trace.detach(), rtol=2e-11, atol=2e-12)
    torch.testing.assert_close(chunked.loss, full_loss.detach(), rtol=2e-11, atol=2e-12)
    for actual, expected in zip(chunked.gradients, full_gradients):
        torch.testing.assert_close(actual, expected, rtol=2e-8, atol=2e-11)

    # Independent centered differences check the derivatives through the
    # source offset and lens field parameter, rather than only comparing two
    # autograd paths that could share the same mistake.
    def scalar_loss(offset_value: float, lens_value: float) -> torch.Tensor:
        with torch.no_grad():
            total = sum(
                (_prediction(c, torch.tensor(offset_value, dtype=DTYPE),
                             torch.tensor(lens_value, dtype=DTYPE), bore_radius.detach())
                 for c in source.split(3)),
                torch.zeros_like(target),
            )
            return (total - target).square().mean()

    offset_step = 2e-6
    lens_step = 2e-2
    finite_difference_offset = (
        scalar_loss(source_offset.item() + offset_step, lens_gradient.item())
        - scalar_loss(source_offset.item() - offset_step, lens_gradient.item())
    ) / (2 * offset_step)
    finite_difference_lens = (
        scalar_loss(source_offset.item(), lens_gradient.item() + lens_step)
        - scalar_loss(source_offset.item(), lens_gradient.item() - lens_step)
    ) / (2 * lens_step)
    torch.testing.assert_close(
        chunked.gradients[0], finite_difference_offset, rtol=2e-3, atol=2e-7
    )
    torch.testing.assert_close(
        chunked.gradients[1], finite_difference_lens, rtol=3e-3, atol=2e-8
    )
    assert chunked.gradients[2].abs() > 1e-9


def test_physical_two_pass_prediction_and_gradients_do_not_depend_on_chunk_size():
    source = _source_batch()
    target = _target_trace()
    values = (
        torch.tensor(0.0001, dtype=DTYPE, requires_grad=True),
        torch.tensor(720.0, dtype=DTYPE, requires_grad=True),
        torch.tensor(0.0082, dtype=DTYPE, requires_grad=True),
    )
    one_chunk = _objective_for_chunks((source,), *values, target)
    uneven_chunks = _objective_for_chunks(tuple(source.split(4)), *values, target)

    torch.testing.assert_close(one_chunk.prediction, uneven_chunks.prediction, rtol=2e-11, atol=2e-12)
    torch.testing.assert_close(one_chunk.loss, uneven_chunks.loss, rtol=2e-11, atol=2e-12)
    for actual, expected in zip(one_chunk.gradients, uneven_chunks.gradients):
        torch.testing.assert_close(actual, expected, rtol=2e-8, atol=2e-11)


def test_physical_laser_observation_uses_survival_at_its_plane():
    initial = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0, 0.0, 20.0]], dtype=DTYPE
    )
    # The observation plane precedes a deliberately missed downstream stop.
    # Its laser count must include this particle even though final survival is
    # false, for both the stage-wise hard mask and cumulative smooth weight.
    result = propagate_z(
        initial,
        1.0,
        steps_per_m=16,
        z_save=(0.5,),
        apertures=(CircularAperture(0.8, 0.001, center=(0.1, 0.0)),),
        smooth_width=0.001,
    )
    assert result.sampled_hard_survival[1, 0].item() is True
    assert result.hard_survival[0].item() is False
    kwargs = dict(
        scan_heights=torch.tensor([0.0], dtype=DTYPE),
        time_edges=torch.tensor([0.0, 0.1], dtype=DTYPE),
        plane_index=1,
        footprint_width_x=1.0,
        footprint_width_y=1.0,
    )
    hard = laser_height_traces_from_result(result, physical_survival="hard", **kwargs)
    smooth = laser_height_traces_from_result(result, physical_survival="smooth", **kwargs)
    torch.testing.assert_close(hard["integrated"], torch.tensor([1.0], dtype=DTYPE))
    assert smooth["integrated"].item() > 0.99
