import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")

from centrex_trajectories.assembly import Alignment, Assembly  # noqa: E402
from centrex_trajectories.differentiable import (  # noqa: E402
    CircularAperture,
    ConstantAcceleration,
    ForceComponent,
    Segment,
    propagate_z,
    propagate_z_hard,
)


class _ConstantY(ForceComponent):
    """Numerical-path force with constant acceleration, for reference checks."""

    def __init__(self, acceleration=1.0):
        self.value = acceleration

    def acceleration(self, time, state):
        return torch.stack((torch.zeros_like(time), torch.ones_like(time) * self.value, torch.zeros_like(time)), dim=1)


def _source():
    return torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)


def test_steps_per_m_is_local_and_report_matches_one_and_ten_m_layouts():
    force = _ConstantY()
    segment = Segment(0.2, 0.8, force)
    one_m = propagate_z(_source(), 1.0, steps_per_m=10, forces=(segment,), z_save=(0.8,))
    ten_m = propagate_z(_source(), 10.0, steps_per_m=10, forces=(segment,), z_save=(0.8,))

    one_field = next(i for i in one_m.integration_report.intervals if i.z_start == 0.2)
    ten_field = next(i for i in ten_m.integration_report.intervals if i.z_start == 0.2)
    assert one_field.method == ten_field.method == "rk4"
    assert one_field.steps == ten_field.steps == 6
    assert one_field.collision_method == ten_field.collision_method == "none"
    assert one_field.dz == pytest.approx(0.1)
    assert ten_field.dz == pytest.approx(0.1)
    assert one_m.integration_report.intervals[-1].method == "exact"
    assert ten_m.integration_report.intervals[-1].method == "exact"
    assert torch.allclose(one_m.sampled_states[1], ten_m.sampled_states[1], atol=1e-13, rtol=0)
    assert "0.2-0.8" in ten_m.integration_report.to_markdown()
    assert ten_m.integration_report.to_dict()["intervals"][1]["method"] == "rk4"


def test_frozen_schedule_replays_counts_and_keeps_boundary_gradient_smooth():
    force = _ConstantY()

    def run(length, *, step_schedule=None, aperture_z=None):
        end = torch.tensor(length, dtype=torch.float64, requires_grad=True)
        apertures = () if aperture_z is None else (
            CircularAperture(torch.tensor(aperture_z, dtype=torch.float64), 1.0),
        )
        result = propagate_z(
            _source(),
            1.0,
            steps_per_m=10,
            step_schedule=step_schedule,
            forces=(Segment(0.1, end, force),),
            apertures=apertures,
        )
        return result.final_state[0, 1], end, result

    _, _, reference = run(0.7)
    frozen = reference.integration_report.step_schedule
    value, length, replay = run(0.701, step_schedule=frozen)
    default_value, _, default = run(0.701)
    assert next(i for i in replay.integration_report.intervals if i.z_start == 0.1).steps == 6
    assert next(i for i in default.integration_report.intervals if i.z_start == 0.1).steps == 7

    gradient = torch.autograd.grad(value, length)[0]
    epsilon = 1e-6
    high, _, _ = run(0.701 + epsilon, step_schedule=frozen)
    low, _, _ = run(0.701 - epsilon, step_schedule=frozen)
    finite_difference = (high - low) / (2 * epsilon)
    assert gradient.item() == pytest.approx(finite_difference.item(), rel=2e-5, abs=2e-7)

    # The aperture plane crosses the segment-stop boundary, changing boundary
    # order without changing the number of scheduled intervals.
    _, _, order_reference = run(0.7, aperture_z=0.5)
    with pytest.raises(ValueError, match="ordering cell"):
        run(0.7, step_schedule=order_reference.integration_report.step_schedule, aperture_z=0.8)


@pytest.mark.parametrize("hard", [False, True])
@pytest.mark.parametrize("numerical", [False, True])
def test_oblique_aperture_crossing_uses_trajectory_root(hard, numerical):
    theta = 0.35
    acceleration_y = 0.4
    alignment = Alignment(pivot_z=0.5, tilt_x=theta)
    aperture = CircularAperture(0.5, 0.01)
    assembly = Assembly((aperture,), alignment)
    source = torch.tensor([[0.02, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
    force = (
        (_ConstantY(acceleration_y),) if numerical
        else (ConstantAcceleration((0.0, acceleration_y, 0.0)),)
    )
    # The local plane equation is y*sin(theta) + (z - 0.5)*cos(theta) = 0.
    quadratic = 0.5 * acceleration_y * math.sin(theta)
    linear = math.cos(theta)
    expected_z = (-linear + math.sqrt(linear**2 + 4 * quadratic * 0.5 * linear)) / (2 * quadratic)
    propagate = propagate_z_hard if hard else propagate_z
    result = propagate(
        source,
        1.0,
        components=(assembly,),
        forces=force,
        steps_per_m=64,
        integrator="rk4",
    )
    if hard:
        assert result.hard_survival.tolist() == [False]
        assert result.rejection_kind.tolist() == [1]
        observed_z = result.rejection_z[0].item()
        assert observed_z == pytest.approx(expected_z, abs=2e-8)
    else:
        assert result.hard_survival.tolist() == [False]
    assert any("plane_intersection" in interval.collision_method
               for interval in result.integration_report.intervals)
