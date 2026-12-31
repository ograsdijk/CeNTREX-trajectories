import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")

from centrex_trajectories.differentiable import (  # noqa: E402
    CircularAperture,
    propagate_z,
    propagate_z_hard,
)
from centrex_trajectories.volume_geometry import Bore  # noqa: E402


class ConstantAcceleration:
    def __init__(self, acceleration):
        self.value = acceleration

    def acceleration(self, time, state):
        result = torch.zeros_like(state[:, 3:6])
        result[:, 0] = self.value
        return result


def beam(x=0.0, vx=0.0):
    state = torch.zeros((1, 6), dtype=torch.float64)
    state[:, 0] = x
    state[:, 3] = vx
    state[:, 5] = 1.0
    return state


def test_event_mode_finds_exit_and_reentry_between_clear_rk4_nodes():
    # RK4 exactly integrates x(z) = 4z(1-z) in one step. Both ends are clear,
    # but the trajectory crosses the bore wall twice between them.
    initial = beam(vx=4.0)
    bore = Bore(0.0, 0.0, 0.0, 1.0, 0.5)
    force = ConstantAcceleration(-8.0)

    hard_events = propagate_z_hard(
        initial,
        1.0,
        steps_per_m=1,
        forces=(force,),
        volumes=(bore,),
    )
    hard_nodes = propagate_z_hard(
        initial,
        1.0,
        steps_per_m=1,
        forces=(force,),
        volumes=(bore,),
        collision_detection="nodes",
    )
    dense_events = propagate_z(
        initial,
        1.0,
        steps_per_m=1,
        forces=(force,),
        volumes=(bore,),
    )

    expected_z = (1 - 2**-0.5) / 2
    assert hard_events.hard_survival.tolist() == [False]
    assert hard_nodes.hard_survival.tolist() == [True]
    assert dense_events.hard_survival.tolist() == [False]
    assert hard_events.rejection_index.tolist() == [0]
    assert hard_events.rejection_z.item() == pytest.approx(expected_z, abs=1e-9)
    assert hard_events.rejection_time.item() == pytest.approx(expected_z, abs=1e-9)
    assert hard_events.rejection_state[0, 0].item() == pytest.approx(0.5, abs=1e-9)
    assert hard_events.rejection_state[0, 3].item() == pytest.approx(2**1.5, abs=1e-8)
    assert not hard_events.rejection_state.requires_grad
    assert torch.isnan(hard_nodes.rejection_state).all()


def test_event_resolution_can_be_increased_for_a_narrow_excursion():
    # The peak is at z=.46, between the default 1/8 probes. The 8-probe run
    # misses this 0.001 m high excursion; 64 probes resolve it.
    initial = beam(vx=1.84)
    force = ConstantAcceleration(-4.0)
    radius = 1.84**2 / 8 - 0.001
    bore = Bore(0.0, 0.0, 0.0, 1.0, radius)

    coarse = propagate_z_hard(
        initial, 1.0, steps_per_m=1, forces=(force,), volumes=(bore,)
    )
    refined = propagate_z_hard(
        initial,
        1.0,
        steps_per_m=1,
        forces=(force,),
        volumes=(bore,),
        collision_substeps=64,
    )

    assert coarse.hard_survival.tolist() == [True]
    assert refined.hard_survival.tolist() == [False]


def test_first_crossing_wins_when_multiple_volumes_collide_in_one_step():
    initial = beam(vx=1.0)
    # Index 0 has the later crossing, so checking volumes in input order at
    # the first negative integration node would report the wrong geometry.
    volumes = (Bore(0.0, 0.0, 0.0, 1.0, 0.8), Bore(0.0, 0.0, 0.0, 1.0, 0.5))
    result = propagate_z_hard(initial, 1.0, steps_per_m=1, volumes=volumes)

    assert result.hard_survival.tolist() == [False]
    assert result.rejection_index.tolist() == [1]
    assert result.rejection_z.item() == pytest.approx(0.5, abs=1e-8)


def test_event_probes_keep_dense_smooth_survival_differentiable():
    radius = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    result = propagate_z(
        beam(vx=4.0),
        1.0,
        steps_per_m=1,
        forces=(ConstantAcceleration(-8.0),),
        volumes=(Bore(0.0, 0.0, 0.0, 1.0, radius),),
        smooth_width=0.1,
    )

    result.smooth_survival.sum().backward()
    assert radius.grad is not None
    assert torch.isfinite(radius.grad)
    assert radius.grad.item() > 0


def test_rejection_metadata_is_source_ordered_for_volume_aperture_and_survivor():
    initial = torch.cat((beam(), beam(vx=1.0), beam(x=0.3)), dim=0)
    result = propagate_z_hard(
        initial,
        1.0,
        steps_per_m=4,
        volumes=(Bore(0.0, 0.0, 0.0, 1.0, 0.5),),
        apertures=(CircularAperture(0.75, 0.2),),
    )

    assert result.hard_survival.tolist() == [True, False, False]
    assert result.rejection_kind.tolist() == [0, 2, 1]
    assert torch.isnan(result.rejection_state[0]).all()
    assert torch.isnan(result.rejection_time[0])
    assert torch.isnan(result.rejection_z[0])
    assert result.rejection_state[1, 2].item() == pytest.approx(result.rejection_z[1].item())
    assert result.rejection_state[1, 0].item() == pytest.approx(0.5, abs=1e-8)
    assert result.rejection_time[1].item() == pytest.approx(0.5, abs=1e-8)
    assert result.rejection_state[2, 2].item() == pytest.approx(0.75)
    assert result.rejection_time[2].item() == pytest.approx(0.75)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_event_collision_detection_runs_on_cuda():
    result = propagate_z_hard(
        beam(vx=4.0).cuda(),
        1.0,
        steps_per_m=1,
        forces=(ConstantAcceleration(-8.0),),
        volumes=(Bore(0.0, 0.0, 0.0, 1.0, 0.5),),
    )

    assert result.rejection_state.is_cuda
    assert result.rejection_time.is_cuda
    assert result.hard_survival.tolist() == [False]
    assert result.rejection_z.item() == pytest.approx((1 - 2**-0.5) / 2, abs=1e-9)


@pytest.mark.parametrize("propagator", [propagate_z, propagate_z_hard])
def test_collision_substeps_must_be_a_positive_integer(propagator):
    with pytest.raises(TypeError, match="collision_substeps must be an integer"):
        propagator(beam(), 1.0, collision_substeps=1.5)
    with pytest.raises(TypeError, match="collision_substeps must be an integer"):
        propagator(beam(), 1.0, collision_substeps=True)
    with pytest.raises(ValueError, match="collision_substeps must be at least 1"):
        propagator(beam(), 1.0, collision_substeps=0)
