"""Exact propagation checks for explicitly declared constant accelerations."""

import pytest

torch = pytest.importorskip("torch")

from centrex_trajectories.differentiable import (  # noqa: E402
    Gravity,
    HarmonicForce,
    Segment,
    propagate_z,
    propagate_z_hard,
)


def test_transverse_gravity_matches_physical_time_solution_and_saves_planes():
    initial = torch.tensor(
        [[0.3, -0.2, 0.0, 1.5, -0.4, 8.0]], dtype=torch.float64
    )
    gravity = torch.tensor(-9.80665, dtype=torch.float64, requires_grad=True)
    result = propagate_z(
        initial,
        1.2,
        forces=(Gravity((0.0, gravity, 0.0)),),
        steps_per_m=1,
        z_save=[0.4, 0.9],
        record_path=True,
    )

    elapsed = torch.tensor(1.2 / 8.0, dtype=torch.float64)
    expected_y = initial[0, 1] + initial[0, 4] * elapsed + 0.5 * gravity * elapsed**2
    expected_vy = initial[0, 4] + gravity * elapsed
    torch.testing.assert_close(result.final_state[0, 1], expected_y)
    torch.testing.assert_close(result.final_state[0, 4], expected_vy)
    torch.testing.assert_close(
        result.sampled_z,
        torch.tensor([0.0, 0.4, 0.9, 1.2], dtype=torch.float64),
    )
    torch.testing.assert_close(result.sampled_states[-1], result.final_state)
    result.final_state[0, 1].backward()
    torch.testing.assert_close(gravity.grad, 0.5 * elapsed**2)


def test_axial_acceleration_has_exact_arrival_time_and_hard_path_agrees():
    initial = torch.tensor(
        [[0.0, 0.1, 0.0, 0.3, 0.2, 5.0]], dtype=torch.float64
    )
    force = Gravity((0.0, 0.0, 2.0))
    dense = propagate_z(initial, 1.0, steps_per_m=1, forces=(force,))
    hard = propagate_z_hard(initial, 1.0, steps_per_m=1, forces=(force,))
    expected_time = (
        torch.sqrt(torch.tensor(29.0, dtype=torch.float64)) - 5.0
    ) / 2
    torch.testing.assert_close(dense.final_time[0], expected_time)
    torch.testing.assert_close(dense.final_state[0, 5], torch.sqrt(torch.tensor(29.0, dtype=torch.float64)))
    torch.testing.assert_close(hard.final_time, dense.final_time)
    torch.testing.assert_close(hard.final_state, dense.final_state)


def test_no_force_path_does_not_silently_add_gravity():
    initial = torch.tensor(
        [[0.0, 0.25, 0.0, 0.0, 0.5, 10.0]], dtype=torch.float64
    )
    result = propagate_z(initial, 2.0, steps_per_m=2)
    torch.testing.assert_close(result.final_state[0, 1], torch.tensor(0.35, dtype=torch.float64))
    torch.testing.assert_close(result.final_state[0, 4], initial[0, 4])


def test_hard_volume_pruning_refreshes_gravity_batch_for_survivors():
    class XWall:
        start = 0.0
        stop = 0.75

        def signed_margin(self, state):
            return 0.2 - state[:, 0].abs()

    initial = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 10.0],
            [0.15, 0.0, 0.0, 3.0, 0.0, 10.0],
        ],
        dtype=torch.float64,
    )
    result = propagate_z_hard(
        initial,
        1.0,
        steps_per_m=4,
        forces=(Gravity((0.0, -1.0, 0.0)),),
        volumes=(XWall(),),
    )

    assert result.hard_survival.tolist() == [True, False]
    assert result.particle_ids.tolist() == [0]
    torch.testing.assert_close(result.final_state[0, 0], torch.tensor(0.0, dtype=torch.float64))
    assert result.final_state[0, 1] < 0


@pytest.mark.parametrize("propagate", [propagate_z, propagate_z_hard])
def test_only_active_lens_segment_uses_rk4(monkeypatch, propagate):
    from centrex_trajectories import differentiable

    counts = {"rk4": 0, "exact": 0}
    original_rk4 = differentiable._rk4_step
    original_exact = differentiable._constant_acceleration_step

    def count_rk4(*args, **kwargs):
        counts["rk4"] += 1
        return original_rk4(*args, **kwargs)

    def count_exact(*args, **kwargs):
        counts["exact"] += 1
        return original_exact(*args, **kwargs)

    monkeypatch.setattr(differentiable, "_rk4_step", count_rk4)
    monkeypatch.setattr(differentiable, "_constant_acceleration_step", count_exact)
    initial = torch.tensor([[0.001, 0.001, 0.0, 0.0, 0.0, 10.0]], dtype=torch.float64)
    result = propagate(
        initial,
        1.0,
        steps_per_m=8,
        forces=(
            Gravity(),
            Segment(0.25, 0.75, HarmonicForce((1.0, 1.0, 0.0))),
        ),
        backend="torch",
    )
    assert counts == {"rk4": 4, "exact": 2}
    assert result.final_state.shape == (1, 6)
