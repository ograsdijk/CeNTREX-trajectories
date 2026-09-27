import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")

from centrex_trajectories.rkn_integrators import (  # noqa: E402
    integrate_to_z,
    rk4_time_step,
    rkn4_step,
    velocity_verlet_step,
)


class ConstantAcceleration:
    def __init__(self, values):
        self.values = values
        self.calls = 0

    def __call__(self, time, state):
        self.calls += 1
        return torch.as_tensor(self.values, dtype=state.dtype, device=state.device).expand(
            state.shape[0], 3
        )


def state_batch(n=1, *, device="cpu", dtype=torch.float64):
    state = torch.zeros((n, 7), dtype=dtype, device=device)
    state[:, 2] = 0.2
    state[:, 5] = 2.0
    return state


def test_step_kernels_advance_all_coordinates_for_constant_acceleration():
    initial = state_batch()
    initial[0, :6] = torch.tensor([0.2, -0.1, 0.2, 0.4, 0.3, 2.0])
    force = ConstantAcceleration((0.5, -0.2, 0.8))
    expected = initial.clone()
    dt = 0.25
    expected[:, :3] += dt * initial[:, 3:6] + 0.5 * dt**2 * torch.tensor(
        [[0.5, -0.2, 0.8]], dtype=torch.float64
    )
    expected[:, 3:6] += dt * torch.tensor([[0.5, -0.2, 0.8]], dtype=torch.float64)
    expected[:, 6] += dt

    for stepper in (velocity_verlet_step, rkn4_step, rk4_time_step):
        force.calls = 0
        result = stepper(force, initial, dt)
        assert torch.allclose(result, expected, atol=1e-13, rtol=1e-13)
        assert force.calls == (2 if stepper is velocity_verlet_step else 4)


def harmonic_acceleration(omega2):
    def acceleration(time, state):
        return -omega2 * state[:, :3]

    return acceleration


def _integrate_steps(stepper, force, state, dt, n_steps):
    current = state
    for _ in range(n_steps):
        current = stepper(force, current, dt)
    return current


def test_rkn4_is_fourth_order_and_equal_force_cost_to_time_rk4():
    omega = 2.3
    force = harmonic_acceleration(omega**2)
    initial = state_batch()
    initial[0, 0], initial[0, 3] = 0.7, -0.15
    duration = 1.2
    exact_x = 0.7 * math.cos(omega * duration) - 0.15 / omega * math.sin(omega * duration)
    exact_vx = -0.7 * omega * math.sin(omega * duration) - 0.15 * math.cos(omega * duration)

    errors = {}
    for stepper in (rkn4_step, rk4_time_step, velocity_verlet_step):
        coarse = _integrate_steps(stepper, force, initial, duration / 12, 12)
        fine = _integrate_steps(stepper, force, initial, duration / 24, 24)
        exact = torch.tensor([exact_x, exact_vx], dtype=torch.float64)
        coarse_error = torch.max(torch.abs(coarse[0, [0, 3]] - exact))
        fine_error = torch.max(torch.abs(fine[0, [0, 3]] - exact))
        errors[stepper] = (coarse_error.item(), fine_error.item())

    rkn_ratio = errors[rkn4_step][0] / errors[rkn4_step][1]
    rk4_ratio = errors[rk4_time_step][0] / errors[rk4_time_step][1]
    verlet_ratio = errors[velocity_verlet_step][0] / errors[velocity_verlet_step][1]
    assert rkn_ratio > 12
    assert rk4_ratio > 12
    assert 3.2 < verlet_ratio < 5.0
    # RKN4 and RK4 use four acceleration callback evaluations each per step.
    assert errors[rkn4_step][1] < 1e-5
    assert errors[rk4_time_step][1] < 1e-5


def full_potential_like(time, state):
    acceleration = torch.zeros_like(state[:, 3:6])
    acceleration[:, 0] = -0.3 * state[:, 0]
    acceleration[:, 2] = 0.4 + 0.2 * state[:, 2]
    return acceleration


def fine_z_rk4(acceleration, state, target_z, n_steps=4096):
    """High-resolution z-domain RK4 reference for time-domain comparisons."""
    h = (target_z - state[0, 2]) / n_steps

    def rhs(value):
        vz = value[:, 5]
        physical = acceleration(value[:, 6], value[:, :6])
        return torch.cat(
            (value[:, 3:6] / vz[:, None], physical / vz[:, None], 1 / vz[:, None]),
            dim=1,
        )

    current = state
    for _ in range(n_steps):
        k1 = rhs(current)
        k2 = rhs(current + 0.5 * h * k1)
        k3 = rhs(current + 0.5 * h * k2)
        k4 = rhs(current + h * k3)
        current = current + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return torch.cat((current[:, :2], torch.full_like(current[:, 2:3], target_z), current[:, 3:]), dim=1)


def test_integrate_to_z_handles_longitudinal_force_and_lands_batch_on_shared_plane():
    initial = state_batch(2)
    initial[:, 0] = torch.tensor([0.3, -0.2])
    initial[:, 3] = torch.tensor([0.1, 0.25])
    initial[:, 5] = torch.tensor([1.1, 1.8])
    target_z = 1.0
    reference = fine_z_rk4(full_potential_like, initial, target_z)

    coarse = integrate_to_z(
        full_potential_like, initial, target_z, 0.08, method="rkn4"
    )
    fine = integrate_to_z(
        full_potential_like, initial, target_z, 0.04, method="rkn4"
    )
    assert torch.equal(fine.final_state[:, 2], torch.full((2,), target_z, dtype=torch.float64))
    assert torch.all(fine.final_state[:, 5] > initial[:, 5])
    coarse_error = torch.max(torch.abs(coarse.final_state[:, :6] - reference[:, :6]))
    fine_error = torch.max(torch.abs(fine.final_state[:, :6] - reference[:, :6]))
    assert fine_error < coarse_error / 8
    assert fine.force_evaluations == 4 * fine.steps


def test_common_plane_root_and_force_parameter_keep_gradients():
    omega2 = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    target_z = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    initial = state_batch()
    initial[0, 0] = 0.4
    initial[0, 3] = 0.2
    result = integrate_to_z(
        harmonic_acceleration(omega2),
        initial,
        target_z,
        0.05,
        method="rkn4",
    )
    result.final_state[0, 0].backward()

    assert result.final_state[0, 2].item() == pytest.approx(target_z.item())
    assert omega2.grad is not None and torch.isfinite(omega2.grad)
    assert target_z.grad is not None and torch.isfinite(target_z.grad)
    assert abs(target_z.grad.item()) > 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_integrators_run_on_cuda():
    initial = state_batch(2, device="cuda")
    for stepper in (velocity_verlet_step, rkn4_step, rk4_time_step):
        result = stepper(full_potential_like, initial, 0.1)
        assert result.is_cuda
    result = integrate_to_z(full_potential_like, initial, 0.8, 0.1, method="rkn4")
    assert result.final_state.is_cuda
    assert torch.allclose(
        result.final_state[:, 2], torch.full((2,), 0.8, device="cuda", dtype=torch.float64)
    )
