import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from centrex_trajectories.adaptive_integrators import (
    dop853_step,
    hermite_interpolate,
    integrate_adaptive_z,
    rk45_step,
)


def _varying_acceleration(time, state):
    return torch.stack(
        (1.1 * torch.cos(time), torch.full_like(time, -0.3), torch.full_like(time, 0.2)),
        dim=1,
    )


def _scipy_rhs(_z, state):
    x, y, z, vx, vy, vz, time = state
    ax = 1.1 * np.cos(time)
    return np.array([vx / vz, vy / vz, 1.0, ax / vz, -0.3 / vz, 0.2 / vz, 1.0 / vz])


@pytest.mark.parametrize("method", ["rk45", "dop853"])
def test_adaptive_methods_match_scipy_with_variable_longitudinal_velocity(method):
    initial = torch.tensor(
        [[0.002, -0.003, 0.1, 0.4, -0.2, 1.2, 0.0],
         [-0.01, 0.005, 0.1, -0.1, 0.3, 0.8, 0.15]],
        dtype=torch.float64,
    )
    result = integrate_adaptive_z(
        _varying_acceleration,
        initial,
        0.8,
        method=method,
        initial_step=0.08,
        max_step=0.1,
        atol=1e-11,
        rtol=1e-10,
    )
    reference = np.stack(
        [
            solve_ivp(
                _scipy_rhs,
                (0.1, 0.8),
                row.numpy(),
                method="DOP853",
                atol=2e-13,
                rtol=2e-13,
            ).y[:, -1]
            for row in initial
        ]
    )
    np.testing.assert_allclose(result.final_state.detach().numpy(), reference, rtol=2e-8, atol=2e-10)
    assert result.accepted_steps > 0
    assert result.force_evaluations == (result.accepted_steps + result.rejected_steps) * (
        7 if method == "rk45" else 13
    )
    assert result.z[-1].item() == pytest.approx(0.8)


@pytest.mark.parametrize("stepper, nfev", [(rk45_step, 7), (dop853_step, 13)])
def test_embedded_step_returns_endpoint_derivatives_and_hermite_data(stepper, nfev):
    state = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.5, 2.0, 0.0]], dtype=torch.float64)
    step = stepper(lambda t, s: torch.zeros_like(s[:, 3:6]), 0.0, state, 0.1)
    assert step.force_evaluations == nfev
    assert step.error.shape == state.shape
    assert step.f_start.shape == state.shape and step.f_end.shape == state.shape
    torch.testing.assert_close(hermite_interpolate(step, 0.0), step.state_start)
    torch.testing.assert_close(hermite_interpolate(step, 1.0), step.state_end)


@pytest.mark.parametrize("method", ["rk45", "dop853"])
def test_adaptive_state_gradient_matches_finite_difference(method):
    initial = torch.tensor([[0.0, 0.0, 0.0, 0.2, 0.0, 0.5, 0.0]], dtype=torch.float64)
    acceleration_scale = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)

    def run(parameter):
        def acceleration(_time, state):
            return torch.stack(
                (parameter.expand_as(state[:, 0]), torch.zeros_like(state[:, 0]), torch.zeros_like(state[:, 0])),
                dim=1,
            )

        return integrate_adaptive_z(
            acceleration,
            initial,
            0.3,
            method=method,
            initial_step=0.03,
            atol=1e-12,
            rtol=1e-11,
        ).final_state[0, 0]

    result = run(acceleration_scale)
    gradient = torch.autograd.grad(result, acceleration_scale)[0]
    epsilon = 1e-4
    finite_difference = (run(torch.tensor(0.7 + epsilon, dtype=torch.float64)) - run(
        torch.tensor(0.7 - epsilon, dtype=torch.float64)
    )) / (2 * epsilon)
    torch.testing.assert_close(gradient, finite_difference, rtol=3e-5, atol=1e-7)


def test_mixed_batch_step_control_preserves_the_stiff_trajectory_tolerance():
    stiff = torch.tensor(
        [[0.001, 0.0, 0.0, 0.0, 0.0, 10.0, 0.0]], dtype=torch.float64
    )
    easy = torch.zeros((64, 7), dtype=torch.float64)
    easy[:, 5] = 10.0

    def harmonic(_time, state):
        return torch.stack(
            (-4000.0 * state[:, 0], torch.zeros_like(state[:, 0]),
             torch.zeros_like(state[:, 0])),
            dim=1,
        )

    options = dict(method="rk45", initial_step=0.1, atol=1e-11, rtol=1e-10)
    stiff_result = integrate_adaptive_z(harmonic, stiff, 1.0, **options)
    mixed_result = integrate_adaptive_z(
        harmonic, torch.cat((stiff, easy)), 1.0, **options
    )

    assert mixed_result.accepted_steps == stiff_result.accepted_steps
    assert mixed_result.rejected_steps == stiff_result.rejected_steps
    torch.testing.assert_close(
        mixed_result.final_state[0], stiff_result.final_state[0], rtol=0, atol=1e-13
    )


@pytest.mark.parametrize("vz", [0.0, -0.1])
@pytest.mark.parametrize("stepper", [rk45_step, dop853_step])
def test_z_step_rejects_zero_or_negative_vz(vz, stepper):
    state = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, vz, 0.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="vz > min_vz"):
        stepper(lambda t, s: torch.zeros_like(s[:, 3:6]), 0.0, state, 0.1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("method", ["rk45", "dop853"])
def test_adaptive_integrators_run_on_cuda(method):
    initial = torch.tensor(
        [[0.002, -0.003, 0.1, 0.4, -0.2, 1.2, 0.0]], dtype=torch.float64, device="cuda"
    )
    result = integrate_adaptive_z(
        _varying_acceleration, initial, 0.8, method=method, atol=1e-10, rtol=1e-9
    )
    assert result.final_state.device.type == "cuda"
    assert torch.isfinite(result.final_state).all()
