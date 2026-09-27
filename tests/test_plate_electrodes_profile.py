import pytest
import torch

from centrex_trajectories.analytic_collisions import minimum_margin_constant_acceleration
from centrex_trajectories.differentiable import Gravity, propagate_z
from centrex_trajectories.plate_electrodes_profile import optimized_plate_margin
from centrex_trajectories.plate_electrodes_profile import MemoryLightPlateElectrodes
from centrex_trajectories.volume_geometry import PlateElectrodes


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_memory_light_plate_margin_matches_values_and_first_order_gradients(dtype):
    torch.manual_seed(4103)
    state = torch.randn((512, 6), dtype=dtype)
    state[:, :3] *= 0.2
    state[:, 3:] *= 0.3
    state.requires_grad_()
    geometry = [
        torch.tensor(value, dtype=dtype, requires_grad=True)
        for value in (0.03, -0.06, -0.28, 0.42, 0.13, 0.07)
    ]
    plate = PlateElectrodes(*geometry)

    reference = plate.signed_margin(state)
    reference_gradients = torch.autograd.grad(
        reference.square().sum(), (state, *geometry), retain_graph=False
    )
    candidate = optimized_plate_margin(state, plate)
    candidate_gradients = torch.autograd.grad(
        candidate.square().sum(), (state, *geometry), retain_graph=False
    )
    tolerance = 3e-5 if dtype == torch.float32 else 2e-12
    torch.testing.assert_close(candidate, reference, rtol=tolerance, atol=tolerance)
    for actual, expected in zip(candidate_gradients, reference_gradients):
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("values", [
    (0.0, 0.0, -0.5, 0.5, 0.2, 0.1),
    (0.0, 0.0, 0.0, 0.01, 0.2, 0.1),
])
def test_memory_light_plate_margin_has_finite_gradients_near_plate_edges(values):
    state = torch.tensor(
        [[0.0, 0.0, 0.0, 0.1, -0.2, 1.0], [0.09, 0.11, 0.03, 0.0, 0.0, 1.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    geometry = [torch.tensor(value, dtype=torch.float64, requires_grad=True) for value in values]
    plate = PlateElectrodes(*geometry)
    output = optimized_plate_margin(state, plate)
    gradients = torch.autograd.grad(output.sum(), (state, *geometry))
    assert torch.isfinite(output).all()
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_memory_light_plate_margin_matches_finite_difference_for_geometry_parameters():
    state = torch.tensor([[0.13, 0.14, 0.31, 0.2, -0.1, 1.0]], dtype=torch.float64)
    separation = torch.tensor(0.08, dtype=torch.float64, requires_grad=True)

    def evaluate(gap):
        plate = PlateElectrodes(0.02, -0.01, 0.0, 0.6, 0.2, gap)
        return optimized_plate_margin(state, plate).sum()

    derivative = torch.autograd.grad(evaluate(separation), separation)[0]
    h = 1e-6
    finite_difference = (
        evaluate(torch.tensor(0.08 + h, dtype=torch.float64))
        - evaluate(torch.tensor(0.08 - h, dtype=torch.float64))
    ) / (2 * h)
    torch.testing.assert_close(derivative, finite_difference, rtol=2e-7, atol=1e-9)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_memory_light_margin_preserves_ballistic_minimum_and_gradients(device):
    torch.manual_seed(5530)
    raw_state = torch.randn((256, 6), dtype=torch.float64, device=device)
    raw_state[:, :2] *= 0.002
    raw_state[:, 2] = 0.15
    raw_state[:, 3:5] *= 0.5
    raw_state[:, 5] = 150.0 + raw_state[:, 5]
    acceleration_y = torch.tensor(-9.81, dtype=torch.float64, device=device, requires_grad=True)
    acceleration = torch.stack(
        (torch.zeros_like(acceleration_y), acceleration_y, torch.zeros_like(acceleration_y))
    ).expand(raw_state.shape[0], 3)
    duration = torch.full((raw_state.shape[0],), 0.004, dtype=torch.float64, device=device)
    width = torch.tensor(0.010, dtype=torch.float64, device=device, requires_grad=True)
    separation = torch.tensor(0.004, dtype=torch.float64, device=device, requires_grad=True)
    geometry = (0.0, 0.0, 0.2, 0.8, width, separation)
    reference_plate = PlateElectrodes(*geometry)
    candidate_plate = MemoryLightPlateElectrodes(*geometry)

    reference_state = raw_state.detach().requires_grad_()
    reference_margin = minimum_margin_constant_acceleration(
        reference_plate, reference_state, duration, acceleration
    )
    reference_gradients = torch.autograd.grad(
        reference_margin.square().mean(), (reference_state, acceleration_y, width, separation)
    )
    candidate_state = raw_state.detach().requires_grad_()
    candidate_acceleration = torch.stack(
        (torch.zeros_like(acceleration_y), acceleration_y, torch.zeros_like(acceleration_y))
    ).expand(raw_state.shape[0], 3)
    candidate_margin = minimum_margin_constant_acceleration(
        candidate_plate, candidate_state, duration, candidate_acceleration
    )
    candidate_gradients = torch.autograd.grad(
        candidate_margin.square().mean(), (candidate_state, acceleration_y, width, separation)
    )
    torch.testing.assert_close(candidate_margin, reference_margin, rtol=1e-12, atol=1e-12)
    for actual, expected in zip(candidate_gradients, reference_gradients):
        torch.testing.assert_close(actual, expected, rtol=2e-11, atol=2e-11)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_memory_light_plate_geometry_matches_smooth_propagation_and_gradients(device):
    torch.manual_seed(7127)
    source = torch.randn((512, 6), dtype=torch.float64, device=device)
    source[:, 0] *= 0.003
    source[:, 1] *= 0.004
    source[:, 2] = 0.0
    source[:, 3:5] *= 0.5
    source[:, 5] = torch.rand((512,), dtype=torch.float64, device=device) * 60 + 120

    def run(geometry_type):
        state = source.detach().requires_grad_()
        gravity_y = torch.tensor(-9.81, dtype=torch.float64, device=device, requires_grad=True)
        width = torch.tensor(0.010, dtype=torch.float64, device=device, requires_grad=True)
        separation = torch.tensor(0.004, dtype=torch.float64, device=device, requires_grad=True)
        plate = geometry_type(0.0, 0.0, 0.2, 0.8, width, separation)
        result = propagate_z(
            state,
            1.0,
            forces=(Gravity((0.0, gravity_y, 0.0)),),
            volumes=(plate,),
            z_save=(0.5,),
            n_steps=64,
            smooth_width=2.5e-4,
            collision_detection="events",
        )
        objective = result.smooth_survival.mean()
        gradients = torch.autograd.grad(objective, (state, gravity_y, width, separation))
        return result.final_state, result.smooth_survival, gradients

    reference = run(PlateElectrodes)
    candidate = run(MemoryLightPlateElectrodes)
    torch.testing.assert_close(candidate[0], reference[0], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(candidate[1], reference[1], rtol=1e-12, atol=1e-12)
    for actual, expected in zip(candidate[2], reference[2]):
        torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-10)
