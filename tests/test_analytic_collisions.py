"""Exact constant-acceleration collision-event checks."""

import pytest

torch = pytest.importorskip("torch")

from centrex_trajectories.analytic_collisions import (  # noqa: E402
    constant_acceleration_state,
    first_hit_constant_acceleration,
    minimum_margin_constant_acceleration,
)
from centrex_trajectories.volume_geometry import Bore, PlateElectrodes  # noqa: E402


DTYPE = torch.float64


def test_bore_quartic_finds_earliest_wall_contact_between_clear_endpoints():
    # x(t) has a maximum at 0.5; both span endpoints are inside the bore.
    state = torch.tensor([[-0.64, 0.0, 0.0, 4.0, 0.0, 1.0]], dtype=DTYPE)
    hit, tau = first_hit_constant_acceleration(
        Bore(0.0, 0.0, 0.2, 0.8, 0.35), state, 0.0, 1.0, (-8.0, 0.0, 0.0)
    )
    assert hit.tolist() == [True]
    torch.testing.assert_close(tau, torch.tensor([0.45], dtype=DTYPE), atol=1e-10, rtol=0)
    event = constant_acceleration_state(state, (-8.0, 0.0, 0.0), tau)
    torch.testing.assert_close(event[0, 0], torch.tensor(0.35, dtype=DTYPE), atol=1e-10, rtol=0)


def test_bore_detects_tangency_and_initial_outside_contact():
    tangent = torch.tensor([[-0.64, 0.0, 0.0, 4.0, 0.0, 1.0]], dtype=DTYPE)
    hit, tau = first_hit_constant_acceleration(
        Bore(0.0, 0.0, 0.2, 0.8, 0.36), tangent, 0.0, 1.0, (-8.0, 0.0, 0.0)
    )
    assert hit.item()
    torch.testing.assert_close(tau, torch.tensor([0.5], dtype=DTYPE), atol=1e-8, rtol=0)

    already_outside = torch.tensor([[0.5, 0.0, 0.5, 0.0, 0.0, 1.0]], dtype=DTYPE)
    hit, tau = first_hit_constant_acceleration(
        Bore(0.0, 0.0, 0.2, 0.8, 0.25), already_outside, 0.0, 0.1, (0.0, 0.0, 0.0)
    )
    assert hit.item() and tau.item() == 0.0


def test_bore_wall_start_only_hits_when_motion_does_not_enter_clearance():
    bore = Bore(0.0, 0.0, 0.0, 1.0, 0.25)
    states = torch.tensor(
        [[0.25, 0.0, 0.5, -1.0, 0.0, 0.0], [0.25, 0.0, 0.5, 1.0, 0.0, 0.0]],
        dtype=DTYPE,
    )
    hit, tau = first_hit_constant_acceleration(bore, states, 0.0, 0.1, (0.0, 0.0, 0.0))
    assert hit.tolist() == [False, True]
    assert torch.isnan(tau[0])
    assert tau[1].item() == 0.0


def test_float32_millimeter_bore_keeps_on_axis_particle_clear():
    state = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0, 0.0, 100.0], [0.005, 0.0, 0.0, 0.0, 0.0, 100.0]],
        dtype=torch.float32,
    )
    hit, tau = first_hit_constant_acceleration(
        Bore(0.0, 0.0, 0.0, 1.0, 0.0042),
        state,
        0.0,
        0.01,
        (0.0, -9.80665, 0.0),
    )
    assert hit.tolist() == [False, True]
    assert torch.isnan(tau[0])
    assert tau[1].item() == 0.0


def test_bore_hit_time_has_geometry_gradient():
    radius = torch.tensor(0.35, dtype=DTYPE, requires_grad=True)
    state = torch.tensor([[-0.64, 0.0, 0.0, 4.0, 0.0, 1.0]], dtype=DTYPE)
    hit, tau = first_hit_constant_acceleration(
        Bore(0.0, 0.0, 0.2, 0.8, radius), state, 0.0, 1.0, (-8.0, 0.0, 0.0)
    )
    assert hit.item()
    tau.sum().backward()
    assert radius.grad is not None
    assert radius.grad.item() > 0
    epsilon = 1.0e-6
    tau_plus = first_hit_constant_acceleration(
        Bore(0.0, 0.0, 0.2, 0.8, 0.35 + epsilon), state, 0.0, 1.0, (-8.0, 0.0, 0.0)
    )[1]
    tau_minus = first_hit_constant_acceleration(
        Bore(0.0, 0.0, 0.2, 0.8, 0.35 - epsilon), state, 0.0, 1.0, (-8.0, 0.0, 0.0)
    )[1]
    finite_difference = (tau_plus - tau_minus) / (2 * epsilon)
    torch.testing.assert_close(radius.grad, finite_difference.squeeze(), atol=1e-6, rtol=1e-6)


def test_bore_minimum_margin_captures_interior_excursion_exactly():
    state = torch.tensor([[-0.64, 0.0, 0.0, 4.0, 0.0, 1.0]], dtype=DTYPE)
    margin = minimum_margin_constant_acceleration(
        Bore(0.0, 0.0, 0.2, 0.8, 0.35), state, 1.0, (-8.0, 0.0, 0.0)
    )
    torch.testing.assert_close(margin, torch.tensor([-0.01], dtype=DTYPE), atol=1e-10, rtol=0)

    outside_span = minimum_margin_constant_acceleration(
        Bore(0.0, 0.0, 2.0, 3.0, 0.35), state, 1.0, (-8.0, 0.0, 0.0)
    )
    assert outside_span.item() == 1.0e6

    acceleration = torch.tensor([-8.0, 0.0, 0.0], dtype=DTYPE, requires_grad=True)
    differentiable_margin = minimum_margin_constant_acceleration(
        Bore(0.0, 0.0, 0.2, 0.8, 0.35), state, 1.0, acceleration
    )
    differentiable_margin.sum().backward()
    epsilon = 1.0e-5
    margin_plus = minimum_margin_constant_acceleration(
        Bore(0.0, 0.0, 0.2, 0.8, 0.35), state, 1.0, (-8.0 + epsilon, 0.0, 0.0)
    )
    margin_minus = minimum_margin_constant_acceleration(
        Bore(0.0, 0.0, 0.2, 0.8, 0.35), state, 1.0, (-8.0 - epsilon, 0.0, 0.0)
    )
    margin_fd = (margin_plus - margin_minus) / (2 * epsilon)
    torch.testing.assert_close(acceleration.grad[0], margin_fd.squeeze(), atol=1e-6, rtol=1e-6)


def test_fast_bore_margin_is_a_conservative_clearance_bound():
    state = torch.tensor([[0.01, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=DTYPE)
    bore = Bore(0.0, 0.0, 0.0, 1.0, 0.1)
    exact = minimum_margin_constant_acceleration(bore, state, 1.0, (0.0, 0.0, 0.0))
    bounded = minimum_margin_constant_acceleration(
        bore, state, 1.0, (0.0, 0.0, 0.0), fast_bore=True
    )
    assert bounded.item() <= exact.item()
    assert bounded.item() > 0


def test_plate_detects_x_face_and_finite_footprint_entry():
    plates = PlateElectrodes(0.0, 0.0, 0.0, 1.0, 0.4, 0.2)
    states = torch.tensor(
        [
            [0.0, 0.0, 0.5, 1.0, 0.0, 0.0],  # enters right plate through x face
            [0.2, -0.5, 0.5, 0.0, 1.0, 0.0],  # already beyond x face; enters y footprint
            [0.0, 0.3, 0.5, 1.0, 0.0, 0.0],  # remains outside finite y footprint
        ],
        dtype=DTYPE,
    )
    hit, tau = first_hit_constant_acceleration(plates, states, 0.0, 0.5, (0.0, 0.0, 0.0))
    assert hit.tolist() == [True, True, False]
    torch.testing.assert_close(tau[:2], torch.tensor([0.1, 0.3], dtype=DTYPE), atol=1e-10, rtol=0)
    assert torch.isnan(tau[2])


def test_plate_starting_inside_material_hits_immediately():
    plates = PlateElectrodes(0.0, 0.0, 0.0, 1.0, 0.4, 0.2)
    state = torch.tensor([[0.2, 0.0, 0.5, -10.0, 0.0, 0.0]], dtype=DTYPE)
    hit, tau = first_hit_constant_acceleration(plates, state, 0.0, 0.1, (0.0, 0.0, 0.0))
    assert hit.item() and tau.item() == 0.0


def test_plate_face_contact_is_kept_under_root_roundoff():
    # This trajectory crosses x=-2 mm while it is still inside the plate's
    # finite y footprint. Evaluating the quadratic root lands a few ulps on
    # the clear side of the x face without a scaled comparison tolerance.
    state = torch.tensor(
        [[-0.0002897029406831855, 0.002063170775132898, 0.2,
          -0.7601599232664703, 1.217459334136528, 121.22117646929541]],
        dtype=DTYPE,
    )
    plate = PlateElectrodes(0.0, 0.0, 0.2, 0.8, 0.010, 0.004)
    hit, tau = first_hit_constant_acceleration(
        plate, state, 0.0, 0.3 / state[:, 5], (0.0, -9.80665, 0.0)
    )
    assert hit.item()
    assert 0.0 < tau.item() < 0.3 / state[0, 5].item()


def test_plate_contact_time_tracks_differentiable_gap():
    separation = torch.tensor(0.2, dtype=DTYPE, requires_grad=True)
    plate = PlateElectrodes(0.0, 0.0, 0.0, 1.0, 0.4, separation)
    state = torch.tensor([[0.0, 0.0, 0.5, 1.0, 0.0, 1.0]], dtype=DTYPE)
    hit, tau = first_hit_constant_acceleration(
        plate, state, 0.0, 0.2, (0.0, 0.0, 0.0)
    )
    assert hit.item()
    tau.sum().backward()
    torch.testing.assert_close(tau[0], torch.tensor(0.1, dtype=DTYPE))
    torch.testing.assert_close(separation.grad, torch.tensor(0.5, dtype=DTYPE))


def test_plate_adaptive_margin_samples_a_brief_entry_between_uniform_nodes():
    plates = PlateElectrodes(0.0, 0.0, 0.5001, 0.5002, 0.4, 0.2)
    state = torch.tensor([[0.2, 0.0, 0.0, 0.0, 0.0, 1000.0]], dtype=DTYPE)
    dt = 0.001
    uniform_times = torch.linspace(0.0, dt, 17, dtype=DTYPE)
    uniform_states = constant_acceleration_state(
        state.expand(17, -1), (0.0, 0.0, 0.0), uniform_times
    )
    assert torch.all(plates.signed_margin(uniform_states) > 0)

    margin = minimum_margin_constant_acceleration(
        plates, state, dt, (0.0, 0.0, 0.0), plate_samples=17
    )
    assert margin.item() < 0


def test_batch_duration_and_acceleration_shapes_are_validated():
    state = torch.zeros((2, 6), dtype=DTYPE)
    with pytest.raises(ValueError, match="dt"):
        first_hit_constant_acceleration(Bore(0, 0, 0, 1, 1), state, 0.0, [0.1], (0, 0, 0))
    with pytest.raises(ValueError, match="acceleration"):
        first_hit_constant_acceleration(Bore(0, 0, 0, 1, 1), state, 0.0, 0.1, [0, 0])
