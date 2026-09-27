"""Checks for the optional tensor-native propagation backend."""

import pytest

torch = pytest.importorskip("torch")

from centrex_trajectories.differentiable import (  # noqa: E402
    CircularAperture,
    DoubleRichardsProfile,
    ElectricQuadrupole,
    Gravity,
    HarmonicForce,
    MagneticHexapole,
    PolynomialElectrostaticLens,
    Segment,
    StarkQuadrupole,
    propagate_z,
)


def test_drift_returns_exact_crossings_times_and_ids():
    initial = torch.tensor(
        [[0.0, 0.2, 0.0, 1.0, -0.5, 4.0], [1.0, 0.0, 0.0, 0.0, 0.5, 2.0]],
        dtype=torch.float64,
    )
    result = propagate_z(
        initial,
        2.0,
        t_start=torch.tensor([3.0, 4.0], dtype=torch.float64),
        particle_ids=torch.tensor([19, 42]),
        n_steps=4,
        z_save=[0.5, 1.0],
    )

    torch.testing.assert_close(result.final_state[:, 0], torch.tensor([0.5, 1.0], dtype=torch.float64))
    torch.testing.assert_close(result.final_state[:, 1], torch.tensor([-0.05, 0.5], dtype=torch.float64))
    torch.testing.assert_close(result.final_time, torch.tensor([3.5, 5.0], dtype=torch.float64))
    assert result.particle_ids.tolist() == [19, 42]
    torch.testing.assert_close(result.sampled_z, torch.tensor([0.0, 0.5, 1.0, 2.0], dtype=torch.float64))
    torch.testing.assert_close(result.sampled_states[-1], result.final_state)


def test_gravity_and_section_force_are_applied_only_in_the_segment():
    initial = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 10.0]], dtype=torch.float64)
    result = propagate_z(
        initial,
        1.0,
        n_steps=64,
        forces=(Segment(0.25, 0.75, Gravity((0.0, 2.0, 0.0))),),
        z_save=[0.25, 0.75],
    )
    # Acceleration acts for 0.05 s: y=1/2*a*t² and vy=a*t.
    torch.testing.assert_close(result.final_state[0, 1], torch.tensor(0.005, dtype=torch.float64), atol=2e-7, rtol=0)
    torch.testing.assert_close(result.final_state[0, 4], torch.tensor(0.1, dtype=torch.float64), atol=2e-7, rtol=0)


def test_continuous_force_parameter_has_autograd_gradient():
    acceleration = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)

    class ConstantX:
        def acceleration(self, time, state):
            return torch.stack(
                (acceleration.expand_as(time), torch.zeros_like(time), torch.zeros_like(time)), dim=1
            )

    initial = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 5.0]], dtype=torch.float64)
    result = propagate_z(initial, 1.0, n_steps=32, forces=(ConstantX(),))
    result.final_state[0, 0].backward()
    # t=0.2 s, x=1/2*a*t².
    torch.testing.assert_close(acceleration.grad, torch.tensor(0.02, dtype=torch.float64), atol=1e-10, rtol=1e-8)


def test_source_angle_and_height_have_analytic_crossing_gradients():
    source_y = torch.tensor(0.003, dtype=torch.float64, requires_grad=True)
    source_vx = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
    initial = torch.stack(
        (source_y * 0, source_y, source_y * 0,
         source_vx, source_vx * 0, source_vx * 0 + 20.0)
    ).reshape(1, 6)
    result = propagate_z(initial, 2.0)
    x_gradient, y_gradient = torch.autograd.grad(
        (result.final_state[0, 0], result.final_state[0, 1]),
        (source_vx, source_y),
        grad_outputs=(torch.ones((), dtype=torch.float64), torch.ones((), dtype=torch.float64)),
    )
    torch.testing.assert_close(x_gradient, torch.tensor(0.1, dtype=torch.float64))
    torch.testing.assert_close(y_gradient, torch.tensor(1.0, dtype=torch.float64))


def test_longitudinal_acceleration_changes_arrival_time():
    initial = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 10.0]], dtype=torch.float64)
    result = propagate_z(initial, 1.0, n_steps=128, forces=(Gravity((0.0, 0.0, 1.0)),))
    expected_vz = torch.sqrt(torch.tensor(102.0, dtype=torch.float64))
    torch.testing.assert_close(result.final_state[0, 5], expected_vz, rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(result.final_time[0], expected_vz - 10.0, rtol=1e-10, atol=1e-11)


def test_smooth_aperture_gradient_and_hard_mask_keep_all_particles():
    radius = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    initial = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0, 0.0, 10.0], [0.6, 0.0, 0.0, 0.0, 0.0, 10.0]],
        dtype=torch.float64,
    )
    result = propagate_z(
        initial,
        1.0,
        apertures=(CircularAperture(0.5, radius),),
        smooth_width=0.05,
        n_steps=8,
    )
    assert result.hard_survival.tolist() == [True, False]
    assert result.final_state.shape == (2, 6)
    assert result.sampled_states.shape[0] == 2  # default output: source and stop only
    result.smooth_survival.sum().backward()
    assert radius.grad is not None and radius.grad > 0


def test_source_and_geometry_plane_tensors_remain_differentiable():
    source_z = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    stop_z = torch.tensor(1.1, dtype=torch.float64, requires_grad=True)
    aperture_z = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
    initial = torch.stack(
        (torch.tensor(0.0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64), source_z,
         torch.tensor(0.0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64), torch.tensor(10.0, dtype=torch.float64))
    ).reshape(1, 6)
    result = propagate_z(initial, stop_z, apertures=(CircularAperture(aperture_z, 1.0),), n_steps=8)
    result.final_time.sum().backward()
    assert source_z.grad is not None and source_z.grad < 0
    assert stop_z.grad is not None and stop_z.grad > 0
    assert aperture_z.grad is not None


def test_quadrupole_gradient_stays_connected():
    gradient = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
    initial = torch.tensor([[0.01, 0.02, 0.0, 0.0, 0.0, 20.0]], dtype=torch.float64)
    result = propagate_z(initial, 0.1, n_steps=16, forces=(ElectricQuadrupole(gradient),))
    result.final_state[0, 0].backward()
    assert gradient.grad is not None


def test_stark_quadrupole_matches_legacy_tlf_force_and_is_finite_on_axis():
    from centrex_trajectories.beamline_objects import ElectrostaticQuadrupoleLens
    from centrex_trajectories.particles import TlF

    voltage, radius, mass = 3000.0, 0.01, TlF().mass
    state = torch.tensor([[0.01, 0.005, 0.5, 0.0, 0.0, 10.0]], dtype=torch.float64)
    legacy = ElectrostaticQuadrupoleLens("reference", [], 0.0, 1.0, voltage, radius)
    fx, fy, fz = legacy.force(0.0, state[:, 0].numpy(), state[:, 1].numpy(), state[:, 2].numpy())
    acceleration = StarkQuadrupole(voltage, radius, mass).acceleration(torch.zeros(1), state)
    torch.testing.assert_close(acceleration[0], torch.tensor([fx[0] / mass, fy[0] / mass, fz[0] / mass], dtype=torch.float64), rtol=1e-12, atol=1e-12)

    on_axis = state.clone()
    on_axis[:, :2] = 0
    axis_acceleration = StarkQuadrupole(voltage, radius, mass).acceleration(torch.zeros(1), on_axis)
    assert torch.isfinite(axis_acceleration).all()
    torch.testing.assert_close(axis_acceleration, torch.zeros_like(axis_acceleration))
    axis_force = legacy.force(0.0, on_axis[:, 0].numpy(), on_axis[:, 1].numpy(), on_axis[:, 2].numpy())
    torch.testing.assert_close(
        axis_acceleration[0],
        torch.tensor([axis_force[0][0] / mass, axis_force[1][0] / mass, axis_force[2][0] / mass], dtype=torch.float64),
    )

    tilt = 0.17
    tilted_legacy = ElectrostaticQuadrupoleLens(
        "tilted", [], 0.0, 1.0, voltage, radius, x=0.002, y=-0.001, tilt=tilt
    )
    tilted_state = torch.tensor([[0.009, 0.004, 0.3, 0.0, 0.0, 10.0]], dtype=torch.float64)
    tilted_force = tilted_legacy.force(
        0.0,
        tilted_state[:, 0].numpy(),
        tilted_state[:, 1].numpy(),
        tilted_state[:, 2].numpy(),
    )
    tilted_acceleration = StarkQuadrupole(
        voltage, radius, mass, center=(0.002, -0.001), tilt=tilt
    ).acceleration(torch.zeros(1), tilted_state)
    torch.testing.assert_close(
        tilted_acceleration[0],
        torch.tensor([component[0] / mass for component in tilted_force], dtype=torch.float64),
        rtol=1e-12,
        atol=1e-12,
    )
    assert tilted_acceleration[0, 2] != 0


def test_polynomial_lens_matches_legacy_fast_and_full_force_paths():
    import numpy as np
    from centrex_trajectories.beamline_objects import ElectrostaticLensPolynomial
    from centrex_trajectories.particles import TlF
    from centrex_trajectories.polynomials import Polynomial2D

    # A fitted transverse polynomial with quadrupole and higher-order terms.
    coefficients = np.zeros((4, 4), dtype=np.float64)
    coefficients[1, 0] = 0.8
    coefficients[0, 1] = -0.7
    coefficients[3, 0] = 120.0
    coefficients[1, 2] = -90.0
    stark = np.array([0.0, -1.2e-30, 2.0e-39], dtype=np.float64)
    pz = lambda z: 0.9 + 0.2 * z
    args = dict(
        name="poly", objects=[], start=0.0, stop=1.0, V=1800.0, R=0.01,
        x=0.001, y=-0.002, tilt=0.08, stark_potential=stark,
        potential_xy=Polynomial2D(3, 3, coeffs=coefficients),
        potential_z=pz, potential_z_derivative=lambda z: 0.2 + 0 * z,
    )
    legacy = ElectrostaticLensPolynomial(**args)
    state = torch.tensor(
        [[0.004, 0.003, 0.31, 0.0, 0.0, 12.0], [-0.002, -0.001, 0.42, 0.0, 0.0, 9.0]],
        dtype=torch.float64,
    )
    expected_fast = torch.tensor(
        [legacy.force_fast_scalar(0.0, *row[:3].tolist()) for row in state], dtype=torch.float64
    ) / TlF().mass
    expected_full = torch.tensor(
        [legacy.force(0.0, row[0].item(), row[1].item(), row[2].item()) for row in state],
        dtype=torch.float64,
    ) / TlF().mass
    # Both direct construction and conversion of a z-dependent legacy lens
    # must preserve the force used by production propagation.
    tensor_pz = lambda z: 0.9 + 0.2 * z
    mapped_fast = PolynomialElectrostaticLens(
        1800.0, coefficients, TlF().mass, center=(0.001, -0.002), tilt=0.08,
        stark_coefficients=legacy._stark_potential.coef.tolist(),
        potential_z=tensor_pz,
        potential_z_derivative=lambda z: torch.zeros_like(z) + 0.2,
        legacy_force="fast",
    )
    mapped_full = PolynomialElectrostaticLens(
        1800.0, coefficients, TlF().mass, center=(0.001, -0.002), tilt=0.08,
        stark_coefficients=legacy._stark_potential.coef.tolist(),
        potential_z=tensor_pz,
        potential_z_derivative=lambda z: torch.zeros_like(z) + 0.2,
        legacy_force="full",
    )
    torch.testing.assert_close(mapped_fast.acceleration(torch.zeros(2), state), expected_fast, rtol=2e-11, atol=1e-6)
    torch.testing.assert_close(mapped_full.acceleration(torch.zeros(2), state), expected_full, rtol=2e-11, atol=1e-6)
    converted = PolynomialElectrostaticLens.from_legacy(
        legacy,
        mass=TlF().mass,
        potential_z=tensor_pz,
        potential_z_derivative=lambda z: torch.zeros_like(z) + 0.2,
    )
    torch.testing.assert_close(converted.acceleration(torch.zeros(2), state), expected_fast, rtol=2e-11, atol=1e-6)
    with pytest.raises(ValueError, match="requires potential_z_derivative"):
        PolynomialElectrostaticLens.from_legacy(
            legacy, mass=TlF().mass, potential_z=tensor_pz, legacy_force="full"
        )
    if torch.cuda.is_available():
        cuda_acceleration = mapped_fast.acceleration(torch.zeros(2, device="cuda"), state.cuda())
        torch.testing.assert_close(cuda_acceleration.cpu(), expected_fast, rtol=2e-11, atol=1e-6)


def test_polynomial_fast_mode_never_calls_an_axial_derivative():
    def unavailable_derivative(z):
        raise AssertionError("the production fast force does not use this derivative")

    lens = PolynomialElectrostaticLens(
        1000.0,
        torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64),
        7.0e-26,
        potential_z=lambda z: torch.ones_like(z),
        potential_z_derivative=unavailable_derivative,
        legacy_force="fast",
    )
    state = torch.tensor([[0.001, 0.002, 0.3, 0.0, 0.0, 20.0]], dtype=torch.float64)
    assert torch.isfinite(lens.acceleration(torch.zeros(1), state)).all()


def test_polynomial_lens_voltage_profile_and_coefficients_have_gradients():
    voltage = torch.tensor(1200.0, dtype=torch.float64, requires_grad=True)
    profile_scale = torch.tensor(0.15, dtype=torch.float64, requires_grad=True)
    coeff = torch.tensor(
        [[0.0, 0.0, 0.0], [0.7, 0.0, 0.0], [0.0, -40.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    lens = PolynomialElectrostaticLens(
        voltage, coeff, 7.0e-26,
        stark_coefficients=(0.0, -1e-30, 1e-38),
        potential_z=lambda z: 1.0 + profile_scale * z,
    )
    initial = torch.tensor([[0.004, 0.003, 0.0, 0.0, 0.0, 20.0]], dtype=torch.float64)
    result = propagate_z(initial, 0.04, n_steps=8, forces=(lens,))
    result.final_state[0, 0].backward()
    assert voltage.grad is not None and voltage.grad.abs() > 0
    assert profile_scale.grad is not None and profile_scale.grad.abs() > 0
    assert coeff.grad is not None and torch.isfinite(coeff.grad).all()


@pytest.mark.parametrize("mode", ["fast", "full"])
def test_polynomial_lens_zero_field_rows_keep_voltage_gradient_finite(mode):
    # A bore guard maps out-of-bore RK states onto the axis. A masked 1/|E|
    # must never evaluate a singular backward branch for those zero-field rows.
    voltage = torch.tensor(1200.0, dtype=torch.float64, requires_grad=True)
    state = torch.tensor(
        [[0.0, 0.0, 0.3, 0.0, 0.0, 20.0],
         [0.001, 0.002, 0.3, 0.0, 0.0, 20.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    lens = PolynomialElectrostaticLens(
        voltage,
        torch.tensor([[0.0, 0.0], [0.0, 1.0]], dtype=torch.float64),
        7.0e-26,
        stark_coefficients=(0.0, -1e-30, 1e-38),
        potential_z=lambda z: 1.0 + 0.1 * z,
        potential_z_derivative=lambda z: torch.zeros_like(z) + 0.1,
        legacy_force=mode,
    )
    acceleration = lens.acceleration(torch.zeros(2, dtype=torch.float64), state)
    gradient_voltage, gradient_state = torch.autograd.grad(
        acceleration.square().sum(), (voltage, state)
    )
    assert torch.isfinite(gradient_voltage) and gradient_voltage.abs() > 0
    assert torch.isfinite(gradient_state).all()


def test_polynomial_lens_fused_polynomial_force_gradcheck():
    voltage = torch.tensor(1200.0, dtype=torch.float64, requires_grad=True)
    coefficients = torch.tensor(
        [[0.2, -0.1], [0.7, 0.3]], dtype=torch.float64, requires_grad=True
    )
    state = torch.tensor([[0.004, -0.003, 0.1, 0.0, 0.0, 20.0]], dtype=torch.float64)

    def acceleration(v, coeff):
        lens = PolynomialElectrostaticLens(
            v, coeff, 7.0e-26,
            stark_coefficients=(0.0, -1e-30, 1e-38),
            potential_z=lambda z: 1.0 + 0.1 * z,
        )
        return lens.acceleration(torch.zeros(1, dtype=torch.float64), state)

    assert torch.autograd.gradcheck(
        acceleration, (voltage, coefficients), eps=1e-4, atol=1e-3, rtol=1e-4
    )


def test_double_richards_profile_matches_legacy_and_maps_tensor_parameters():
    from centrex_trajectories.utils import double_richards_symmetric

    params = (-0.28, 0.28, 0.0, 1.0, 0.1755, 199.17, 3.359)
    profile = DoubleRichardsProfile(*params)
    z = torch.linspace(-0.5, 0.8, 17, dtype=torch.float64)
    expected = torch.tensor(double_richards_symmetric(z.numpy(), *params), dtype=torch.float64)
    torch.testing.assert_close(profile(z), expected, rtol=1e-12, atol=1e-12)
    assert torch.isfinite(profile.derivative(z)).all()
    z_for_derivative = z.detach().requires_grad_(True)
    automatic_derivative = torch.autograd.grad(
        profile(z_for_derivative).sum(), z_for_derivative
    )[0]
    torch.testing.assert_close(
        profile.derivative(z_for_derivative), automatic_derivative, rtol=1e-11, atol=1e-11
    )
    automatic_second_derivative = torch.autograd.grad(
        profile.derivative(z_for_derivative).sum(), z_for_derivative
    )[0]
    torch.testing.assert_close(
        profile.second_derivative(z_for_derivative),
        automatic_second_derivative,
        rtol=1e-10,
        atol=1e-10,
    )

    amplitude = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    differentiable = DoubleRichardsProfile(*params[:3], amplitude, *params[4:])
    differentiable(z).sum().backward()
    assert amplitude.grad is not None and amplitude.grad.abs() > 0


@pytest.mark.parametrize("lab_z", [0.20, 0.31, 0.80])
def test_full_potential_polynomial_lens_matches_stark_energy_gradient_with_tilt(lab_z):
    voltage = torch.tensor(1200.0, dtype=torch.float64, requires_grad=True)
    tilt = torch.tensor(0.13, dtype=torch.float64, requires_grad=True)
    amplitude = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    profile = DoubleRichardsProfile(-0.28, 0.28, 0.0, amplitude, 0.1755, 19.0, 3.359)
    coefficients = torch.tensor(
        [[0.2, -0.1, 0.0], [0.7, 0.3, 0.0], [0.0, -0.08, 0.02]],
        dtype=torch.float64,
    )
    mass = 7.0e-26
    stark = (0.0, -1.0e-30, 2.0e-39)
    lens = PolynomialElectrostaticLens(
        voltage,
        coefficients,
        mass,
        center=(0.001, -0.002),
        tilt=tilt,
        pivot_z=0.04,
        stark_coefficients=stark,
        potential_z=profile,
        potential_z_derivative=profile.derivative,
        potential_z_second_derivative=profile.second_derivative,
        force_model="full_potential",
    )
    xyz = torch.tensor([[0.004, 0.003, lab_z]], dtype=torch.float64, requires_grad=True)
    state = torch.cat((xyz, torch.zeros((1, 3), dtype=torch.float64)), dim=1)
    acceleration = lens.acceleration(torch.zeros(1, dtype=torch.float64), state)

    # Independently differentiate Phi in lab coordinates and use the Stark
    # energy gradient as the reference force.
    cosine, sine = torch.cos(tilt), torch.sin(tilt)
    x = xyz[:, 0] - 0.001
    y0 = xyz[:, 1] + 0.002
    z0 = xyz[:, 2] - 0.04
    y, z = y0 * cosine - z0 * sine, y0 * sine + z0 * cosine
    polynomial = sum(
        coefficients[i, j] * x.pow(i) * y.pow(j)
        for i in range(coefficients.shape[0])
        for j in range(coefficients.shape[1])
    )
    potential = voltage * polynomial * profile(z)
    grad_phi = torch.autograd.grad(potential.sum(), xyz, create_graph=True)[0]
    field_magnitude = torch.linalg.vector_norm(grad_phi, dim=1)
    energy = sum(stark[i] * field_magnitude.pow(i) for i in range(len(stark)))
    expected = -torch.autograd.grad(energy.sum(), xyz, create_graph=True)[0] / mass
    torch.testing.assert_close(acceleration, expected, rtol=2e-10, atol=2e-9)

    gradients = torch.autograd.grad(
        acceleration.square().sum(), (voltage, tilt, amplitude)
    )
    assert all(torch.isfinite(gradient) and gradient.abs() > 0 for gradient in gradients)


def test_full_potential_requires_profile_derivatives_and_defaults_to_constant_profile():
    with pytest.raises(ValueError, match="first and second derivatives"):
        PolynomialElectrostaticLens(
            1000.0,
            torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64),
            7.0e-26,
            potential_z=lambda z: 1.0 + z,
            legacy_force="full_potential",
        )
    lens = PolynomialElectrostaticLens(
        1000.0,
        torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64),
        7.0e-26,
        force_model="full_potential",
    )
    state = torch.tensor([[0.001, 0.002, 0.3, 0.0, 0.0, 20.0]], dtype=torch.float64)
    assert torch.isfinite(lens.acceleration(torch.zeros(1), state)).all()


def test_full_potential_legacy_conversion_checks_resolved_profile_derivatives():
    import numpy as np

    from centrex_trajectories.beamline_objects import ElectrostaticLensPolynomial
    from centrex_trajectories.particles import TlF
    from centrex_trajectories.polynomials import Polynomial2D

    profile = lambda z: 1.0 + 0.1 * z
    derivative = lambda z: torch.zeros_like(z) + 0.1
    legacy = ElectrostaticLensPolynomial(
        "custom profile", [], 0.0, 1.0, 1000.0, 0.01,
        potential_xy=Polynomial2D(1, 1, coeffs=np.array([[0.0, 1.0], [1.0, 0.0]])),
        potential_z=profile,
        potential_z_derivative=derivative,
    )

    with pytest.raises(ValueError, match="second derivatives for the resolved axial profile"):
        PolynomialElectrostaticLens.from_legacy(
            legacy, mass=TlF().mass, force_model="full_potential"
        )

    # An inherited callable can provide its second derivative as metadata.
    legacy.potential_z.second_derivative = lambda z: torch.zeros_like(z)
    converted = PolynomialElectrostaticLens.from_legacy(
        legacy, mass=TlF().mass, force_model="full_potential"
    )
    state = torch.tensor([[0.001, 0.002, 0.3, 0.0, 0.0, 20.0]], dtype=torch.float64)
    assert torch.isfinite(converted.acceleration(torch.zeros(1), state)).all()

    # A legacy lens that uses the known constant default remains convertible.
    default_legacy = ElectrostaticLensPolynomial(
        "constant profile", [], 0.0, 1.0, 1000.0, 0.01,
        potential_xy=Polynomial2D(1, 1, coeffs=np.array([[0.0, 1.0], [1.0, 0.0]])),
    )
    default_converted = PolynomialElectrostaticLens.from_legacy(
        default_legacy, mass=TlF().mass, force_model="full_potential"
    )
    assert torch.isfinite(default_converted.acceleration(torch.zeros(1), state)).all()


def test_magnetic_hexapole_legacy_geometry_mapping_matches_legacy_force():
    from centrex_trajectories.beamline_objects import MagnetostaticHexapoleLens
    from centrex_trajectories.particles import BaF

    legacy = MagnetostaticHexapoleLens("mag", [], 0.0, 1.0, BaF(), 0.004, 0.02, 12)
    mapped = MagneticHexapole.from_legacy(legacy)
    state = torch.tensor([[0.001, -0.002, 0.5, 0.0, 0.0, 10.0]], dtype=torch.float64)
    fx, fy, fz = legacy.force(0.0, state[:, 0].numpy(), state[:, 1].numpy(), state[:, 2].numpy())
    acceleration = mapped.acceleration(torch.zeros(1), state)
    torch.testing.assert_close(
        acceleration[0],
        torch.tensor([fx[0] / BaF().mass, fy[0] / BaF().mass, fz[0] / BaF().mass], dtype=torch.float64),
        rtol=1e-12,
        atol=1e-12,
    )
    rin = torch.tensor(0.004, dtype=torch.float64, requires_grad=True)
    rout = torch.tensor(0.02, dtype=torch.float64, requires_grad=True)
    moment = torch.tensor(BaF().magnetic_moment, dtype=torch.float64, requires_grad=True)
    geometry_force = MagneticHexapole.from_geometry(rin, rout, 12, moment, BaF().mass)
    propagated = propagate_z(state, 0.51, n_steps=4, forces=(geometry_force,))
    propagated.final_state[0, 0].backward()
    assert rin.grad is not None and rout.grad is not None and moment.grad is not None


def test_nonpositive_longitudinal_velocity_during_force_is_detected():
    initial = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="vz must remain"):
        propagate_z(initial, 1.0, n_steps=8, forces=(Gravity((0.0, 0.0, -4.0)),))


def test_autograd_gradcheck_for_source_voltage_and_aperture_geometry():
    source_x = torch.tensor(0.01, dtype=torch.float64, requires_grad=True)
    voltage = torch.tensor(1000.0, dtype=torch.float64, requires_grad=True)
    lens_tilt = torch.tensor(0.02, dtype=torch.float64, requires_grad=True)
    bore_radius = torch.tensor(0.01, dtype=torch.float64, requires_grad=True)
    aperture_radius = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    aperture_x = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    aperture_z = torch.tensor(0.053, dtype=torch.float64, requires_grad=True)

    def observable(src_x, lens_voltage, tilt, bore, radius, center_x, plane_z):
        initial = torch.stack(
            (src_x, src_x * 0, src_x * 0, src_x * 0, src_x * 0, src_x * 0 + 20.0)
        ).reshape(1, 6)
        force = StarkQuadrupole(lens_voltage, bore, 7.0e-26, tilt=tilt, stark_coefficients=(0.0, -1e-30, 1e-38))
        result = propagate_z(
            initial,
            0.1,
            n_steps=2,
            forces=(force,),
            apertures=(CircularAperture(plane_z, radius, center=(center_x, 0.0)),),
            smooth_width=0.02,
        )
        return result.final_state[0, 0] + result.smooth_survival[0] * 0.01

    assert torch.autograd.gradcheck(
        observable,
        (source_x, voltage, lens_tilt, bore_radius, aperture_radius, aperture_x, aperture_z),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-3,
    )


def test_endpoint_only_is_default_and_cuda_matches_cpu_when_available():
    initial = torch.tensor([[0.1, -0.2, 0.0, 0.3, 0.1, 10.0]], dtype=torch.float64)
    cpu = propagate_z(initial, 0.5, n_steps=8, forces=(HarmonicForce((0.1, 0.2, 0.0)),))
    assert cpu.sampled_states.shape == (2, 1, 6)
    path = propagate_z(initial, 0.5, n_steps=8, record_path=True)
    assert path.sampled_states.shape == (9, 1, 6)
    if torch.cuda.is_available():
        gpu = propagate_z(initial.cuda(), 0.5, n_steps=8, forces=(HarmonicForce((0.1, 0.2, 0.0)),))
        torch.testing.assert_close(gpu.final_state.cpu(), cpu.final_state, rtol=1e-11, atol=1e-12)
        torch.testing.assert_close(gpu.final_time.cpu(), cpu.final_time, rtol=1e-11, atol=1e-12)


def test_invalid_backward_or_mixed_start_planes_are_rejected():
    with pytest.raises(ValueError, match="positive"):
        propagate_z(torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]), 1.0)
    mixed = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.1, 0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="same z"):
        propagate_z(mixed, 1.0)
    nearly_mixed = mixed.to(torch.float64).clone()
    nearly_mixed[1, 2] = 1e-9
    with pytest.raises(ValueError, match="same z"):
        propagate_z(nearly_mixed, 1.0)
