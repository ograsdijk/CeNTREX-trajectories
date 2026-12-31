"""The compiled backend of ``propagate_z_hard`` against the PyTorch one."""

import os
import re
import subprocess
import sys
import warnings

import numpy as np
import pytest
import torch

import centrex_trajectories as ct
from centrex_trajectories import differentiable as d
from centrex_trajectories._rust_backend import available
from centrex_trajectories.assembly import TiltedAperture, TiltedCircularAperture

pytestmark = pytest.mark.skipif(not available(), reason="compiled extension not installed")

MASS = ct.TlF().mass


def source(count, seed=1, dtype=torch.float64):
    rng = np.random.default_rng(seed)
    state = np.zeros((count, 6))
    state[:, :2] = rng.normal(0, 3e-3, (count, 2))
    state[:, 3:5] = rng.normal(0, 3, (count, 2))
    state[:, 5] = rng.normal(184, 16, count)
    return torch.tensor(state, dtype=dtype)


def lens(voltage=3e4, nu=1.0, **options):
    profile = d.DoubleRichardsProfile(-0.15, 0.15, 0.0, 1.0, 1.0, 300.0, nu)
    return ct.FittedPolynomialLens(
        voltage, ct.lens_coeffs_default, profile, 0.25, 0.65, 0.0232, 0.012, MASS,
        bore_start=0.3, bore_stop=0.6, **options,
    )


def both(state, stop=1.0, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return [
            ct.propagate_z_hard(state, stop, backend=name, **options) for name in ("torch", "rust")
        ]


def assert_same(expected, actual, tolerance=1e-8):
    """Equal decisions, with states, times and contacts within ``tolerance``."""
    for name in (
        "hard_survival", "rejection_kind", "rejection_index", "particle_ids",
        "source_particle_ids", "final_source_indices", "sampled_z",
    ):
        assert torch.equal(getattr(actual, name), getattr(expected, name)), name
    for name in ("final_state", "final_time", "rejection_state", "rejection_z", "rejection_time"):
        torch.testing.assert_close(
            getattr(actual, name), getattr(expected, name),
            rtol=1e-6, atol=tolerance, equal_nan=True,
        )
    for name in ("sampled_states", "sampled_times"):
        torch.testing.assert_close(
            getattr(actual, name), getattr(expected, name), rtol=1e-6, atol=tolerance
        )
    for name in ("sampled_particle_ids", "sampled_source_indices"):
        assert all(map(torch.equal, getattr(actual, name), getattr(expected, name))), name
    assert actual.rejection_counts() == expected.rejection_counts()
    expected_report = expected.integration_report.to_dict()
    actual_report = actual.integration_report.to_dict()
    assert (expected_report.pop("backend"), actual_report.pop("backend")) == ("torch", "rust")
    assert actual_report == expected_report


@pytest.mark.parametrize("force", [
    d.Gravity(),
    d.ConstantAcceleration((30.0, -20.0, 2e3)),
    d.ConstantAcceleration((0.0, 0.0, -1.7e4)),  # stops slow particles
    d.HarmonicForce((3e5, 1e5, 0.0), (1e-3, 0.0, 0.0)),
    d.HarmonicForce(1e4, (0.0, 0.0, 0.5)),
    d.ElectricQuadrupole(4e5, (0.0, 1e-3), 0.4),
    d.MagneticHexapole(-3e5, (1e-3, 0.0)),
    d.MagneticHexapole(-3e3, order=2),
    d.MagneticHexapole(-5e7, order=4),
    d.StarkQuadrupole(-2e4, 0.02, MASS, (1e-3, 0.0), 0.01, tilt_y=-0.02, pivot_z=0.4),
    d.PolynomialElectrostaticLens(2e4, ct.lens_coeffs_default, MASS, tilt=0.01, pivot_z=0.4),
], ids=lambda force: type(force).__name__)
@pytest.mark.parametrize("integrator", ["rk4", "rk45", "dop853"])
def test_forces(force, integrator):
    segments = [d.Gravity(), d.Segment(0.2, 0.6, force)]
    volumes = [d.Bore(0.0, 0.0, 0.1, 0.7, 0.008)]
    expected, actual = both(
        source(500), forces=segments, volumes=volumes, integrator=integrator, steps_per_m=32,
        z_save=[0.3],
    )
    assert 0 < expected.hard_survival.sum() < 500
    assert_same(expected, actual)


@pytest.mark.parametrize("model", ["full_potential", "full", "fast"])
@pytest.mark.parametrize("nu", [1.0, 1.3])
def test_fitted_lens(model, nu):
    voltage = torch.linspace(-3e4, 3e4, 1500, dtype=torch.float64)
    alignment = ct.Alignment(pivot_z=0.45, offset_x=1e-3, tilt_x=5e-3, tilt_y=-3e-3)
    components = [ct.Assembly([lens(voltage, nu, force_model=model)], alignment)]
    expected, actual = both(source(1500), components=components, forces=[d.Gravity()])
    assert 0 < expected.hard_survival.sum() < 1500
    assert_same(expected, actual)


ALIGNMENT = ct.Alignment(pivot_z=0.5, offset_y=1e-3, tilt_x=0.03, tilt_y=-0.02)
FRAME = dict(tilt=0.03, tilt_y=-0.02, pivot_z=0.5)
ELEMENTS = [
    d.CircularAperture(0.5, 4e-3, (1e-3, 0.0)),
    d.RectangularAperture(0.5, 6e-3, 9e-3, (0.0, 1e-3)),
    d.RectangularApertureFinite(0.5, 5e-3, 6e-3, 11e-3, 12e-3),
    TiltedCircularAperture(0.52, 4e-3, (1e-3, 0.0), ALIGNMENT),
    TiltedAperture(d.RectangularAperture(0.48, 6e-3, 9e-3), ALIGNMENT),
    d.Bore(1e-3, 0.0, 0.4, 0.6, 6e-3),
    d.TiltedBore(1e-3, 0.0, -0.1, 0.1, 6e-3, **FRAME),
    d.PlateElectrodes(0.0, 1e-3, 0.4, 0.6, 9e-3, 6e-3),
    d.PlateElectrodes(0.0, 1e-3, 0.4, 0.6, 9e-3, 6e-3, gap_axis="y"),
    d.TiltedPlateElectrodes(0.0, 1e-3, -0.1, 0.1, 9e-3, 6e-3, **FRAME),
    d.TiltedPlateElectrodes(0.0, 1e-3, -0.1, 0.1, 9e-3, 6e-3, gap_axis="y", **FRAME),
]


@pytest.mark.parametrize("element", ELEMENTS, ids=lambda element: type(element).__name__)
@pytest.mark.parametrize("force", [d.Gravity(), d.HarmonicForce((2e5, 3e5, 0.0))])
@pytest.mark.parametrize("detection", ["events", "nodes"])
def test_elements(element, force, detection):
    expected, actual = both(
        source(2000), components=[element], forces=[force], collision_detection=detection,
        steps_per_m=20,
    )
    assert 0 < expected.hard_survival.sum() < 2000
    assert_same(expected, actual)


@pytest.mark.parametrize("force", [d.Gravity(), d.HarmonicForce((2e5, 3e5, 0.0))])
def test_overlapping_elements(force):
    """The first contact decides, also within one step."""
    expected, actual = both(source(3000), components=ELEMENTS, forces=[force], steps_per_m=5)
    assert_same(expected, actual)


@pytest.mark.parametrize("integrator", ["rk45", "dop853"])
def test_adaptive_steps(integrator):
    expected, actual = both(
        source(800), components=[lens()], forces=[d.Gravity()], integrator=integrator, rtol=1e-7
    )
    assert_same(expected, actual, 1e-7)


def test_adaptive_errors():
    with pytest.raises(RuntimeError, match="tolerance cannot be met"):
        ct.propagate_z_hard(
            source(5), 1.0, components=[lens()], integrator="rk45", rtol=0.0, atol=1e-30,
            backend="rust",
        )


def test_everything_lost():
    apertures = [d.CircularAperture(0.3, 1e-9)]
    forces = [d.Segment(0.5, 0.6, d.HarmonicForce(1.0))]
    expected, actual = both(source(300), forces=forces, apertures=apertures, z_save=[0.4])
    assert len(actual.final_state) == 0
    assert_same(expected, actual)


def test_start_and_options():
    state = source(200)
    ids = torch.arange(200) * 3 + 7
    expected, actual = both(
        state, forces=[d.HarmonicForce(1e4)], apertures=[d.CircularAperture(0.0, 5e-3)],
        volumes=[d.Bore(0.0, 0.0, 0.0, 1.0, 8e-3)], particle_ids=ids, t_start=state[:, 0] + 1,
        step_schedule=[17],
    )
    assert expected.rejection_kind.unique().tolist() == [0, 1, 2]
    assert_same(expected, actual)


def test_diverging_particles():
    wide = source(100)
    wide[::10, 0], wide[::10, 3] = 0.05, 60.0
    force = d.Segment(0.2, 0.8, d.PolynomialElectrostaticLens(3e4, ct.lens_coeffs_default, MASS))
    expected, actual = both(wide, forces=[force])
    assert expected.rejection_counts()["diverged"] >= 10
    assert_same(expected, actual, 1e-6)
    with pytest.warns(RuntimeWarning, match=r"particle\(s\) were counted as lost") as messages:
        ct.propagate_z_hard(wide, 1.0, forces=[force], backend="rust")
    assert messages[0].filename == __file__


DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_results_keep_type_and_device(device, dtype):
    state = source(500, dtype=dtype)
    options = dict(components=[lens()], forces=[d.Gravity()], z_save=[0.5])
    reference = ct.propagate_z_hard(state.double(), 1.0, backend="torch", **options)
    result = ct.propagate_z_hard(state.to(device), 1.0, backend="rust", **options)
    assert torch.equal(result.hard_survival.cpu(), reference.hard_survival)
    torch.testing.assert_close(
        result.final_state.cpu(), reference.final_state.to(dtype), rtol=1e-6, atol=1e-7
    )
    for value in vars(result).values():
        for item in value if isinstance(value, tuple) else (value,):
            if isinstance(item, torch.Tensor):
                assert item.device.type == device
                assert not item.is_floating_point() or item.dtype == dtype


def test_selection():
    class Custom(d.HarmonicForce):
        pass

    state = source(20)
    fitted = torch.tensor(1e4, dtype=torch.float64, requires_grad=True)

    def used(initial=state, **options):
        return ct.propagate_z_hard(initial, 1.0, **options).integration_report.backend

    builtin = [d.HarmonicForce(1e4)]
    assert used(forces=builtin, backend="auto") == "rust"
    assert used(forces=builtin, backend="torch") == "torch"
    assert used(state[:0], forces=builtin, backend="auto") == "torch"
    profile = d.DoubleRichardsProfile(-0.1, 0.1, 0.0, 1.0, 1.0, 300.0, 1.0)
    custom_profile = d.PolynomialElectrostaticLens(
        1e4, ct.lens_coeffs_default, MASS, potential_z=lambda z: profile(z)
    )
    for options, reason in (
        (dict(forces=[Custom(1e4)]), "force Custom"),
        (dict(forces=[d.HarmonicForce(fitted)]), "a harmonic force needs gradients"),
        (dict(forces=builtin, initial=state.clone().requires_grad_()), "initial state needs"),
        (dict(forces=[custom_profile]), "a custom axial profile"),
    ):
        expected = used(**options, backend="torch")
        assert used(**options, backend="auto") == expected == "torch"
        with pytest.raises(NotImplementedError, match=re.escape(reason)):
            used(**options, backend="rust")
    with torch.no_grad():
        assert used(forces=[d.HarmonicForce(fitted)], backend="rust") == "rust"
    with pytest.raises(ValueError, match="backend"):
        used(backend="numba")


def test_forward_mode_gradients_use_pytorch():
    """A tensor with a tangent does not report ``requires_grad``."""
    from torch.autograd import forward_ad

    def final_x(strength, backend="auto"):
        force = d.HarmonicForce((strength, strength, 0.0))
        return ct.propagate_z_hard(source(5), 1.0, forces=[force], backend=backend).final_state[:, 0]

    strength = torch.tensor(1e5, dtype=torch.float64)
    one = torch.ones_like(strength)
    expected = torch.func.jvp(lambda k: final_x(k, "torch"), (strength,), (one,))[1]
    assert expected.abs().min() > 0
    assert torch.equal(torch.func.jvp(final_x, (strength,), (one,))[1], expected)
    with forward_ad.dual_level():
        tangent = forward_ad.unpack_dual(final_x(forward_ad.make_dual(strength, one))).tangent
        assert torch.equal(tangent, expected)


def test_number_of_threads(monkeypatch):
    from centrex_trajectories import _rust_backend as backend

    state, force = source(3000), d.Segment(0.2, 0.6, d.HarmonicForce(1e4))
    reference = ct.propagate_z_hard(state, 1.0, forces=[force], backend="rust")
    monkeypatch.setattr(backend._rust, "processors", lambda: 16)
    before = torch.get_num_threads()
    try:
        for asked, variable, used in ((8, "", 16), (2, "", 2), (8, "3", 3), (8, "0", 16)):
            torch.set_num_threads(asked)
            monkeypatch.setenv("RAYON_NUM_THREADS", variable)
            assert backend._threads() == used
            result = ct.propagate_z_hard(state, 1.0, forces=[force], backend="rust")
            assert torch.equal(result.final_state, reference.final_state)
    finally:
        torch.set_num_threads(before)


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux forks by default")
def test_forked_process_does_not_hang():
    code = """
import multiprocessing, torch
import centrex_trajectories as ct
from centrex_trajectories.differentiable import HarmonicForce
torch.set_num_threads(1)
def run(_=0):
    state = torch.tensor([[1e-3, 0, 0, 0, 0, 184.0]] * 500, dtype=torch.float64)
    return ct.propagate_z_hard(
        state, 1.0, forces=[HarmonicForce(1e4)], backend="rust"
    ).final_state[0, 0].item()
first = run()
with multiprocessing.get_context("fork").Pool(2) as pool:
    assert pool.map(run, range(4)) == [first] * 4
"""
    environment = {**os.environ, "RAYON_NUM_THREADS": "2"}
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60, env=environment)


def test_fallback_starts_at_the_source_plane():
    """Translating the run must leave no trace if PyTorch takes over."""
    state = source(20)
    state[:, 2] = 0.25
    force = d.Segment(0.5, 0.7, d.HarmonicForce(torch.tensor(1e4, requires_grad=True)))
    results = [ct.propagate_z_hard(state, 1.0, forces=[force], backend=b) for b in ("auto", "torch")]
    assert torch.equal(results[0].final_state, results[1].final_state)
    assert results[0].sampled_z.tolist() == [0.25, 1.0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_force_far_from_the_lens(dtype):
    """The exponentials of the profile overflow there."""
    profile = d.DoubleRichardsProfile(-0.25, 0.25, 0.0, 1.0, 1.0, 300.0, 1.0)
    for values in profile.with_derivatives(torch.linspace(-4, 4, 801, dtype=dtype)):
        assert torch.isfinite(values).all()
    field = d.PolynomialElectrostaticLens(
        3e4, ct.lens_coeffs_default, MASS, pivot_z=3.4, force_model="full_potential",
        potential_z=profile, potential_z_derivative=profile.derivative,
        potential_z_second_derivative=profile.second_derivative,
    )
    state = source(200, dtype=dtype)
    state[:, :2] /= 10
    state[:, 3:5] /= 10
    expected, actual = both(state, 4.0, forces=[d.Segment(0.0, 3.9, field)])
    assert expected.hard_survival.all() and actual.hard_survival.all()
    assert (expected.final_state - actual.final_state)[:, :2].abs().max() < 1e-6
