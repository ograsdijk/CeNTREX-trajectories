"""``propagate_z`` with the compiled backend: values and gradients."""

import re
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
COUNT = 40


def source(count=COUNT, seed=1, dtype=torch.float64):
    rng = np.random.default_rng(seed)
    state = np.zeros((count, 6))
    state[:, :2] = rng.normal(0, 2e-3, (count, 2))
    state[:, 3:5] = rng.normal(0, 2, (count, 2))
    state[:, 5] = rng.normal(184, 16, count)
    return torch.tensor(state, dtype=dtype)


class Parameters(list):
    """Creates every number of an element as a tensor to fit."""

    def __call__(self, *values):
        new = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in values]
        self.extend(new)
        return new[0] if len(new) == 1 else tuple(new)


def total(result, seed=0):
    """A loss with random weights for everything that has a gradient."""
    rng = np.random.default_rng(seed)
    scale = torch.tensor([1e2, 1e2, 1.0, 0.1, 0.1, 0.01], dtype=torch.float64)
    outputs = (
        result.sampled_states.double() * scale, 1e2 * result.sampled_times,
        5 * result.sampled_smooth_survival, result.sampled_z, result.final_time,
        result.smooth_survival * result.final_state[:, 0],
    )
    return sum((torch.tensor(rng.normal(size=o.shape)) * o).sum() for o in outputs)


def compare(build, tolerance=1e-7, accuracy=1e-8, **options):
    """Both backends must give equal results and gradients. Returns the compiled one.

    ``tolerance`` is relative to the largest gradient of a tensor and ``accuracy``
    that of the results.
    """
    fit = Parameters()
    elements = build(fit)
    state = source().requires_grad_()
    start, stop, save = fit(0.01, 1.0, 0.45)
    options = {
        "steps_per_m": 32, "smooth_width": 1e-3, "z_save": [save], "t_start": start,
        **elements, **options,
    }
    results, gradients = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for backend in ("torch", "rust"):
            result = ct.propagate_z(state, stop, backend=backend, **options)
            assert result.integration_report.backend == backend
            found = torch.autograd.grad(total(result), [state, *fit], allow_unused=True)
            results.append(result)
            gradients.append([
                torch.zeros_like(value) if gradient is None else gradient
                for value, gradient in zip([state, *fit], found)
            ])
    expected, actual = results
    for name in ("hard_survival", "sampled_hard_survival", "diverged", "particle_ids"):
        assert torch.equal(getattr(actual, name), getattr(expected, name)), name
    for name in (
        "final_state", "final_time", "sampled_z", "sampled_states", "sampled_times",
        "smooth_survival", "sampled_smooth_survival",
    ):
        torch.testing.assert_close(
            getattr(actual, name), getattr(expected, name), rtol=accuracy, atol=accuracy / 10
        )
    intervals = [
        [interval.to_dict() for interval in result.integration_report.intervals]
        for result in results
    ]
    assert intervals[0] == intervals[1]
    for index, (value, one, other) in enumerate(zip([state, *fit], *gradients)):
        if index == 0:  # all particles share the start plane, so only the sum by z matters
            one, other = ([*g[:, :2].T, *g[:, 3:].T, g[:, 2].sum()] for g in (one, other))
            one, other = (torch.cat([v.reshape(-1) for v in g]) for g in (one, other))
        assert torch.isfinite(other).all()
        # Rounding errors of a gradient that is almost zero
        rounding = 1e-12 / (value.abs().max().item() or 1.0)
        allowed = tolerance * one.abs().max().item() + rounding
        assert (one - other).abs().max().item() <= allowed, (index, one, other)
    return actual


def stark(fit):
    return [fit(value) for value in d._default_stark_coefficients()]


FORCES = {
    "drift": lambda p: [],
    "constant": lambda p: [d.ConstantAcceleration(p(200.0, -300.0, 50.0))],
    "harmonic": lambda p: [
        d.Segment(*p(0.2, 0.7), d.HarmonicForce(p(4e5, -1e5, 2e3), p(1e-3, 0.0, 0.4)))
    ],
    "quadrupole": lambda p: [
        d.Segment(*p(0.2, 0.7), d.ElectricQuadrupole(p(6e5), p(0.0, 1e-3), p(0.4))),
        d.ConstantAcceleration(p(0.0, -9.8, 0.0)),
    ],
    "hexapole": lambda p: [d.Segment(*p(0.2, 0.7), d.MagneticHexapole(p(-4e5), p(1e-3, 0.0)))],
    "octupole": lambda p: [d.Segment(*p(0.2, 0.7), d.MagneticHexapole(p(-3e7), p(1e-3, 0.0), 4))],
    "stark": lambda p: [d.Segment(*p(0.2, 0.7), d.StarkQuadrupole(
        p(-2e4), p(0.02), p(MASS), p(1e-3, 0.0), p(0.02), stark(p), tilt_y=p(-0.01), pivot_z=p(0.4),
    ))],
}
RADII = {
    "bore": lambda p: d.Bore(*p(1e-3, 0.0, 0.3, 0.6, 7e-3)),
    "tilted bore": lambda p: d.TiltedBore(
        *p(1e-3, 0.0, -0.15, 0.15, 7e-3), tilt=p(0.02), tilt_y=p(-0.01), pivot_z=p(0.45)
    ),
    "plates": lambda p: d.PlateElectrodes(*p(0.0, 1e-3, 0.3, 0.6, 9e-3, 8e-3)),
    "tilted plates": lambda p: d.TiltedPlateElectrodes(
        *p(0.0, 1e-3, -0.15, 0.15, 9e-3, 8e-3), gap_axis="y",
        tilt=p(0.02), tilt_y=p(-0.01), pivot_z=p(0.45),
    ),
}


def alignment(fit):
    offset, tilt = fit(1e-3, -5e-4), fit(0.03, -0.02)
    return ct.Alignment(fit(0.5), *offset, *tilt)


APERTURES = {
    "circle": lambda p: d.CircularAperture(*p(0.5, 5e-3), p(1e-3, 0.0)),
    "rectangle": lambda p: d.RectangularAperture(*p(0.5, 8e-3, 9e-3), p(1e-3, 0.0)),
    "finite": lambda p: d.RectangularApertureFinite(*p(0.5, 5e-3, 6e-3, 9e-3, 1e-2), p(1e-3, 0.0)),
    "tilted circle": lambda p: TiltedCircularAperture(p(0.52), p(5e-3), p(0.0, 0.0), alignment(p)),
    "tilted finite": lambda p: TiltedAperture(
        d.RectangularApertureFinite(*p(0.5, 5e-3, 6e-3, 9e-3, 1e-2), p(1e-3, 0.0)), alignment(p)
    ),
}


@pytest.mark.parametrize("integrator", ["rk4", "rk45", "dop853"])
@pytest.mark.parametrize("force", FORCES)
def test_forces(force, integrator):
    compare(lambda p: {"forces": FORCES[force](p)}, integrator=integrator)


@pytest.mark.parametrize("nu", [1.0, 1.4])
@pytest.mark.parametrize("model", ["fast", "full", "full_potential"])
def test_fitted_lens(model, nu):
    def build(p):
        profile = d.DoubleRichardsProfile(*p(-0.15, 0.15, 0.0, 1.0, 1.0, 300.0, nu))
        field = ct.FittedPolynomialLens(
            p(3e4), p(np.asarray(ct.lens_coeffs_default)), profile, *p(0.25, 0.65), 0.0232,
            p(0.012), p(MASS), bore_start=p(0.3), bore_stop=p(0.6), force_model=model,
        )
        return {"components": [ct.Assembly([field], alignment(p))]}

    compare(build)


@pytest.mark.parametrize("detection", ["events", "nodes"])
@pytest.mark.parametrize("force", ["drift", "constant", "harmonic"])
@pytest.mark.parametrize("volume", RADII)
def test_volumes(volume, force, detection):
    result = compare(
        lambda p: {"forces": FORCES[force](p), "volumes": [RADII[volume](p)]},
        collision_detection=detection,
    )
    assert 0 < result.hard_survival.sum() < COUNT


@pytest.mark.parametrize("force", ["drift", "constant", "harmonic"])
@pytest.mark.parametrize("aperture", APERTURES)
def test_apertures(aperture, force):
    result = compare(
        lambda p: {"forces": FORCES[force](p), "apertures": [APERTURES[aperture](p)]}
    )
    assert 0 < result.hard_survival.sum() < COUNT


@pytest.mark.parametrize("options", [
    {}, {"record_path": True}, {"integrator": "rk45", "rtol": 1e-6},
    {"integrator": "dop853", "rtol": 1e-6, "record_path": True},
])
def test_beamline(options):
    """Overlapping elements, outputs inside of them and adaptive steps"""
    def build(p):
        return {
            "forces": FORCES["stark"](p) + FORCES["constant"](p),
            "volumes": [RADII[name](p) for name in ("tilted bore", "plates", "tilted plates")],
            "apertures": [APERTURES[name](p) for name in ("tilted circle", "finite", "circle")],
        }

    compare(build, accuracy=1e-6, **options)


def test_one_voltage_per_particle():
    def build(p):
        return {"forces": [
            d.Segment(0.2, 0.5, d.StarkQuadrupole(p(np.linspace(-1e4, 2e4, COUNT)), 0.02, MASS)),
            d.Segment(0.4, 0.8, d.StarkQuadrupole(p(np.linspace(3e4, 1e4, COUNT)), 0.02, MASS)),
        ]}

    compare(build)


@pytest.mark.parametrize("options", [
    {"tolerance": 1e-4, "accuracy": 1e-5},
    # Here one particle almost stops and then moves 3 m sideways. A change of its initial
    # state by 2e-16 moves it by up to 0.2 mm and changes gradients by up to 2e-4.
    {"integrator": "rk45", "rtol": 1e-6, "tolerance": 1e-3, "accuracy": 1e-4},
])
def test_diverging_particles(options):
    """They continue in a straight line and have no weight."""
    result = compare(
        lambda p: {
            "forces": [d.Segment(*p(0.2, 0.7), d.HarmonicForce(p(0.0, 0.0, 7.5e4), p(0.0, 0.0, 0.0)))],
            "volumes": [RADII["tilted bore"](p)], "apertures": [APERTURES["tilted circle"](p)],
        },
        **options,  # A particle that almost stops amplifies rounding errors
    )
    assert 0 < result.diverged.sum() < COUNT
    result = compare(lambda p: {
        "forces": [d.ConstantAcceleration((0.0, 0.0, p(-17500.0)))],
        "volumes": [RADII["bore"](p)],
    }, tolerance=1e-5, accuracy=1e-7)
    assert 0 < result.diverged.sum() < COUNT


def test_warns_of_diverged_particles():
    force = d.ConstantAcceleration((0.0, 0.0, -17500.0))
    counts = []
    for backend in ("torch", "rust"):
        with pytest.warns(RuntimeWarning, match="counted as lost") as record:
            ct.propagate_z(source(), 1.0, forces=[force], backend=backend)
        assert record[0].filename == __file__
        counts.append(str(record[0].message))
    assert counts[0] == counts[1]


@pytest.mark.parametrize("backend", ["torch", "rust"])
@pytest.mark.parametrize("plane", [0.25, 0.4375, 0.5])
@pytest.mark.parametrize("force", [None, d.HarmonicForce((1e5, 1e5, 0.0))])
def test_aperture_at_the_end_of_a_step(force, plane, backend):
    """The gradient by a tilt must not depend on where the steps end."""
    def survival(tilt):
        element = TiltedCircularAperture(plane, 5e-3, (0.0, 0.0), ct.Alignment(0.1, tilt_x=tilt))
        return ct.propagate_z(
            source(), 1.0, forces=[] if force is None else [d.Segment(0.0, 1.0, force)],
            apertures=[element], steps_per_m=16, smooth_width=1e-3, backend=backend,
            record_path=True,
        ).smooth_survival.sum()

    tilt = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    slope = torch.autograd.grad(survival(tilt), tilt)[0].item()
    expected = (survival(torch.tensor(1e-7)) - survival(torch.tensor(-1e-7))).item() / 2e-7
    assert slope == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")),
])
def test_type_and_device(device, dtype):
    state = source(dtype=dtype).to(device).requires_grad_()
    radius = torch.tensor(5e-3, dtype=dtype, device=device, requires_grad=True)
    result = ct.propagate_z(
        state, 1.0, volumes=[d.Bore(0.0, 0.0, 0.3, 0.6, radius)], smooth_width=1e-3, backend="rust"
    )
    result.smooth_survival.sum().backward()
    for item in (*vars(result).values(), state.grad, radius.grad):
        if isinstance(item, torch.Tensor):
            assert item.device.type == device
            assert not item.is_floating_point() or item.dtype == dtype
    assert radius.grad > 0


def test_selection():
    class Custom(d.HarmonicForce):
        pass

    def used(backend="auto", state=source(), **options):
        return ct.propagate_z(state, 1.0, backend=backend, **options).integration_report.backend

    strength = torch.tensor(1e4, dtype=torch.float64, requires_grad=True)
    fitted = {"forces": [d.HarmonicForce(strength)]}
    assert used(**fitted) == used(**fitted, backend="rust") == "rust"
    assert used(**fitted, backend="torch") == "torch"
    assert used(state=source()[:0]) == "torch"
    width = torch.tensor(1e-3, requires_grad=True)
    for options, reason in (
        ({"forces": [Custom(strength)]}, "force Custom"),
        ({"smooth_width": width}, "smooth_width needs gradients"),
    ):
        assert used(**options) == "torch"
        with pytest.raises(NotImplementedError, match=re.escape(reason)):
            used("rust", **options)
    with pytest.raises(ValueError, match="backend"):
        used("numba")


def test_other_kinds_of_derivative():
    def final_x(strength, backend="auto"):
        force = d.HarmonicForce((strength, strength, 0.0))
        return ct.propagate_z(source(5), 1.0, forces=[force], backend=backend).final_state[:, 0]

    strength = torch.tensor(1e5, dtype=torch.float64)
    one = torch.ones_like(strength)
    expected = torch.func.jvp(lambda k: final_x(k, "torch"), (strength,), (one,))[1]
    assert expected.abs().min() > 0
    assert torch.equal(torch.func.jvp(final_x, (strength,), (one,))[1], expected)
    torch.testing.assert_close(torch.func.jacrev(final_x)(strength), expected)

    strength.requires_grad_()
    with pytest.raises(RuntimeError, match="backend='torch'"):
        torch.autograd.grad(final_x(strength).sum(), strength, create_graph=True)
    assert not final_x(strength).isnan().any()
    with torch.no_grad():
        assert not final_x(strength).requires_grad


def test_backward_twice_and_changed_input():
    state = source().requires_grad_()
    result = ct.propagate_z(state, 1.0, forces=[d.HarmonicForce((1e5, 1e5, 0.0))], backend="rust")
    loss = result.final_state.square().sum()
    first = torch.autograd.grad(loss, state, retain_graph=True)[0]
    assert torch.equal(torch.autograd.grad(loss, state, retain_graph=True)[0], first)
    with torch.no_grad():
        state += 1
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


def test_gradient_does_not_depend_on_threads(monkeypatch):
    gradients = []
    for threads in ("1", "3", "8"):
        monkeypatch.setenv("RAYON_NUM_THREADS", threads)
        strength = torch.tensor(1e5, dtype=torch.float64, requires_grad=True)
        force = d.Segment(0.2, 0.6, d.HarmonicForce((strength, strength, 0.0)))
        result = ct.propagate_z(source(3001), 1.0, forces=[force], backend="rust")
        gradients.append(torch.autograd.grad(result.final_state.square().sum(), strength)[0])
    assert torch.equal(gradients[0], gradients[1]) and torch.equal(gradients[0], gradients[2])


def test_fit_recovers_parameters():
    """Voltage and tilt from the shape of a beam behind a lens"""
    state = source(2000)

    def beam(voltage, tilt):
        field = d.StarkQuadrupole(voltage * 1e4, 0.02, MASS, tilt=tilt * 1e-2, pivot_z=0.3)
        x = ct.propagate_z(
            state, 1.5, forces=[d.Segment(0.2, 0.7, field)], backend="rust"
        ).final_state[:, :2] * 1e3
        return torch.cat((x.mean(0), x.square().mean(0)))

    measured = beam(torch.tensor(2.5, dtype=torch.float64), torch.tensor(1.2, dtype=torch.float64))
    guess = torch.tensor([1.5, 0.0], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([guess], max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = (beam(*guess) - measured).square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    assert guess.tolist() == pytest.approx([2.5, 1.2], rel=1e-3)


@pytest.mark.parametrize("backend", ["torch", "rust"])
def test_gradients_of_several_losses_in_one_call(backend):
    def outputs(strength, radius, voltages):
        result = ct.propagate_z(
            source(4), 1.0, smooth_width=1e-3, backend=backend,
            forces=[
                d.Segment(0.2, 0.5, d.HarmonicForce((strength, strength, 0.0))),
                d.Segment(0.5, 0.7, d.StarkQuadrupole(voltages, 0.02, MASS)),
            ],
            volumes=[d.Bore(0.0, 0.0, 0.2, 0.6, radius)],
        )
        return result.final_state[:, 0], result.smooth_survival, result.final_time

    def tensor(value):
        return torch.tensor(value, dtype=torch.float64, requires_grad=True)

    inputs = (tensor(1e5), tensor(5e-3), tensor([1e4, 2e4, -1e4, 3e4]))
    jacobian = torch.autograd.functional.jacobian
    single = jacobian(outputs, inputs)
    batched = jacobian(outputs, inputs, vectorize=True)
    assert all(row[0].abs().max() > 0 for row in single[:2])
    torch.testing.assert_close(batched, single)

    x, _, _ = outputs(*inputs)
    rows = torch.autograd.grad(
        x, inputs[0], torch.eye(4, dtype=torch.float64), is_grads_batched=True, retain_graph=True
    )[0]
    torch.testing.assert_close(rows, single[0][0])
    if backend == "rust":  # the newer kind of vmap
        rows = torch.func.vmap(
            lambda by: torch.autograd.grad(x, inputs[0], by, retain_graph=True)[0]
        )(torch.eye(4, dtype=torch.float64))
        torch.testing.assert_close(rows, single[0][0])


def test_a_kept_loss_does_not_keep_the_path():
    strength = torch.tensor(1e5, dtype=torch.float64, requires_grad=True)
    force = d.Segment(0.2, 0.6, d.HarmonicForce((strength, strength, 0.0)))
    result = ct.propagate_z(source(), 1.0, forces=[force], backend="rust", record_path=True)
    path = result.sampled_states
    node = path.grad_fn
    held = [
        value for value in node.walk.values() if isinstance(value, np.ndarray)
    ] + list(node.saved_tensors)
    assert max(np.prod(value.shape) for value in held) <= 6 * COUNT
    assert "out" not in node.walk
    loss = result.final_state[:, 0].sum()
    del result, path
    loss.backward()
    assert strength.grad.abs() > 0


@pytest.mark.parametrize("width", [0.0, -1.0, float("nan"), float("inf")])
@pytest.mark.parametrize("backend", ["torch", "rust"])
def test_smooth_width_must_be_positive_and_finite(width, backend):
    with pytest.raises(ValueError, match="positive and finite"):
        ct.propagate_z(source(), 1.0, smooth_width=width, backend=backend)
