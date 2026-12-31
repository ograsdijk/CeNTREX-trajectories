"""Single precision, diverging particles, input checks, wall probes and adaptive steps."""

import math

import pytest
import torch

import centrex_trajectories as ct
from centrex_trajectories import differentiable as d
from centrex_trajectories.assembly import TiltedAperture, TiltedCircularAperture

MASS = ct.TlF().mass
PROFILE = d.DoubleRichardsProfile(-0.25, 0.25, 0.0, 1.0, 1.0, 300.0, 1.0)


def source(count, *, spread=3e-3, transverse=3.0, seed=1, dtype=torch.float64):
    generator = torch.Generator().manual_seed(seed)
    state = torch.zeros(count, 6, dtype=torch.float64)
    state[:, :2] = torch.randn(count, 2, generator=generator, dtype=torch.float64) * spread
    state[:, 3:5] = torch.randn(count, 2, generator=generator, dtype=torch.float64) * transverse
    state[:, 5] = 184 + 10 * torch.randn(count, generator=generator, dtype=torch.float64)
    return state.to(dtype)


def lens(**options):
    return ct.FittedPolynomialLens(
        3e4, ct.lens_coeffs_default, PROFILE, 0.2, 0.8, 0.0232, 0.02225, MASS,
        bore_start=0.25, bore_stop=0.75, **options,
    )


def runaway(model="fast"):
    """A fitted field used far outside its valid radius."""
    return d.Segment(0.2, 0.8, d.PolynomialElectrostaticLens(
        3e4, ct.lens_coeffs_default, MASS, pivot_z=0.5, force_model=model, potential_z=PROFILE,
        potential_z_derivative=PROFILE.derivative,
        potential_z_second_derivative=PROFILE.second_derivative,
    ))


@pytest.mark.parametrize("force", [
    d.StarkQuadrupole(3e4, 0.02225, MASS),
    d.PolynomialElectrostaticLens(3e4, ct.lens_coeffs_default, MASS),
])
def test_stark_force_is_accurate_in_single_precision(force):
    state = source(200)
    double = force.acceleration(None, state)
    single = force.acceleration(None, state.float()).double()
    torch.testing.assert_close(single, double, rtol=2e-4, atol=1e-2)
    assert double.abs().max() > 100


def test_lens_run_agrees_between_single_and_double_precision():
    state = source(2000)
    options = dict(components=[lens()], forces=[d.Gravity()], steps_per_m=64)
    double = ct.propagate_z(state, 1.5, **options)
    single = ct.propagate_z(state.float(), 1.5, **options)
    both = double.hard_survival & single.hard_survival
    assert (double.hard_survival != single.hard_survival).sum() <= 2
    assert (double.final_state - single.final_state.double())[both, :2].abs().max() < 1e-6


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("tilt", [0.0, 1e-9, 1e-3])
@pytest.mark.parametrize("planes", [[], [0.3, 0.5]])
@pytest.mark.parametrize("force", [None, d.Gravity(), d.HarmonicForce((100.0, 100.0, 0.0))])
def test_tilted_aperture_on_a_step_boundary_is_applied_once(dtype, tilt, planes, force):
    state = source(3000, spread=4e-3, transverse=0.0, dtype=dtype)
    forces = [] if force is None else [force]
    at_plane = ct.propagate_z(state, 0.5, forces=forces).final_state
    margin = 5e-3 - at_plane[:, :2].norm(dim=1)
    clear = margin.abs() > 2e-5
    aperture = TiltedCircularAperture(
        0.5, 5e-3, (0.0, 0.0), ct.Alignment(pivot_z=0.5, tilt_x=tilt)
    )
    options = dict(apertures=[aperture], forces=forces, z_save=planes)
    kept = ct.propagate_z(state, 1.0, smooth_width=1e-3, **options)
    pruned = ct.propagate_z_hard(state, 1.0, **options)
    assert torch.equal(kept.hard_survival[clear], (margin > 0)[clear])
    assert torch.equal(pruned.hard_survival, kept.hard_survival)
    # One factor, not zero or two
    torch.testing.assert_close(
        kept.smooth_survival, torch.sigmoid(margin / 1e-3), atol=5e-3, rtol=0
    )


def test_tilted_aperture_on_the_source_plane_is_applied_once():
    state = source(500, spread=4e-3)
    aperture = TiltedCircularAperture(0.0, 5e-3, (0.0, 0.0), ct.Alignment(tilt_x=0.0))
    result = ct.propagate_z(state, 1.0, apertures=[aperture], smooth_width=1e-3)
    expected = torch.sigmoid((5e-3 - state[:, :2].norm(dim=1)) / 1e-3)
    torch.testing.assert_close(result.smooth_survival, expected)


@pytest.mark.parametrize("integrator", ["rk4", "rk45", "dop853"])
def test_diverging_particle_does_not_affect_the_others(integrator):
    state = source(20, transverse=0.5)
    wide = torch.cat((state, torch.tensor([[0.05, 0.0, 0.0, 60.0, 0.0, 184.0]]).double()))
    options = dict(forces=[runaway()], integrator=integrator)
    alone = ct.propagate_z(state, 1.0, **options)
    voltage = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    with pytest.warns(RuntimeWarning, match=r"1 particle\(s\)"):
        mixed = ct.propagate_z(wide * voltage, 1.0, **options)
    assert mixed.diverged.tolist() == [False] * 20 + [True]
    assert not mixed.hard_survival[-1] and mixed.smooth_survival[-1] == 0
    assert torch.isfinite(mixed.sampled_states).all()
    torch.testing.assert_close(mixed.final_state[:-1], alone.final_state, rtol=1e-12, atol=1e-15)
    (mixed.smooth_survival * mixed.final_state[:, 0].square()).sum().backward()
    assert torch.isfinite(voltage.grad)
    assert not alone.diverged.any()

    with pytest.warns(RuntimeWarning):
        pruned = ct.propagate_z_hard(wide, 1.0, **options)
    assert pruned.rejection_kind.tolist() == [0] * 20 + [3]
    assert pruned.rejection_counts() == {"diverged": 1}
    assert 0.2 <= pruned.rejection_z[-1] <= 0.8
    torch.testing.assert_close(pruned.final_state, alone.final_state, rtol=1e-12, atol=1e-15)


def test_whole_batch_can_diverge():
    wide = torch.tensor([[0.05, 0.0, 0.0, 60.0, 0.0, 184.0]]).double()
    with pytest.warns(RuntimeWarning):
        kept = ct.propagate_z(wide, 1.0, forces=[runaway()])
    with pytest.warns(RuntimeWarning):
        pruned = ct.propagate_z_hard(wide, 1.0, forces=[runaway()])
    assert kept.diverged.item() and len(pruned.final_state) == 0


def test_invalid_sizes_and_positions_are_rejected():
    with pytest.raises(ValueError, match="radius must be positive"):
        d.CircularAperture(0.5, -1e-3)
    with pytest.raises(ValueError, match="width_y must be positive"):
        d.RectangularAperture(0.5, 1e-3, 0.0)
    state = source(3)
    with pytest.raises(ValueError, match="lens or tilted volume lies outside"):
        ct.propagate_z(state, 0.1, components=[lens()])
    aperture = TiltedCircularAperture(
        0.9, 0.01, (0.0, 0.0), ct.Alignment(pivot_z=0.5, tilt_x=0.01)
    )
    with pytest.raises(ValueError, match="opening of a tilted aperture"):
        ct.propagate_z_hard(state, 0.8, apertures=[aperture])


class _WithoutShortcut:
    """The same volume without the clearance shortcut, sampled very finely."""

    def __init__(self, volume):
        self.start, self.stop, self.signed_margin = -10.0, 10.0, volume.signed_margin
        self.lab_z_bounds = lambda: (0.0, 1.5)


@pytest.mark.parametrize("volume", [
    d.TiltedBore(1e-3, 0.0, -0.25, 0.25, 8e-3, tilt=0.01, tilt_y=-0.02, pivot_z=0.5),
    d.PlateElectrodes(0.0, 1e-3, 0.3, 0.7, 0.02, 0.012, gap_axis="y"),
    d.TiltedPlateElectrodes(
        0.0, 0.0, -0.2, 0.2, 0.02, 0.012, gap_axis="y", tilt=0.02, tilt_y=0.01, pivot_z=0.5
    ),
])
def test_wall_checks_find_the_hits_of_a_fine_sampling(volume):
    state = source(2000, spread=2e-3)
    options = dict(forces=[d.HarmonicForce((3e3, 3e3, 0.0))], steps_per_m=64)
    tested = ct.propagate_z_hard(state, 1.5, volumes=[volume], **options)
    kept = ct.propagate_z(state, 1.5, volumes=[volume], **options)
    fine = ct.propagate_z_hard(
        state, 1.5, volumes=[_WithoutShortcut(volume)], collision_substeps=200, **options
    )
    assert 100 < tested.hard_survival.sum() < 1900
    assert torch.equal(tested.hard_survival, kept.hard_survival)
    assert not (tested.hard_survival & ~fine.hard_survival).any()
    # The fine sampling has no probe at tilted ends, so it may miss a few
    assert (tested.hard_survival != fine.hard_survival).sum() <= 4
    both = ~tested.hard_survival & ~fine.hard_survival
    difference = (tested.rejection_state - fine.rejection_state)[both]
    assert (difference[:, :3].norm(dim=1) > 1e-6).sum() <= 4


def test_minimum_probe_margin_keeps_value_and_gradient():
    state = source(300, transverse=1.0)

    def objective(radius, tilt):
        bore = d.TiltedBore(0.0, 0.0, -0.25, 0.25, radius, tilt=tilt, pivot_z=0.5)
        result = ct.propagate_z(
            state, 1.0, volumes=[bore], forces=[d.HarmonicForce((3e3, 3e3, 0.0))],
            smooth_width=1e-3, steps_per_m=64,
        )
        return result.smooth_survival.sum()

    values = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (8e-3, 0.01)]
    gradients = torch.autograd.grad(objective(*values), values)
    for index, step in enumerate((1e-7, 1e-7)):
        shifted = [
            [v.detach() + sign * step * (i == index) for i, v in enumerate(values)]
            for sign in (1, -1)
        ]
        numeric = (objective(*shifted[0]) - objective(*shifted[1])) / (2 * step)
        assert gradients[index].item() == pytest.approx(numeric.item(), rel=1e-3)


@pytest.mark.parametrize("integrator", ["rk45", "dop853"])
def test_adaptive_steps_with_collisions(integrator):
    state = source(600)
    options = dict(
        components=[ct.Assembly([lens()], ct.Alignment(pivot_z=0.5, tilt_x=2e-3))],
        forces=[d.Gravity()], integrator=integrator,
    )
    reference = ct.propagate_z_hard(state, 1.5, steps_per_m=384, **options)
    adaptive = ct.propagate_z_hard(state, 1.5, rtol=1e-8, atol=1e-10, **options)
    kept = ct.propagate_z(state, 1.5, rtol=1e-8, atol=1e-10, z_save=[0.6], **options)
    assert torch.equal(adaptive.hard_survival, reference.hard_survival)
    assert torch.equal(kept.hard_survival, reference.hard_survival)
    assert (adaptive.final_state - reference.final_state)[:, :2].abs().max() < 2e-8
    assert (kept.final_state[kept.hard_survival] - reference.final_state)[:, :2].abs().max() < 2e-8
    interval = next(i for i in adaptive.integration_report.intervals if "adaptive" in i.method)
    assert interval.steps > 1


def test_adaptive_gradient_and_loose_tolerance():
    state = source(50, transverse=0.5)
    voltage = torch.tensor(3e4, dtype=torch.float64, requires_grad=True)

    def final(value, **options):
        component = lens()
        component.voltage = value
        return ct.propagate_z(state, 1.2, components=[component], integrator="dop853", **options)

    fixed = torch.autograd.grad(final(voltage, steps_per_m=256).final_state[:, 0].sum(), voltage)[0]
    tight = final(voltage, rtol=1e-9, atol=1e-11)
    adaptive = torch.autograd.grad(tight.final_state[:, 0].sum(), voltage)[0]
    assert adaptive.item() == pytest.approx(fixed.item(), rel=1e-6)
    loose = final(voltage, rtol=1e-3, atol=1e-5)
    count = [sum(i.steps for i in r.integration_report.intervals) for r in (loose, tight)]
    assert count[0] < count[1]


def test_adaptive_options_are_validated():
    state = source(2)
    with pytest.raises(ValueError, match="rk45"):
        ct.propagate_z(state, 1.0, rtol=1e-6)
    with pytest.raises(ValueError, match="step_schedule"):
        ct.propagate_z(state, 1.0, rtol=1e-6, integrator="rk45", step_schedule=[1])


def test_adaptive_run_with_a_diverging_particle():
    """A slow particle turns back inside a retarding field; fast ones pass."""
    state = source(10, transverse=0.5)
    slow = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 50.0]], dtype=torch.float64)
    options = dict(forces=[d.HarmonicForce((0.0, 0.0, 1e4))], integrator="rk45", rtol=1e-6)
    alone = ct.propagate_z(state, 1.0, **options)
    with pytest.warns(RuntimeWarning):
        result = ct.propagate_z(torch.cat((state, slow)), 1.0, **options)
    assert result.diverged.tolist() == [False] * 10 + [True]
    assert torch.isfinite(result.final_state).all()
    expected = (state[:, 5].square() - 1e4).sqrt()
    torch.testing.assert_close(alone.final_state[:, 5], expected, rtol=1e-6, atol=0)
    torch.testing.assert_close(result.final_state[:-1, 5], expected, rtol=1e-6, atol=0)


def test_empty_batch():
    for propagate in (ct.propagate_z, ct.propagate_z_hard):
        for options in ({}, {"integrator": "rk45", "rtol": 1e-6}):
            result = propagate(source(0), 1.5, components=[lens()], **options)
            assert result.final_state.shape == (0, 6)


def test_tilted_rectangle_uses_the_rotated_opening():
    angle = 0.3
    aperture = TiltedAperture(
        d.RectangularAperture(0.5, 0.02, 0.01), ct.Alignment(pivot_z=0.5, tilt_x=angle)
    )
    # Straight along z, the opening appears shortened by cos(angle) in y
    y = torch.tensor([0.99, 1.01], dtype=torch.float64) * 0.005 * math.cos(angle)
    state = torch.zeros(2, 6, dtype=torch.float64)
    state[:, 1], state[:, 5] = y, 200.0
    result = ct.propagate_z_hard(state, 1.0, apertures=[aperture])
    assert result.hard_survival.tolist() == [True, False]


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA GPU"
))]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("volumes", [[], [d.Bore(0.0, 0.0, 0.2, 0.7, 0.02)]])
def test_particle_stopped_by_a_constant_force_does_not_affect_the_others(device, volumes):
    state = source(20, transverse=0.5).to(device)
    slow = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 10.0]], dtype=torch.float64, device=device)
    push = torch.tensor(-100.0, dtype=torch.float64, device=device, requires_grad=True)
    # Not reached by the slow particle: its force must stay off afterwards
    aperture = TiltedCircularAperture(0.8, 0.05, (0.0, 0.0), ct.Alignment(pivot_z=0.8, tilt_x=0.1))

    def options(force):
        return dict(
            forces=[d.ConstantAcceleration((0.0, 0.0, force)), d.Gravity()],
            volumes=volumes, apertures=[aperture], z_save=[0.1, 0.6],
        )

    alone = ct.propagate_z(state, 1.0, **options(-100.0))
    both = torch.cat((slow, state))
    with pytest.warns(RuntimeWarning, match=r"1 particle\(s\)"):
        kept = ct.propagate_z(both, 1.0, **options(push))
    with pytest.warns(RuntimeWarning, match=r"1 particle\(s\)"):
        pruned = ct.propagate_z_hard(both, 1.0, **options(-100.0))
    assert kept.diverged.tolist() == [True] + [False] * 20
    assert not kept.hard_survival[0] and kept.smooth_survival[0] == 0
    assert torch.isfinite(kept.sampled_states).all()
    torch.testing.assert_close(kept.final_state[1:], alone.final_state, rtol=1e-12, atol=1e-15)
    torch.testing.assert_close(pruned.final_state, alone.final_state, rtol=1e-12, atol=1e-15)
    assert pruned.rejection_counts() == {"diverged": 1}
    kept.final_state[:, 5].sum().backward()
    assert torch.isfinite(push.grad)


def test_warning_leaves_out_particles_that_hit_a_wall_first():
    state = source(2000, transverse=15.0)
    options = dict(forces=[runaway()], volumes=[d.Bore(0.0, 0.0, 0.25, 0.75, 0.02225)])
    with pytest.warns(RuntimeWarning) as pruned_warning:
        pruned = ct.propagate_z_hard(state, 1.5, **options)
    with pytest.warns(RuntimeWarning) as kept_warning:
        kept = ct.propagate_z(state, 1.5, **options)
    count = pruned.rejection_counts()["diverged"]
    assert count < kept.diverged.sum()
    for messages in (pruned_warning, kept_warning):
        assert str(messages[0].message).startswith(f"{count} particle(s)")
    assert torch.equal(kept.hard_survival, pruned.hard_survival)


def test_tilted_aperture_must_lie_inside_the_range():
    alignment = ct.Alignment(pivot_z=1.0, tilt_x=0.05)
    state = source(10)
    for aperture in (
        TiltedCircularAperture(1.0, 3e-3, (0.0, 0.0), alignment),
        TiltedAperture(d.RectangularAperture(1.0, 0.01, 6e-3), alignment),
    ):
        low, high = (float(z) for z in aperture.lab_z_bounds())
        assert high - low == pytest.approx(2 * 3e-3 * math.sin(0.05))
        for stop in (1.0, 1.0001):
            with pytest.raises(ValueError, match="opening of a tilted aperture"):
                ct.propagate_z(state, stop, apertures=[aperture])
        ct.propagate_z(state, 1.001, apertures=[aperture])
    shifted = TiltedCircularAperture(1.0, 3e-3, (0.0, 0.1), alignment)
    assert float(shifted.lab_z_bounds()[0]) == pytest.approx(1.0 - 0.103 * math.sin(0.05))


@pytest.mark.parametrize("force", [d.Gravity(), d.HarmonicForce((1e-6, 0.0, 0.0))])
def test_loss_is_attributed_to_the_first_contact(force):
    """Contacts within one step or exact interval are ordered by time."""
    state = source(3000)

    def tilted(z, radius, name):
        return TiltedCircularAperture(
            z, radius, (0.0, 0.0), ct.Alignment(pivot_z=z, tilt_x=0.01), name=name
        )

    def bore(stop):
        return d.Bore(0.0, 0.0, 0.1, stop, 4e-3, name="bore")

    first, second = tilted(0.2, 3e-3, "first"), tilted(0.6, 3e-3, "second")
    orders = [
        ct.propagate_z_hard(state, 1.0, apertures=order, forces=[force])
        for order in ([first, second], [second, first])
    ]
    assert orders[0].rejection_counts() == orders[1].rejection_counts()
    alone = ct.propagate_z_hard(state, 1.0, apertures=[first], forces=[force])
    assert orders[0].rejection_counts()["first"] == alone.rejection_counts()["first"]

    # A large step, so that both contacts often fall into the same one
    aperture = tilted(0.65, 3e-3, "aperture")
    result = ct.propagate_z_hard(
        state, 1.0, apertures=[aperture], volumes=[bore(0.7)], forces=[force], steps_per_m=5
    )
    # Straight lines, up to the drop under gravity
    before = ct.propagate_z_hard(state, 0.65, volumes=[bore(0.65)], forces=[force])
    elements = result.rejection_elements()
    late = (before.rejection_z - 0.65).abs() < 1e-3
    for row in torch.nonzero(~late).flatten().tolist():
        assert (elements[row] == "bore") == (not before.hard_survival[row])
    contact = result.rejection_z[result.rejection_kind == 1]
    assert len(contact) > 10 and ((contact - 0.65).abs() < 1e-3).all()


@pytest.mark.parametrize("integrator", ["rk4", "dop853"])
def test_one_voltage_per_particle(integrator):
    count = 400
    state = source(count)
    voltage = torch.linspace(1e4, 3e4, count, dtype=torch.float64)

    def options(value):
        return dict(
            forces=[d.Gravity(), d.Segment(0.2, 0.8, d.StarkQuadrupole(value, 0.02, MASS))],
            volumes=[d.Bore(0.0, 0.0, 0.2, 0.8, 6e-3)], integrator=integrator, steps_per_m=32,
        )

    pruned = ct.propagate_z_hard(state, 1.0, **options(voltage))
    kept = ct.propagate_z(state, 1.0, **options(voltage))
    assert 20 < pruned.hard_survival.sum() < count - 20
    assert torch.equal(pruned.hard_survival, kept.hard_survival)
    torch.testing.assert_close(
        pruned.final_state, kept.final_state[kept.hard_survival], rtol=1e-12, atol=1e-15
    )
    row = int(pruned.final_source_indices[-1])
    single = ct.propagate_z(state[row:row + 1], 1.0, **options(voltage[row]))
    torch.testing.assert_close(pruned.final_state[-1:], single.final_state, rtol=1e-12, atol=1e-15)


def test_a_broken_force_still_reports_its_own_error():
    class Broken(d.ForceComponent):
        def acceleration(self, time, state):
            raise ValueError("my error")

    aperture = d.CircularAperture(0.1, 2e-3)
    with pytest.raises(ValueError, match="my error"):
        ct.propagate_z_hard(
            source(50), 1.0, forces=[d.Segment(0.2, 0.5, Broken())], apertures=[aperture]
        )


def test_quadrupole_force_does_not_depend_on_the_voltage_sign():
    state = source(100)
    forces = [d.StarkQuadrupole(v, 0.02, MASS).acceleration(None, state) for v in (3e4, -3e4)]
    assert torch.equal(*forces)


def test_lost_particles_do_not_set_the_adaptive_step():
    state = source(300)
    options = dict(components=[lens()], integrator="dop853", rtol=1e-8)
    kept = ct.propagate_z(state, 1.5, **options)
    pruned = ct.propagate_z_hard(state, 1.5, **options)
    steps = [
        sum(i.steps for i in r.integration_report.intervals) for r in (kept, pruned)
    ]
    assert steps[0] <= 1.3 * steps[1]
    assert torch.equal(kept.hard_survival, pruned.hard_survival)


@pytest.mark.parametrize("integrator, evaluations", [("rk4", 4), ("rk45", 6), ("dop853", 12)])
def test_force_at_the_end_of_a_step_is_reused(integrator, evaluations):
    class Counting(d.HarmonicForce):
        calls = 0

        def acceleration(self, time, state):
            type(self).calls += 1
            return super().acceleration(time, state)

    volumes = [d.Bore(0.0, 0.0, 0.0, 1.0, 0.05)]
    state = source(50)
    for propagate in (ct.propagate_z, ct.propagate_z_hard):
        Counting.calls = 0
        propagate(
            state, 1.0, forces=[Counting((1e3, 1e3, 0.0))], volumes=volumes,
            steps_per_m=20, integrator=integrator,
        )
        assert Counting.calls == 20 * evaluations + 1


@pytest.mark.parametrize("shape", [(7, 7), (3, 5), (2, 1), (1, 3)])
def test_polynomial_derivatives(shape):
    generator = torch.Generator().manual_seed(3)
    coefficients = torch.randn(shape, generator=generator, dtype=torch.float64, requires_grad=True)
    x, y = torch.randn(2, 20, generator=generator, dtype=torch.float64).requires_grad_().unbind()
    values = d.PolynomialElectrostaticLens._poly2d_bundle(coefficients, x, y)
    direct = sum(
        coefficients[i, j] * x**i * y**j for i in range(shape[0]) for j in range(shape[1])
    )
    torch.testing.assert_close(values[0], direct)

    def gradient(value, variable):
        if not value.requires_grad:
            return torch.zeros_like(variable)
        result = torch.autograd.grad(value.sum(), variable, create_graph=True, allow_unused=True)[0]
        return torch.zeros_like(variable) if result is None else result

    dx, dy = gradient(direct, x), gradient(direct, y)
    expected = (dx, dy, gradient(dx, x), gradient(dx, y), gradient(dy, y))
    for actual, value in zip(values[1:], expected):
        torch.testing.assert_close(actual, value)


def test_axial_profile_derivatives():
    profile = d.DoubleRichardsProfile(-0.2, 0.25, 0.1, 0.9, 0.7, 40.0, 1.7)
    z = torch.linspace(-0.4, 0.4, 41, dtype=torch.float64, requires_grad=True)
    value, first, second = profile.with_derivatives(z)
    numeric_first = torch.autograd.grad(value.sum(), z, create_graph=True)[0]
    numeric_second = torch.autograd.grad(numeric_first.sum(), z)[0]
    torch.testing.assert_close(first, numeric_first)
    torch.testing.assert_close(second, numeric_second)
    assert torch.equal(profile.derivative(z), first)
    assert torch.equal(profile.second_derivative(z), second)


def test_shared_constants_keep_gradients_after_inference_mode():
    # Numbers are cached as tensors; these values are used nowhere else
    state = source(20)
    force = d.StarkQuadrupole(21234.5, 0.0212345, MASS)
    with torch.inference_mode():
        expected = ct.propagate_z(state, 0.3, forces=[force]).final_state.clone()
    source_state = state.clone().requires_grad_()
    final = ct.propagate_z(source_state, 0.3, forces=[force]).final_state
    final.square().sum().backward()
    assert torch.equal(final.detach(), expected)
    assert torch.isfinite(source_state.grad).all() and source_state.grad.any()
