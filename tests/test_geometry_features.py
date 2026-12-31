"""Plate orientation, tilt about y, assemblies, loss names and the beamline plot."""

import pytest
import torch

import centrex_trajectories as ct
from centrex_trajectories import differentiable as d
from centrex_trajectories.analytic_collisions import first_hit_constant_acceleration
from centrex_trajectories.assembly import (
    TiltedAperture,
    TiltedCircularAperture,
    compile_components,
)
from centrex_trajectories.beamline_elements import Beamline, BeamlineElement
from centrex_trajectories.volume_geometry import rotate_to_lab, rotate_to_local

from test_propagation_robustness import lens, source

SWAP = [1, 0, 2, 4, 3, 5]


@pytest.mark.parametrize("force", [d.Gravity((1.0, -2.0, 0.0)), None])
def test_vertical_gap_is_the_x_gap_with_x_and_y_swapped(force):
    state = source(3000)
    swapped_force = None if force is None else d.Gravity((-2.0, 1.0, 0.0))
    left_right = ct.propagate_z_hard(
        state, 1.0, volumes=[d.PlateElectrodes(1e-3, 2e-3, 0.3, 0.8, 0.02, 0.01)],
        forces=[force] if force else [],
    )
    above_below = ct.propagate_z_hard(
        state[:, SWAP], 1.0,
        volumes=[d.PlateElectrodes(2e-3, 1e-3, 0.3, 0.8, 0.02, 0.01, gap_axis="y")],
        forces=[swapped_force] if force else [],
    )
    assert 0 < left_right.hard_survival.sum() < 3000
    assert torch.equal(left_right.hard_survival, above_below.hard_survival)
    assert torch.equal(left_right.final_state, above_below.final_state[:, SWAP])
    methods = {i.collision_method for i in above_below.integration_report.intervals}
    assert "analytic_constant_acceleration" in methods
    with pytest.raises(ValueError, match="gap_axis"):
        d.PlateElectrodes(0.0, 0.0, 0.3, 0.8, 0.02, 0.01, gap_axis="z")


def test_rotations_are_inverse_and_match_the_documented_direction():
    vector = torch.randn(5, 3, dtype=torch.float64)
    tilt_x, tilt_y = 0.2, -0.3
    back = rotate_to_lab(rotate_to_local(vector, tilt_x, tilt_y), tilt_x, tilt_y)
    torch.testing.assert_close(back, vector)
    axis = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    assert rotate_to_lab(axis, 0.1, 0.0)[0, 1] > 0
    assert rotate_to_lab(axis, 0.0, 0.1)[0, 0] < 0


def test_y_tilt_is_the_x_tilt_seen_from_the_side():
    """Swapping x and y turns tilt_x=a into tilt_y=-a for a symmetric setup."""
    state = source(1500)
    angle = 8e-3
    results = []
    for tilt, particles in (
        (dict(tilt_x=angle), state), (dict(tilt_y=-angle), state[:, SWAP])
    ):
        alignment = ct.Alignment(pivot_z=0.5, **tilt)
        stark = d.StarkQuadrupole(
            3e4, 0.02225, ct.TlF().mass, tilt=alignment.tilt_x, tilt_y=alignment.tilt_y,
            pivot_z=0.5,
        )
        assembly = ct.Assembly(
            [d.CircularAperture(0.15, 9e-3), d.Bore(0.0, 0.0, 0.25, 0.75, 0.012)], alignment
        )
        results.append(ct.propagate_z_hard(
            particles, 1.2, components=[assembly], forces=[d.Segment(0.25, 0.75, stark)],
        ))
    first, second = results
    assert 100 < first.hard_survival.sum() < 1400
    assert torch.equal(first.hard_survival, second.hard_survival)
    torch.testing.assert_close(first.final_state, second.final_state[:, SWAP], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("model", ["fast", "full_potential"])
def test_tilted_lens_is_an_untilted_lens_seen_in_its_own_frame(model):
    lab = source(200, spread=2e-3)
    lab[:, 2] = 0.5 + torch.linspace(-0.2, 0.2, 200, dtype=torch.float64)
    alignment = ct.Alignment(pivot_z=0.5, offset_x=1e-3, offset_y=-2e-3, tilt_x=0.02, tilt_y=0.03)
    origin = torch.tensor([1e-3, -2e-3, 0.5], dtype=torch.float64)
    local = lab.clone()
    local[:, :3] = rotate_to_local(lab[:, :3] - origin, 0.02, 0.03)
    local[:, 2] += 0.5
    tilted = lens(force_model=model).expand(alignment)[0][0]
    straight = lens(force_model=model).expand(ct.Alignment(pivot_z=0.5))[0][0]
    expected = rotate_to_lab(straight.acceleration(None, local), 0.02, 0.03)
    actual = tilted.acceleration(None, lab)
    assert actual.abs().max() > 100
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-7)


@pytest.mark.parametrize("volume", [
    d.Bore(1e-3, 0.0, 0.3, 0.7, 8e-3),
    d.PlateElectrodes(0.0, 1e-3, 0.3, 0.7, 0.02, 0.012),
    d.PlateElectrodes(0.0, 0.0, 0.3, 0.7, 0.02, 0.012, gap_axis="y"),
])
def test_exact_contacts_of_tilted_volumes_match_sampling(volume):
    aligned = ct.Assembly(
        [volume], ct.Alignment(pivot_z=0.5, offset_y=1e-3, tilt_x=0.015, tilt_y=-0.01)
    ).expand()[2][0]
    state = source(1500)
    forces = [d.Gravity((0.0, -300.0, 0.0))]
    exact = ct.propagate_z_hard(state, 1.0, volumes=[aligned], forces=forces)
    times = torch.linspace(0, 1, 4001, dtype=torch.float64)
    duration = 1.0 / state[:, 5]
    worst = torch.full((1500,), float("inf"), dtype=torch.float64)
    for t in times:
        elapsed = (duration * t)[:, None]
        point = state.clone()
        point[:, :3] += state[:, 3:] * elapsed
        point[:, 1] -= 150.0 * elapsed[:, 0] ** 2
        worst = torch.minimum(worst, aligned.signed_margin(point))
    clear = worst.abs() > 1e-5
    # Within one sample of a tilted end the sampling can miss a hit
    assert (exact.hard_survival != (worst >= 0))[clear].sum() <= 3
    contact = exact.rejection_state[exact.rejection_kind == 2]
    assert len(contact) > 100
    inside = contact[:, 2] > 0.32
    assert aligned.signed_margin(contact[inside]).clamp(max=0).abs().median() < 1e-9


@pytest.mark.parametrize("small", [1e-14, 1e-9, 1e-3, 1.0, -1e-9])
def test_plate_entry_is_found_at_any_longitudinal_acceleration(small):
    """A tiny acceleration must not shift the entry point off the plate face."""
    state = source(3000)
    plates = d.PlateElectrodes(0.0, 0.0, 0.3, 0.7, 0.02, 0.012)
    straight = ct.propagate_z_hard(state, 1.0, volumes=[plates])
    pushed = first_hit_constant_acceleration(
        plates, state, state.new_zeros(3000), 1.0 / state[:, 5], (0.0, 0.0, small)
    )[0]
    difference = (pushed == straight.hard_survival).sum()
    assert difference <= (3 if abs(small) == 1.0 else 0)


@pytest.mark.parametrize("gap_axis", ["x", "y"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_short_clip_of_a_plate_corner_is_found(gap_axis, dtype):
    """Contacts far shorter than the probe spacing, at each edge of a plate."""
    # Gap, width and z position at the clipped edge, and slopes towards the plate
    plates = d.PlateElectrodes(0.0, 0.0, 0.3, 0.7, 0.02, 0.012, gap_axis=gap_axis)
    clip = 2e-5
    rows = []
    for z_edge, slope in ((0.7, 0.05), (0.3, -0.05)):  # leaves at stop, enters at start
        rows.append((0.006 + clip - slope * z_edge, 0.0, slope, 0.0))
    # Enters over the gap face, then leaves over the side edge
    rows.append((0.006 + clip - 0.05 * 0.503, 0.010 - 0.05 * 0.503, 0.05, 0.05))
    state = torch.tensor(
        [[g, a, 0.0, 200 * vg, 200 * va, 200.0] for g, a, vg, va in rows], dtype=dtype
    )
    if gap_axis == "y":
        state = state[:, SWAP]
    # Numerical integration of an essentially force-free path
    forces = [d.HarmonicForce((1e-9, 0.0, 0.0))]
    for steps in (32, 100, 128):
        options = dict(volumes=[plates], forces=forces, steps_per_m=steps)
        assert not ct.propagate_z_hard(state, 1.0, **options).hard_survival.any()
        assert not ct.propagate_z(state, 1.0, **options).hard_survival.any()
    assert not ct.propagate_z_hard(state, 1.0, volumes=[plates]).hard_survival.any()


def test_plate_margin_gradient_is_finite_for_planes_that_are_never_reached():
    state = source(300)
    gravity = torch.tensor([0.0, -300.0, 0.0], dtype=torch.float64, requires_grad=True)
    result = ct.propagate_z(
        state, 1.0, volumes=[d.PlateElectrodes(0.0, 0.0, 0.3, 0.7, 0.02, 0.012)],
        forces=[d.Gravity(gravity)], smooth_width=1e-3,
    )
    result.smooth_survival.sum().backward()
    assert torch.isfinite(gravity.grad).all() and gravity.grad.abs().max() > 0


def test_assembly_aligns_plates_and_rectangles():
    parts = [
        d.RectangularAperture(0.4, 0.01, 0.02, center=(1e-3, 0.0), name="slit"),
        d.RectangularApertureFinite(0.45, 0.01, 0.02, 0.03, 0.04),
        d.PlateElectrodes(0.0, 0.0, 0.5, 0.7, 0.02, 0.01, gap_axis="y"),
    ]
    shifted = ct.Assembly(parts, ct.Alignment(offset_x=2e-3, offset_y=-1e-3), name="unit").expand()
    assert shifted[1][0].center == (3e-3, -1e-3)
    assert parts[0].center == (1e-3, 0.0)
    assert isinstance(shifted[1][1], d.RectangularApertureFinite)
    assert [item.name for item in shifted[1] + shifted[2]] == [
        "unit/slit", "unit/RectangularApertureFinite", "unit/PlateElectrodes"
    ]
    # A tensor angle of zero stays connected to the gradient
    angle = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    state = source(200, spread=5e-3)

    def weight(value):
        assembly = ct.Assembly(parts, ct.Alignment(pivot_z=0.5, tilt_x=value))
        return ct.propagate_z(
            state, 1.0, components=[assembly], smooth_width=1e-3
        ).smooth_survival.sum()

    tilted = ct.Assembly(parts, ct.Alignment(pivot_z=0.5, tilt_x=angle)).expand()
    assert isinstance(tilted[1][0], TiltedAperture)
    gradient = torch.autograd.grad(weight(angle), angle)[0].item()
    with torch.no_grad():
        step = 1e-6
        numeric = (weight(angle + step) - weight(angle - step)).item() / (2 * step)
    assert gradient == pytest.approx(numeric, rel=1e-2)


def test_loss_counts_are_sorted_by_number_then_geometry():
    states = source(6)
    states[:, :5] = 0.0
    states[1:, 0] = torch.tensor([3e-3, 5e-3, 5e-3, 7e-3, 7e-3])
    apertures = [d.CircularAperture(z, r) for z, r in ((0.1, 6e-3), (0.2, 4e-3), (0.3, 2e-3))]
    counts = ct.propagate_z_hard(states, 1.0, apertures=apertures).rejection_counts()
    names = [f"CircularAperture[{i}]" for i in range(3)]
    assert list(counts.items()) == [(names[0], 2), (names[1], 2), (names[2], 1)]
    assert ct.propagate_z_hard(states[:1], 1.0, apertures=apertures).rejection_counts() == {}


def test_losses_are_reported_by_name():
    state = source(3000)
    field = d.HarmonicForce((3e3, 3e3, 0.0))
    beamline = Beamline([
        BeamlineElement("collimator", geometry=d.CircularAperture(0.1, 6e-3)),
        BeamlineElement("quadrupole", force=field, start=0.2, stop=0.5,
                        geometry=d.Bore(0.0, 0.0, 0.2, 0.5, 8e-3)),
    ])
    result = ct.propagate_z_hard(
        state, 1.2, components=[beamline, d.PlateElectrodes(0.0, 0.0, 0.7, 0.9, 0.05, 0.01)],
        apertures=[d.CircularAperture(1.0, 5e-3)],
    )
    counts = result.rejection_counts()
    assert set(counts) == {
        "collimator", "quadrupole", "PlateElectrodes[1]", "CircularAperture[0]"
    }
    assert sum(counts.values()) == (~result.hard_survival).sum()
    assert list(counts.values()) == sorted(counts.values(), reverse=True)
    elements = result.rejection_elements()
    assert elements.count(None) == result.hard_survival.sum()
    assert all(elements.count(name) == number for name, number in counts.items())
    # The user's own objects are not changed
    assert beamline.elements[0].geometry[0].name is None
    names = [volume.name for volume in compile_components([lens(), lens(name="second")])[2]]
    assert names == ["lens", "second"]


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("propagate", [ct.propagate_z, ct.propagate_z_hard, None])
def test_plot_beamline(axis, propagate):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    options = dict(
        components=[ct.Assembly(
            [lens(), d.CircularAperture(0.15, 0.01)], ct.Alignment(pivot_z=0.5, tilt_y=0.01)
        )],
        volumes=[d.PlateElectrodes(0.0, 0.0, 1.0, 1.2, 0.05, 0.02, gap_axis="y")],
        apertures=[d.RectangularApertureFinite(1.3, 0.02, 0.03, 0.04, 0.05)],
    )
    result = None if propagate is None else propagate(source(30), 1.5, **options)
    ax = ct.plot_beamline(**options, result=result, axis=axis)
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert "field region" in labels and "wall" in labels
    assert ("transmitted" in labels) is (result is not None)
    assert ("plates in front of and behind the view" in labels) is (axis == "x")
    ax.figure.canvas.draw()
    plt.close(ax.figure)
    with pytest.raises(ValueError, match="axis"):
        ct.plot_beamline(axis="z")


def test_sizes_can_be_changed_after_construction():
    point = torch.zeros(1, 6, dtype=torch.float64)
    point[:, 2], point[:, 5] = 0.5, 200.0
    plates = d.TiltedPlateElectrodes(0.0, 0.0, 0.3, 0.7, 0.02, 0.012)
    assert plates.signed_margin(point).item() == pytest.approx(6e-3)
    plates.separation = 0.004
    assert plates.signed_margin(point).item() == pytest.approx(2e-3)
    aperture = TiltedCircularAperture(0.5, 0.01, (0.0, 0.0), ct.Alignment(pivot_z=0.5))
    aperture.radius = 0.003
    assert aperture.signed_margin(point).item() == pytest.approx(3e-3)
    aperture.center = (0.001, 0.0)
    assert aperture.signed_margin(point).item() == pytest.approx(2e-3)


@pytest.mark.parametrize("force", [d.Gravity(), d.HarmonicForce(1.0)])
def test_subclass_with_its_own_wall(force):
    """Shortcuts for a built-in shape must not replace the wall of a subclass."""

    class Constricted(d.Bore):
        def signed_margin(self, state):
            narrow = (state[:, 2] - 0.5).abs() < 0.05
            return super().signed_margin(state) - 5e-3 * narrow

    state = torch.zeros(2, 6, dtype=torch.float64)
    state[:, 5] = 184.0
    state[1, 0] = 7e-3
    for propagate in (ct.propagate_z, ct.propagate_z_hard):
        options = dict(forces=[force], steps_per_m=64)
        bore = propagate(state, 1.0, volumes=[d.Bore(0.0, 0.0, 0.2, 0.8, 0.01)], **options)
        result = propagate(state, 1.0, volumes=[Constricted(0.0, 0.0, 0.2, 0.8, 0.01)], **options)
        assert bore.hard_survival.tolist() == [True, True]
        assert result.hard_survival.tolist() == [True, False]


def test_lens_profile_without_derivatives():
    """Only the force models that use derivatives need them."""
    def lens(model):
        return ct.FittedPolynomialLens(
            3e4, ct.lens_coeffs_default, torch.ones_like, 0.2, 0.8, 0.0232, 0.02,
            ct.TlF().mass, force_model=model,
        )

    state = torch.tensor([[1e-3, 0.0, 0.0, 0.0, 0.0, 184.0]], dtype=torch.float64)
    assert ct.propagate_z(state, 1.0, components=[lens("fast")]).final_state[0, 0] < 1e-3
    for model in ("full", "full_potential"):
        with pytest.raises(ValueError, match="derivative"):
            lens(model)
