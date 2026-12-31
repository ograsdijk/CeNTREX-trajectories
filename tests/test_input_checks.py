"""Elements in the wrong place, undefined numbers and planes in single precision."""

import math

import pytest
import torch

from centrex_trajectories import propagate_z, propagate_z_hard
from centrex_trajectories.assembly import Alignment, TiltedAperture, TiltedCircularAperture
from centrex_trajectories.beamline_elements import Beamline, BeamlineElement
from centrex_trajectories.differentiable import (
    Bore,
    CircularAperture,
    ConstantAcceleration,
    HarmonicForce,
    LensFrameSegment,
    PlateElectrodes,
    RectangularAperture,
    RectangularApertureFinite,
    Segment,
    StarkQuadrupole,
    TiltedBore,
)

NAN = float("nan")
PROPAGATORS = (propagate_z, propagate_z_hard)


def _source(count=2000, z=0.0, dtype=torch.float64):
    generator = torch.Generator().manual_seed(4)
    state = torch.zeros(count, 6, dtype=dtype)
    state[:, :2] = torch.randn(count, 2, generator=generator, dtype=dtype) * 3e-3
    state[:, 2] = z
    state[:, 3:5] = torch.randn(count, 2, generator=generator, dtype=dtype) * 2
    state[:, 5] = 184
    return state


def _tilted_apertures():
    alignment = Alignment(0.5, tilt_x=0.6, tilt_y=-0.2)
    return (
        TiltedCircularAperture(0.5, 0.004, (0.0, 0.0), alignment),
        TiltedAperture(RectangularAperture(0.5, 0.006, 0.008), alignment),
    )


@pytest.mark.parametrize("number", (0, 1))
@pytest.mark.parametrize("force", (None, HarmonicForce((1e5, 1e5, 0.0))))
@pytest.mark.parametrize("propagate", PROPAGATORS)
def test_tilted_aperture_in_a_beamline_element_equals_a_direct_one(propagate, force, number):
    aperture = _tilted_apertures()[number]
    span = {} if force is None else {"force": force, "start": 0.4, "stop": 0.6}
    element = BeamlineElement("screen", geometry=aperture, **span)
    compiled = Beamline([element]).compile()
    assert compiled.apertures == (aperture,) and compiled.volumes == ()
    forces = () if force is None else (Segment(0.4, 0.6, force),)

    direct = propagate(_source(), 1.0, forces=forces, apertures=(aperture,))
    in_element = propagate(_source(), 1.0, components=(element,))

    assert 0 < int(direct.hard_survival.sum()) < 2000
    assert torch.equal(in_element.hard_survival, direct.hard_survival)
    if propagate is propagate_z:
        assert torch.equal(in_element.smooth_survival, direct.smooth_survival)


def _named_beamline():
    return Beamline([
        BeamlineElement("hole", geometry=CircularAperture(0.5, 0.003)),
        BeamlineElement("pipe", geometry=Bore(0.0, 0.0, 0.6, 0.8, 0.0025)),
        BeamlineElement("screen", geometry=CircularAperture(0.9, 0.002)),
    ])


@pytest.mark.parametrize("in_components", (True, False))
def test_rejection_records_name_elements_outside_the_beamline(in_components):
    beamline = _named_beamline()
    compiled = beamline.compile()
    aperture, bore = CircularAperture(0.3, 0.0035), Bore(0.0, 0.0, 0.1, 0.2, 0.004)
    if in_components:
        # The other elements come first and shift the indices of the beamline
        elements = {"apertures": (aperture,), "volumes": (bore,), "components": (beamline,)}
        others = {"CircularAperture[0]", "Bore[0]"}
    else:
        elements = {
            "apertures": compiled.apertures + (aperture,), "volumes": compiled.volumes + (bore,)
        }
        others = {"CircularAperture[2]", "Bore[1]"}
    result = propagate_z_hard(_source(), 1.0, **elements)
    records = compiled.rejection_records(result)

    assert len(records) == int((~result.hard_survival).sum())
    planes = {"hole": (0.5, 0.5), "pipe": (0.6, 0.8), "screen": (0.9, 0.9)}
    planes.update(zip(sorted(others), ((0.1, 0.2), (0.3, 0.3))))
    assert {record.element_name for record in records} == set(planes)
    for record in records:
        low, high = planes[record.element_name]
        assert low - 1e-9 <= record.z <= high + 1e-9


def test_rejection_records_keep_the_element_name_of_named_geometry():
    beamline = Beamline([
        BeamlineElement("lens", geometry=(CircularAperture(0.5, 0.003, name="entrance"),))
    ])
    result = propagate_z_hard(
        _source(), 1.0, apertures=(CircularAperture(0.3, 0.004),), components=(beamline,)
    )
    names = {record.element_name for record in beamline.compile().rejection_records(result)}
    assert names == {"CircularAperture[0]", "lens"}


def test_rejection_records_refuse_the_result_of_another_beamline():
    result = propagate_z_hard(_source(), 1.0, volumes=(Bore(0.0, 0.0, 0.1, 0.2, 0.004),))
    with pytest.raises(ValueError, match="does not contain"):
        _named_beamline().compile().rejection_records(result)


@pytest.mark.filterwarnings("ignore:.*counted as lost")
def test_rejection_records_include_stopped_particles():
    compiled = Beamline([
        BeamlineElement("brake", ConstantAcceleration((0.0, 0.0, -1e5)), 0.2, 0.6)
    ]).compile()
    result = propagate_z_hard(_source(3), 1.0, forces=compiled.forces)
    records = compiled.rejection_records(result)
    assert [(record.kind, record.element_name) for record in records] == [
        ("diverged", "diverged")
    ] * 3


@pytest.mark.parametrize("propagate", PROPAGATORS)
def test_elements_in_the_wrong_argument_raise_a_clear_error(propagate):
    for aperture in (CircularAperture(0.5, 0.01), *_tilted_apertures()):
        with pytest.raises(TypeError, match="not a volume; pass it in apertures"):
            propagate(_source(2), 1.0, volumes=(aperture,))
    with pytest.raises(TypeError, match="Bore is not an aperture; pass it in volumes"):
        propagate(_source(2), 1.0, apertures=(Bore(0.0, 0.0, 0.1, 0.2, 0.01),))
    with pytest.raises(TypeError, match="no start and stop"):
        propagate(_source(2), 1.0, volumes=(object(),))


@pytest.mark.parametrize("create", (
    lambda: Bore(0.0, 0.0, 0.1, 0.2, NAN),
    lambda: Bore(0.0, 0.0, 0.1, NAN, 0.01),
    lambda: TiltedBore(0.0, 0.0, 0.1, 0.2, torch.tensor(NAN)),
    lambda: PlateElectrodes(0.0, 0.0, 0.1, 0.2, NAN, 0.01),
    lambda: PlateElectrodes(0.0, 0.0, 0.1, 0.2, 0.01, NAN),
    lambda: RectangularApertureFinite(0.5, NAN, 0.01, 0.02, 0.02),
    lambda: RectangularApertureFinite(0.5, 0.01, 0.01, 0.02, NAN),
    lambda: StarkQuadrupole(1e4, 0.02, NAN),
))
def test_constructors_refuse_nan_sizes(create):
    with pytest.raises(ValueError):
        create()


def _changed(volume, **values):
    for name, value in values.items():
        setattr(volume, name, value)
    return volume


@pytest.mark.parametrize("propagate", PROPAGATORS)
@pytest.mark.parametrize("name, elements", (
    ("x of Bore", {"volumes": (Bore(NAN, 0.0, 0.1, 0.2, 0.01),)}),
    # A fit can change a size after the element was made
    ("radius of Bore", {
        "volumes": (_changed(Bore(0.0, 0.0, 0.1, 0.2, 0.01), radius=torch.tensor(NAN)),)
    }),
    ("tilt of TiltedBore", {"volumes": (TiltedBore(0.0, 0.0, 0.1, 0.2, 0.01, tilt=NAN),)}),
    ("center of CircularAperture", {"apertures": (CircularAperture(0.5, 0.01, (0.0, NAN)),)}),
    ("z of CircularAperture", {"apertures": (CircularAperture(NAN, 0.01),)}),
    ("tilt_x of TiltedCircularAperture", {
        "apertures": (TiltedCircularAperture(0.5, 0.01, (0.0, 0.0), Alignment(tilt_x=NAN)),)
    }),
    ("tilt of TiltedBore", {"forces": (LensFrameSegment(
        HarmonicForce(1.0), TiltedBore(0.0, 0.0, 0.1, 0.2, 0.01, tilt=NAN)),)}),
))
def test_propagators_refuse_nan_geometry(propagate, name, elements):
    with pytest.raises(ValueError, match=f"{name} is NaN"):
        propagate(_source(2), 1.0, **elements)


@pytest.mark.parametrize("propagate", PROPAGATORS)
def test_infinite_sizes_stay_allowed(propagate):
    result = propagate(
        _source(10), 1.0, apertures=(CircularAperture(0.5, math.inf),),
        volumes=(Bore(0.0, 0.0, 0.1, 0.2, math.inf),),
    )
    assert bool(result.hard_survival.all())


@pytest.mark.parametrize("propagate", PROPAGATORS)
def test_nonfinite_end_plane_and_state_are_refused(propagate):
    for z_stop in (NAN, math.inf):
        with pytest.raises(ValueError, match="z_stop must be finite"):
            propagate(_source(2), z_stop)
    state = _source(3)
    state[1, 0] = NAN
    with pytest.raises(ValueError, match="initial_state must be finite"):
        propagate(state, 1.0)


@pytest.mark.parametrize("propagate", PROPAGATORS)
def test_elements_can_touch_both_end_planes_in_single_precision(propagate):
    for hundredths in range(1, 100):
        start, stop = hundredths / 100, hundredths / 100 + 0.37
        result = propagate(
            _source(4, start, torch.float32), stop,
            forces=(Segment(start, stop, HarmonicForce((1.0, 1.0, 0.0))),),
            apertures=(CircularAperture(start, 0.1), CircularAperture(stop, 0.1)),
            volumes=(Bore(0.0, 0.0, start, stop, 0.1),), z_save=(start, stop), steps_per_m=8,
        )
        assert bool(result.hard_survival.all())
        assert len(result.integration_report.intervals) == 1


@pytest.mark.parametrize("stop", (0.1, 0.3, 0.7))
def test_single_precision_end_planes_reject_like_double_precision(stop):
    def survivors(dtype):
        return propagate_z_hard(
            _source().to(dtype), stop, apertures=(CircularAperture(stop, 0.004),),
            volumes=(Bore(0.0, 0.0, 0.0, stop, 0.0042),),
        ).hard_survival

    assert int((survivors(torch.float32) != survivors(torch.float64)).sum()) <= 1
