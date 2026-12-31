from types import SimpleNamespace

import pytest
import torch

from centrex_trajectories.differentiable import (
    CircularAperture,
    HarmonicForce,
    Segment,
    propagate_z_hard,
)
from centrex_trajectories.beamline_elements import Beamline, BeamlineElement
from Examples.inverse.chunked_laser_fit import two_pass_additive_objective
from Examples.inverse.laser_scan_adapter import laser_height_traces_from_result


def test_named_beamline_element_compiles_force_and_geometry_maps():
    bore = SimpleNamespace(start=0.2, stop=0.8, signed_margin=lambda state: state[:, 0])
    element = BeamlineElement(
        "lens", HarmonicForce((1.0, 1.0, 0.0)), 0.2, 0.8,
        geometry=(bore, CircularAperture(0.9, 0.01)),
    )
    compiled = Beamline((element,)).compile()
    assert len(compiled.forces) == 1
    assert isinstance(compiled.forces[0], Segment)
    assert compiled.forces[0].start == 0.2
    assert compiled.forces[0].stop == 0.8
    assert compiled.volumes == (bore,)
    assert len(compiled.apertures) == 1
    assert compiled.rejection_element("volume", 0) == "lens"
    assert compiled.rejection_element("aperture", 0) == "lens"
    result = SimpleNamespace(
        source_particle_ids=torch.tensor([17, 17, 42]),
        hard_survival=torch.tensor([False, False, True]),
        rejection_kind=torch.tensor([2, 1, 0]),
        rejection_index=torch.tensor([0, 0, -1]),
        rejection_z=torch.tensor([0.4, 0.9, float("nan")]),
        rejection_time=torch.tensor([0.04, 0.09, float("nan")]),
        rejection_state=torch.tensor(
            [[1.0, 2.0, 0.4, 3.0, 4.0, 5.0], [6.0, 7.0, 0.9, 8.0, 9.0, 10.0], [float("nan")] * 6]
        ),
    )
    volume_record, aperture_record = compiled.rejection_records(result)
    assert (volume_record.source_index, volume_record.particle_id, volume_record.kind, volume_record.element_name) == (
        0, 17, "volume", "lens"
    )
    assert (aperture_record.source_index, aperture_record.particle_id, aperture_record.kind, aperture_record.element_name) == (
        1, 17, "aperture", "lens"
    )
    assert volume_record.z == pytest.approx(0.4)
    assert aperture_record.z == pytest.approx(0.9)
    assert volume_record.time == pytest.approx(0.04)
    assert volume_record.state == pytest.approx((1.0, 2.0, 0.4, 3.0, 4.0, 5.0))


def test_named_force_and_volume_spans_must_match_unless_explicit():
    bore = SimpleNamespace(start=0.1, stop=0.8, signed_margin=lambda state: state[:, 0])
    with pytest.raises(ValueError, match="spans differ"):
        BeamlineElement("lens", HarmonicForce((1.0, 1.0, 0.0)), 0.2, 0.8, geometry=bore)
    explicit = BeamlineElement(
        "lens",
        HarmonicForce((1.0, 1.0, 0.0)),
        0.2,
        0.8,
        geometry=bore,
        allow_span_mismatch=True,
    )
    assert Beamline((explicit,)).compile().volumes == (bore,)


def _dense_result():
    states = torch.zeros((2, 2, 6), dtype=torch.float64)
    states[:, :, 5] = 10.0
    times = torch.tensor([[0.25, 0.75], [0.25, 0.75]], dtype=torch.float64)
    return SimpleNamespace(
        sampled_states=states,
        sampled_times=times,
        sampled_z=torch.tensor([0.5, 1.0], dtype=torch.float64),
        sampled_hard_survival=torch.tensor([[True, True], [True, False]]),
        sampled_smooth_survival=torch.tensor([[0.8, 0.9], [0.7, 0.0]], dtype=torch.float64),
        hard_survival=torch.tensor([True, False]),
        smooth_survival=torch.tensor([0.7, 0.0], dtype=torch.float64),
    )


def test_result_adapter_uses_survival_at_selected_plane_and_source_weights():
    result = _dense_result()
    heights = torch.tensor([0.0], dtype=torch.float64)
    edges = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    common = dict(
        scan_heights=heights,
        time_edges=edges,
        footprint_width_x=1.0,
        footprint_width_y=1.0,
    )
    early = laser_height_traces_from_result(
        result, **common, plane_index=0, physical_survival="hard",
        particle_weight=torch.tensor([2.0, 3.0], dtype=torch.float64),
    )
    assert early["traces"].tolist() == [[2.0, 3.0]]
    final = laser_height_traces_from_result(
        result, **common, physical_survival="hard"
    )
    assert final["traces"].tolist() == [[1.0, 0.0]]
    smooth = laser_height_traces_from_result(
        result, **common, plane_index=0, physical_survival="smooth"
    )
    torch.testing.assert_close(smooth["integrated"], torch.tensor([1.7], dtype=torch.float64))
    with pytest.raises(ValueError, match="explicitly"):
        laser_height_traces_from_result(result, **common, physical_survival="none")


def test_result_adapter_maps_compact_ragged_samples_to_source_weights():
    states = torch.zeros((1, 6), dtype=torch.float64)
    states[0, 5] = 10.0
    result = SimpleNamespace(
        sampled_states=(states,),
        sampled_times=(torch.tensor([0.25], dtype=torch.float64),),
        sampled_source_indices=(torch.tensor([2]),),
        sampled_particle_ids=(torch.tensor([99]),),
        sampled_z=torch.tensor([0.5], dtype=torch.float64),
    )
    output = laser_height_traces_from_result(
        result,
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([0.0, 0.5], dtype=torch.float64),
        plane_index=0,
        physical_survival="hard",
        footprint_width_x=1.0,
        footprint_width_y=1.0,
        particle_weight=torch.tensor([2.0, 3.0, 7.0], dtype=torch.float64),
    )
    assert output["integrated"].tolist() == [7.0]


def test_hard_propagation_observation_uses_active_plane_ids():
    initial = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0, 0.0, 10.0], [1.0, 0.0, 0.0, 0.0, 0.0, 10.0]],
        dtype=torch.float64,
    )
    aperture = CircularAperture(0.5, 0.5)
    result = propagate_z_hard(
        initial,
        1.0,
        steps_per_m=4,
        particle_ids=torch.tensor([55, 55]),
        apertures=(aperture,),
        z_save=(0.5,),
    )
    assert [state.shape[0] for state in result.sampled_states] == [2, 1, 1]
    assert result.sampled_source_indices[1].tolist() == [0]
    traces = laser_height_traces_from_result(
        result,
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([0.0, 1.0], dtype=torch.float64),
        plane_index=1,
        physical_survival="hard",
        footprint_width_x=2.0,
        footprint_width_y=2.0,
        particle_weight=torch.tensor([3.0, 9.0], dtype=torch.float64),
    )
    assert traces["integrated"].tolist() == [3.0]
    assert result.hard_survival.tolist() == [True, False]
    assert result.source_particle_ids.tolist() == [55, 55]


def test_two_pass_additive_objective_matches_full_batch_gradient():
    from Examples.inverse.laser_scan_adapter import laser_height_traces

    parameter = torch.tensor(0.37, dtype=torch.float64, requires_grad=True)
    samples = torch.linspace(-1.0, 1.0, 17, dtype=torch.float64)
    target = torch.tensor([[3.0, 2.0]], dtype=torch.float64)

    def predict(batch):
        zero = torch.zeros_like(batch)
        state = torch.stack((parameter * batch, zero, zero, zero, zero, zero + 10.0), dim=1)
        times = 0.4 + 0.2 * batch
        return laser_height_traces(
            state,
            times,
            torch.tensor([0.0], dtype=torch.float64),
            torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64),
            footprint_width_x=0.8,
            footprint_width_y=1.0,
            smooth=True,
            spatial_edge_width=0.15,
            time_edge_width=0.1,
        )["traces"]

    def loss_fn(total):
        return ((total - target) ** 2).sum()

    full = predict(samples)
    full_loss = loss_fn(full)
    (full_gradient,) = torch.autograd.grad(full_loss, parameter)

    chunked = two_pass_additive_objective(
        tuple(samples.split(4)), predict, loss_fn, (parameter,)
    )
    torch.testing.assert_close(chunked.prediction, full.detach())
    torch.testing.assert_close(chunked.loss, full_loss.detach())
    torch.testing.assert_close(chunked.gradients[0], full_gradient)
