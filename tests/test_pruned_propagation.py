import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")

from centrex_trajectories.differentiable import (  # noqa: E402
    Aperture,
    CircularAperture,
    Gravity,
    propagate_z,
    propagate_z_hard,
)
from centrex_trajectories.volume_geometry import Bore, PlateElectrodes  # noqa: E402


class CountingForce:
    def __init__(self):
        self.batch_sizes = []

    def acceleration(self, time, state):
        self.batch_sizes.append(state.shape[0])
        return torch.zeros_like(state[:, 3:6])


def beam(x_values, *, device="cpu"):
    x = torch.tensor(x_values, dtype=torch.float64, device=device)
    state = torch.zeros((len(x_values), 6), dtype=torch.float64, device=device)
    state[:, 0] = x
    state[:, 5] = 10.0
    return state


def test_hard_pruning_compacts_at_aperture_and_matches_dense_survivors():
    initial = beam([0.0, 0.2, 0.8, 1.2])
    ids = torch.tensor([91, 7, 400, 7])
    hard_force, dense_force = CountingForce(), CountingForce()
    kwargs = dict(
        steps_per_m=12,
        apertures=(CircularAperture(0.2, 0.5),),
        z_save=(0.1, 0.2, 0.7),
    )
    pruned = propagate_z_hard(initial, 1.0, particle_ids=ids, forces=(hard_force,), **kwargs)
    dense = propagate_z(initial, 1.0, particle_ids=ids, forces=(dense_force,), **kwargs)

    assert pruned.hard_survival.tolist() == [True, True, False, False]
    assert pruned.particle_ids.tolist() == [91, 7]
    assert pruned.final_source_indices.tolist() == [0, 1]
    assert torch.equal(pruned.final_state, dense.final_state[:2])
    assert torch.equal(pruned.final_time, dense.final_time[:2])
    assert max(hard_force.batch_sizes) == 4
    assert min(hard_force.batch_sizes) == 2
    assert set(dense_force.batch_sizes) == {4}
    assert pruned.sampled_z.tolist() == pytest.approx([0.0, 0.1, 0.2, 0.7, 1.0])
    assert [len(sample) for sample in pruned.sampled_states] == [4, 4, 2, 2, 2]
    assert pruned.sampled_source_indices[2].tolist() == [0, 1]


def test_hard_result_reports_first_collision_for_aperture_and_volumes():
    initial = beam([0.0, 0.7, 1.2, 0.3])
    initial[3, 1] = 0.2  # outside the finite plate width, but outside aperture
    # Particle 2 is outside the bore at its entrance; particle 1 hits the
    # downstream plates; particle 3 is rejected by the thin aperture.
    result = propagate_z_hard(
        initial,
        1.0,
        steps_per_m=8,
        particle_ids=torch.tensor([50, 12, 88, 103]),
        volumes=(Bore(0.0, 0.0, 0.2, 0.6, 1.0), PlateElectrodes(0.0, 0.0, 0.6, 0.9, 0.2, 0.5)),
        apertures=(CircularAperture(0.9, 0.2),),
    )
    assert result.hard_survival.tolist() == [True, False, False, False]
    assert result.rejection_kind.tolist() == [0, 2, 2, 1]
    assert result.rejection_index.tolist() == [-1, 1, 0, 0]
    assert result.rejection_z[2].item() == pytest.approx(0.2)
    assert result.rejection_z[3].item() == pytest.approx(0.9)


def test_all_rejected_returns_empty_survivor_tensors_and_later_samples():
    initial = beam([1.0, 2.0])
    force = CountingForce()
    result = propagate_z_hard(
        initial,
        1.0,
        steps_per_m=8,
        forces=(force,),
        apertures=(CircularAperture(0.0, 0.1),),
        z_save=(0.5,),
    )
    assert result.final_state.shape == (0, 6)
    assert result.final_time.shape == (0,)
    assert result.particle_ids.shape == (0,)
    assert result.hard_survival.tolist() == [False, False]
    assert force.batch_sizes == []
    assert [len(sample) for sample in result.sampled_states] == [0, 0, 0]


def test_dense_sample_survival_is_cumulative_at_each_plane():
    initial = beam([0.0, 1.0])
    result = propagate_z(
        initial,
        1.0,
        steps_per_m=8,
        apertures=(CircularAperture(0.7, 0.5),),
        z_save=(0.3,),
    )
    assert result.sampled_z.tolist() == pytest.approx([0.0, 0.3, 1.0])
    assert result.sampled_hard_survival.tolist() == [[True, True], [True, True], [True, False]]
    assert result.sampled_smooth_survival[1, 1] > result.sampled_smooth_survival[-1, 1]
    path = propagate_z(initial, 1.0, steps_per_m=4, record_path=True)
    assert path.sampled_hard_survival.shape == path.sampled_states.shape[:2]
    assert path.sampled_smooth_survival.shape == path.sampled_states.shape[:2]


def test_record_path_configured_plane_uses_post_aperture_state_and_mask():
    initial = beam([0.0, 1.0])
    result = propagate_z(
        initial,
        1.0,
        steps_per_m=8,
        apertures=(CircularAperture(0.7, 0.5),),
        z_save=(0.3,),
        record_path=True,
    )
    at_save = torch.nonzero(torch.isclose(result.sampled_z, torch.tensor(0.3, dtype=torch.float64))).flatten()
    at_aperture = torch.nonzero(torch.isclose(result.sampled_z, torch.tensor(0.7, dtype=torch.float64))).flatten()
    assert at_save.numel() == at_aperture.numel() == 1
    assert torch.equal(result.sampled_states[at_aperture.item(), :, 2], torch.full((2,), 0.7, dtype=torch.float64))
    assert result.sampled_hard_survival[at_save.item()].tolist() == [True, True]
    assert result.sampled_hard_survival[at_aperture.item()].tolist() == [True, False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_hard_pruning_runs_on_cuda_with_custom_ids():
    initial = beam([0.0, 1.0], device="cuda")
    result = propagate_z_hard(
        initial,
        0.5,
        apertures=(CircularAperture(0.2, 0.25),),
        particle_ids=torch.tensor([1001, 3007], device="cuda"),
    )
    assert result.final_state.is_cuda
    assert result.hard_survival.tolist() == [True, False]
    assert result.particle_ids.tolist() == [1001]
    assert result.final_source_indices.tolist() == [0]
