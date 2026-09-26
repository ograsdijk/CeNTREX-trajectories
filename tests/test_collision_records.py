from types import SimpleNamespace

import pytest
import torch

from centrex_trajectories.beamline_elements import Beamline, BeamlineElement
from centrex_trajectories.differentiable import CircularAperture


def test_named_collision_records_keep_source_order_with_duplicate_particle_ids():
    compiled = Beamline(
        (
            BeamlineElement("entrance", geometry=CircularAperture(0.2, 0.5)),
            BeamlineElement("exit", geometry=CircularAperture(0.8, 0.5)),
        )
    ).compile()
    result = SimpleNamespace(
        source_particle_ids=torch.tensor([7, 7, 42, 7]),
        hard_survival=torch.tensor([False, True, False, False]),
        rejection_kind=torch.tensor([1, 0, 1, 1], dtype=torch.int8),
        rejection_index=torch.tensor([1, -1, 0, 0]),
        rejection_z=torch.tensor([0.8, float("nan"), 0.2, 0.2], dtype=torch.float64),
        rejection_time=torch.tensor([0.08, float("nan"), 0.02, 0.02], dtype=torch.float64),
        rejection_state=torch.tensor(
            [
                [1.0, 2.0, 0.8, 3.0, 4.0, 5.0],
                [float("nan")] * 6,
                [6.0, 7.0, 0.2, 8.0, 9.0, 10.0],
                [11.0, 12.0, 0.2, 13.0, 14.0, 15.0],
            ],
            dtype=torch.float64,
        ),
    )

    records = compiled.rejection_records(result)

    assert [record.source_index for record in records] == [0, 2, 3]
    assert [record.particle_id for record in records] == [7, 42, 7]
    assert [record.element_name for record in records] == ["exit", "entrance", "entrance"]
    assert [record.z for record in records] == pytest.approx([0.8, 0.2, 0.2])
    assert [record.time for record in records] == pytest.approx([0.08, 0.02, 0.02])
    assert records[0].state == pytest.approx((1.0, 2.0, 0.8, 3.0, 4.0, 5.0))
    assert records[1].state == pytest.approx((6.0, 7.0, 0.2, 8.0, 9.0, 10.0))
    assert records[2].state == pytest.approx((11.0, 12.0, 0.2, 13.0, 14.0, 15.0))


def test_named_collision_records_require_complete_hard_collision_metadata():
    compiled = Beamline((BeamlineElement("exit", geometry=CircularAperture(0.8, 0.5)),)).compile()
    incomplete = SimpleNamespace(
        source_particle_ids=torch.tensor([1]),
        hard_survival=torch.tensor([False]),
        rejection_kind=torch.tensor([1]),
        rejection_index=torch.tensor([0]),
        rejection_z=torch.tensor([0.8]),
    )
    with pytest.raises(TypeError, match="hard rejection metadata"):
        compiled.rejection_records(incomplete)
