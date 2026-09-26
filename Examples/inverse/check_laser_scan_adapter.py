"""Small executable smoke check for hard bins and smooth geometry gradients."""

from __future__ import annotations

import torch

from laser_scan_adapter import laser_height_traces


def main() -> None:
    # Shared crossing samples are broadcast over heights. The exact internal
    # edge t=1 belongs to the second bin, while t=2 is outside [0,2).
    states = torch.zeros((3, 6), dtype=torch.float64)
    states[:, 0] = torch.tensor([0.0, 0.0009, 0.0012], dtype=torch.float64)
    times = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)
    heights = torch.tensor([0.0, 0.001], dtype=torch.float64)
    edges = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)
    hard = laser_height_traces(
        states,
        times,
        heights,
        edges,
        footprint_width_x=0.002,
        footprint_width_y=0.002,
    )
    expected = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
    torch.testing.assert_close(hard["traces"], expected)
    survival = torch.tensor([True, False, True])
    with_shared_survival = laser_height_traces(
        states,
        times,
        heights,
        edges,
        footprint_width_x=0.002,
        footprint_width_y=0.002,
        survival_weight=survival,
    )
    masked_expected = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    torch.testing.assert_close(with_shared_survival["traces"], masked_expected)

    # Smooth traces stay connected to the caller's beam center and width.
    center_x = torch.nn.Parameter(torch.tensor(0.00035, dtype=torch.float64))
    width_x = torch.nn.Parameter(torch.tensor(0.0018, dtype=torch.float64))
    smooth = laser_height_traces(
        states,
        times,
        heights[:1],
        edges,
        footprint_width_x=width_x,
        footprint_width_y=0.002,
        x_center=center_x,
        smooth=True,
        spatial_edge_width=0.0002,
        time_edge_width=0.1,
    )
    smooth["integrated"].sum().backward()
    assert center_x.grad is not None and torch.isfinite(center_x.grad)
    assert width_x.grad is not None and torch.isfinite(width_x.grad)
    assert center_x.grad.abs() > 0
    assert width_x.grad.abs() > 0
    print("laser scan adapter bin-edge and geometry-gradient checks passed")


if __name__ == "__main__":
    main()
