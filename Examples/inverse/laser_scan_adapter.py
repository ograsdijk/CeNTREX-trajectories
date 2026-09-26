"""Example measurement adapter for a geometric vertical laser scan.

The core simulator returns crossing states and times. This module turns a batch
of those crossings into one arrival-time trace per scan height. A particle gives
one unit contribution when it is inside the finite footprint; optional smooth
weights make the adapter usable inside a gradient-based objective.

This is example code: the simulator package does not depend on laser geometry,
PMT data, normalization, or an experiment-specific loss.
"""

from __future__ import annotations

from typing import Any

import torch


def laser_height_traces(
    crossing_states: torch.Tensor,
    crossing_times: torch.Tensor,
    scan_heights: torch.Tensor,
    time_edges: torch.Tensor,
    *,
    footprint_width_x: float | torch.Tensor,
    footprint_width_y: float | torch.Tensor,
    x_center: float | torch.Tensor = 0.0,
    survival_weight: torch.Tensor | None = None,
    smooth: bool = False,
    spatial_edge_width: float = 1e-4,
    time_edge_width: float = 1e-6,
) -> dict[str, Any]:
    """Return geometric arrival-time traces for requested vertical scan heights.

    Args:
        crossing_states: Shared ``[N,6]`` tensor or scan-specific ``[H,N,6]`` tensor,
            ordered as ``[x,y,z,vx,vy,vz]``. States are evaluated at the common plane.
        crossing_times: Shared ``[N]`` tensor or scan-specific ``[H,N]`` tensor in
            seconds, on a common source-time origin.
        scan_heights: Tensor ``[H]`` giving each footprint's vertical center in m.
        time_edges: Shared bin edges ``[B+1]`` in seconds.
        footprint_width_x/y: Full horizontal and vertical footprint widths in m.
        x_center: Horizontal center of the footprint in m; may be a fit parameter.
        survival_weight: Optional shared ``[N]`` or scan-specific ``[H,N]`` hard
            booleans or smooth weights.
        smooth: Use sigmoid spatial edges and Gaussian-CDF time bins when true.
        spatial_edge_width: Soft-edge scale in m for smooth mode.
        time_edge_width: Gaussian standard deviation in seconds for smooth mode.

    Returns:
        A dictionary containing ``traces`` shaped ``[H,B]``, ``integrated``
        shaped ``[H]``, and ``footprint_weight`` shaped ``[H,N]``. The integrated
        value is the sum over the reported time bins, so events outside the edge
        range do not contribute to it.
    """
    if crossing_states.ndim == 2 and crossing_states.shape[-1] == 6:
        particles = crossing_states.shape[0]
        heights = scan_heights.numel()
        crossing_states = crossing_states.unsqueeze(0).expand(heights, -1, -1)
    elif crossing_states.ndim == 3 and crossing_states.shape[-1] == 6:
        heights, particles = crossing_states.shape[:2]
    else:
        raise ValueError("crossing_states must have shape [N,6] or [H,N,6]")
    if crossing_times.ndim == 1 and crossing_times.shape == (particles,):
        crossing_times = crossing_times.unsqueeze(0).expand(heights, -1)
    elif crossing_times.shape != (heights, particles):
        raise ValueError("crossing_times must have shape [N] or [H,N]")
    if scan_heights.shape != (heights,):
        raise ValueError("scan_heights must have shape [H]")
    if time_edges.ndim != 1 or time_edges.numel() < 2:
        raise ValueError("time_edges must contain at least two bin edges")
    if torch.any(time_edges[1:] <= time_edges[:-1]).item():
        raise ValueError("time_edges must be strictly increasing")
    width_x = torch.as_tensor(
        footprint_width_x, device=crossing_states.device, dtype=crossing_states.dtype
    )
    width_y = torch.as_tensor(
        footprint_width_y, device=crossing_states.device, dtype=crossing_states.dtype
    )
    center_x = torch.as_tensor(
        x_center, device=crossing_states.device, dtype=crossing_states.dtype
    )
    if width_x.numel() != 1 or width_y.numel() != 1 or center_x.numel() != 1:
        raise ValueError("footprint widths and x_center must be scalar values")
    if width_x.item() <= 0 or width_y.item() <= 0:
        raise ValueError("footprint widths must be positive")
    if smooth and (spatial_edge_width <= 0 or time_edge_width <= 0):
        raise ValueError("smooth edge widths must be positive")
    if survival_weight is not None:
        if survival_weight.shape == (particles,):
            survival_weight = survival_weight.unsqueeze(0).expand(heights, -1)
        elif survival_weight.shape != (heights, particles):
            raise ValueError("survival_weight must have shape [N] or [H,N]")

    x = crossing_states[:, :, 0]
    y = crossing_states[:, :, 1]
    y_center = scan_heights[:, None]
    if smooth:
        x_margin = width_x / 2 - (x - center_x).abs()
        y_margin = width_y / 2 - (y - y_center).abs()
        footprint = torch.sigmoid(x_margin / spatial_edge_width) * torch.sigmoid(
            y_margin / spatial_edge_width
        )
    else:
        footprint = (
            ((x - center_x).abs() <= width_x / 2)
            & ((y - y_center).abs() <= width_y / 2)
        ).to(dtype=crossing_states.dtype)

    if survival_weight is not None:
        footprint = footprint * survival_weight.to(dtype=footprint.dtype)

    bins = time_edges.numel() - 1
    if smooth:
        edges = time_edges.to(device=crossing_times.device, dtype=crossing_times.dtype)
        scale = time_edge_width * (2.0**0.5)
        standardized = (edges[None, None, :] - crossing_times[:, :, None]) / scale
        cdf = 0.5 * (1.0 + torch.erf(standardized))
        probability_per_bin = cdf[:, :, 1:] - cdf[:, :, :-1]
        traces = (footprint[:, :, None] * probability_per_bin).sum(dim=1)
    else:
        edges = time_edges.to(device=crossing_times.device, dtype=crossing_times.dtype)
        index = torch.bucketize(crossing_times.contiguous(), edges, right=True) - 1
        valid = (crossing_times >= edges[0]) & (crossing_times < edges[-1])
        index = index.clamp(0, bins - 1)
        contributions = torch.where(valid, footprint, torch.zeros_like(footprint))
        traces = crossing_states.new_zeros((heights, bins)).scatter_add(
            1, index, contributions
        )

    return {
        "traces": traces,
        "integrated": traces.sum(dim=1),
        "footprint_weight": footprint,
    }
