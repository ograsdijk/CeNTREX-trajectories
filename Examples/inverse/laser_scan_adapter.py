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
    particle_weight: torch.Tensor | None = None,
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
        particle_weight: Optional statistical weight for each source sample,
            shaped ``[N]`` or ``[H,N]``. Keep this separate from physical
            survival: it can correct importance sampling or source subsampling.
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
    def broadcast_weight(value: torch.Tensor | None, name: str):
        if value is None:
            return None
        if value.shape == (particles,):
            return value.unsqueeze(0).expand(heights, -1)
        if value.shape == (heights, particles):
            return value
        raise ValueError(f"{name} must have shape [N] or [H,N]")

    survival_weight = broadcast_weight(survival_weight, "survival_weight")
    particle_weight = broadcast_weight(particle_weight, "particle_weight")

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
    if particle_weight is not None:
        footprint = footprint * particle_weight.to(
            device=footprint.device, dtype=footprint.dtype
        )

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


def laser_height_traces_from_result(
    result: Any,
    scan_heights: torch.Tensor,
    time_edges: torch.Tensor,
    *,
    plane_index: int = -1,
    physical_survival: str,
    footprint_width_x: float | torch.Tensor,
    footprint_width_y: float | torch.Tensor,
    x_center: float | torch.Tensor = 0.0,
    particle_weight: torch.Tensor | None = None,
    smooth: bool = False,
    spatial_edge_width: float = 1e-4,
    time_edge_width: float = 1e-6,
) -> dict[str, Any]:
    """Build laser traces from a propagation result at one sampled plane.

    ``physical_survival`` is mandatory so a caller must choose whether to use
    hard physical rejection or the differentiable cumulative soft weight.
    The selected weight is taken at ``plane_index``; final survival is never
    applied to an earlier crossing. Hard-pruned result rows are already the
    active population at that plane and retain their source-row mapping.
    """
    if physical_survival not in {"hard", "smooth"}:
        raise ValueError("physical_survival must be explicitly set to 'hard' or 'smooth'")

    states_all = result.sampled_states
    times_all = result.sampled_times
    if isinstance(states_all, (tuple, list)):
        count = len(states_all)
        idx = plane_index if plane_index >= 0 else count + plane_index
        if idx < 0 or idx >= count:
            raise IndexError("plane_index is outside the sampled planes")
        if physical_survival == "smooth":
            raise ValueError("hard-pruned results do not contain smooth survival weights")
        states, times = states_all[idx], times_all[idx]
        source_indices = result.sampled_source_indices[idx]
        # Hard-pruned ragged samples contain only particles active after checks
        # at this plane, so no final mask should be applied again.
        survival = None
    else:
        if states_all.ndim != 3 or times_all.ndim != 2:
            raise ValueError("result sampled states/times must be dense [K,N,6] and [K,N]")
        count = states_all.shape[0]
        idx = plane_index if plane_index >= 0 else count + plane_index
        if idx < 0 or idx >= count:
            raise IndexError("plane_index is outside the sampled planes")
        states, times = states_all[idx], times_all[idx]
        source_indices = torch.arange(states.shape[0], device=states.device)
        stage_field = (
            "sampled_hard_survival"
            if physical_survival == "hard"
            else "sampled_smooth_survival"
        )
        if hasattr(result, stage_field):
            survival = getattr(result, stage_field)[idx]
        elif idx == count - 1:
            survival = (
                result.hard_survival
                if physical_survival == "hard"
                else result.smooth_survival
            )
        else:
            raise ValueError(
                f"result has no {stage_field}; cumulative final survival cannot be used at an earlier plane"
            )

    selected_particle_weight = particle_weight
    if particle_weight is not None:
        if particle_weight.ndim != 1:
            raise ValueError("particle_weight must have shape [N_source]")
        source_weight_indices = source_indices.to(device=particle_weight.device)
        if source_weight_indices.numel() and int(source_weight_indices.max().item()) >= particle_weight.shape[0]:
            raise ValueError("particle_weight does not cover all result source indices")
        selected_particle_weight = particle_weight[source_weight_indices]

    return laser_height_traces(
        states,
        times,
        scan_heights,
        time_edges,
        footprint_width_x=footprint_width_x,
        footprint_width_y=footprint_width_y,
        x_center=x_center,
        survival_weight=survival,
        particle_weight=selected_particle_weight,
        smooth=smooth,
        spatial_edge_width=spatial_edge_width,
        time_edge_width=time_edge_width,
    )
