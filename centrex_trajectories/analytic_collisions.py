"""Exact constant-acceleration collision events for supported finite geometry.

The public helper is :func:`first_hit_constant_acceleration`. It operates on
batched SI states ``[x, y, z, vx, vy, vz]`` and returns a boolean hit mask and
the earliest relative event time. It is designed for use alongside exact
ballistic propagation; callers can evaluate the returned state with
``r(t)=r0+v0*t+0.5*a*t**2`` and ``v(t)=v0+a*t``.

Root selection is discrete, while the selected time is refined with one
Newton correction so gradients flow through the continuous event state away
from event switches and tangencies. Geometry other than ``SUPPORTED_VOLUMES``
should continue to use the caller's
custom collision fallback.
"""

from __future__ import annotations

from copy import copy
from types import SimpleNamespace
from typing import Any

from .volume_geometry import (
    Bore,
    PlateElectrodes,
    TiltedBore,
    TiltedPlateElectrodes,
    rotate_to_local,
)

__all__ = [
    "first_hit_constant_acceleration",
    "minimum_margin_constant_acceleration",
    "constant_acceleration_state",
    "SUPPORTED_VOLUMES",
]

SUPPORTED_VOLUMES = (Bore, TiltedBore, PlateElectrodes, TiltedPlateElectrodes)


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Analytic collision events require PyTorch.") from exc
    return torch


def _p(value: Any, like: Any):
    torch = _torch()
    if isinstance(value, torch.Tensor):
        return value.to(device=like.device, dtype=like.dtype)
    return torch.as_tensor(value, device=like.device, dtype=like.dtype)


def constant_acceleration_state(state0: Any, acceleration: Any, tau: Any):
    """Evaluate a batched state at relative times ``tau`` under constant a."""
    torch = _torch()
    a = _acceleration(acceleration, state0)
    t = _p(tau, state0).reshape(-1, 1)
    r = state0[:, :3] + state0[:, 3:] * t + 0.5 * a * t.square()
    v = state0[:, 3:] + a * t
    return torch.cat((r, v), dim=1)


def _acceleration(acceleration: Any, state: Any):
    a = _p(acceleration, state)
    if a.ndim == 1:
        if a.shape[0] != 3:
            raise ValueError("acceleration must have shape [3] or [N, 3]")
        a = a.expand(state.shape[0], 3)
    if a.shape != (state.shape[0], 3):
        raise ValueError("acceleration must have shape [3] or [N, 3]")
    return a


def _local_problem(volume: Any, state: Any, acceleration: Any):
    """Express a supported volume as an untilted bore or x-gap plate pair."""
    torch = _torch()
    if isinstance(volume, (TiltedBore, TiltedPlateElectrodes)):
        acceleration = rotate_to_local(acceleration, volume.tilt, volume.tilt_y)
        state = volume.lens_frame_state(state)
        if isinstance(volume, TiltedBore):
            volume = SimpleNamespace(
                x=0.0, y=0.0, start=volume.start, stop=volume.stop, radius=volume.radius
            )
            return "bore", volume, state, acceleration
        volume = volume.local_plates
    if isinstance(volume, Bore):
        return "bore", volume, state, acceleration
    if not isinstance(volume, PlateElectrodes):
        names = ", ".join(kind.__name__ for kind in SUPPORTED_VOLUMES)
        raise TypeError(f"volume must be one of {names}")
    if volume.gap_axis == "y":
        volume = copy(volume)
        volume.x, volume.y, volume.gap_axis = volume.y, volume.x, "x"
        state = torch.cat(
            (state[:, 1:2], state[:, :1], state[:, 2:3],
             state[:, 4:5], state[:, 3:4], state[:, 5:6]), dim=1
        )
        acceleration = acceleration[:, [1, 0, 2]]
    return "plate", volume, state, acceleration


def _quadratic_roots(c0: Any, c1: Any, c2: Any):
    """Return both real roots of c0+c1*t+c2*t², NaN for absent roots."""
    torch = _torch()
    is_quad = c2.abs() > torch.finfo(c2.dtype).tiny
    disc = c1.square() - 4 * c2 * c0
    # A placeholder keeps the gradient of the square root finite without roots
    positive = disc > 0
    sqrt_disc = torch.where(positive, torch.where(positive, disc, 1.0).sqrt(), 0.0)
    # Adding terms of equal sign avoids the cancellation of the textbook formula
    # at small c2, which can shift a crossing off its own plane.
    half_sum = -0.5 * (c1 + torch.where(c1 < 0, -sqrt_disc, sqrt_disc))
    qroot1 = half_sum / torch.where(is_quad, c2, torch.ones_like(c2))
    nonzero = half_sum != 0
    qroot2 = torch.where(nonzero, c0 / torch.where(nonzero, half_sum, 1.0), 0.0)
    is_linear = (~is_quad) & (c1.abs() > torch.finfo(c1.dtype).tiny)
    safe_b = torch.where(is_linear, c1, torch.ones_like(c1))
    lroot = -c0 / safe_b
    nan = torch.full_like(c0, float("nan"))
    r1 = torch.where(is_quad & (disc >= 0), qroot1, torch.where(is_linear, lroot, nan))
    r2 = torch.where(is_quad & (disc >= 0), qroot2, nan)
    return torch.stack((r1, r2), dim=1)


def _in_window(roots: Any, dt: Any):
    torch = _torch()
    duration = dt[:, None]
    tol = 64 * torch.finfo(roots.dtype).eps * torch.maximum(
        torch.full_like(duration, torch.finfo(duration.dtype).tiny), duration.abs()
    )
    valid = torch.isfinite(roots) & (roots >= -tol) & (roots <= duration + tol)
    return torch.where(valid, roots.clamp_min(0).minimum(duration), torch.full_like(roots, float("nan")))


def _validate_nonnegative_duration(duration: Any):
    """Check interval lengths without synchronizing a CUDA hot path."""
    torch = _torch()
    condition = torch.all(duration >= 0)
    assert_async = getattr(torch, "_assert_async", None)
    if assert_async is not None:
        assert_async(condition, "dt must be nonnegative")
    elif bool((~condition).detach().cpu()):  # pragma: no cover - older torch fallback
        raise ValueError("dt must be nonnegative")


def _cubic_roots_window(c0: Any, c1: Any, c2: Any, c3: Any, dt: Any):
    """Find all real roots of a cubic in [0,dt] by monotone bracketing."""
    torch = _torch()
    n, dtype, device = c0.shape[0], c0.dtype, c0.device
    # Roots of the quadratic derivative partition a cubic into monotone spans.
    cuts_inner = _in_window(_quadratic_roots(c1, 2 * c2, 3 * c3), dt)
    cuts = torch.cat((torch.zeros((n, 1), device=device, dtype=dtype), cuts_inner, dt[:, None]), dim=1)
    cuts = torch.sort(torch.nan_to_num(cuts, nan=float("inf")), dim=1).values
    cuts = torch.where(torch.isfinite(cuts), cuts, dt[:, None])

    # Bracket selection is discrete. Keep its iterations out of autograd, then
    # restore the root's implicit parameter derivative with a Newton correction.
    with torch.no_grad():
        dc0, dc1, dc2, dc3, ddt = c0.detach(), c1.detach(), c2.detach(), c3.detach(), dt.detach()
        dcuts_inner = _in_window(_quadratic_roots(dc1, 2 * dc2, 3 * dc3), ddt)
        dcuts = torch.cat((torch.zeros((n, 1), device=device, dtype=dtype), dcuts_inner, ddt[:, None]), dim=1)
        dcuts = torch.sort(torch.nan_to_num(dcuts, nan=float("inf")), dim=1).values
        dcuts = torch.where(torch.isfinite(dcuts), dcuts, ddt[:, None])

        def search_poly(t):
            return ((dc3[:, None] * t + dc2[:, None]) * t + dc1[:, None]) * t + dc0[:, None]

        left, right = dcuts[:, :-1], dcuts[:, 1:]
        fl, fr = search_poly(left), search_poly(right)
        scale = dc0.abs() + dc1.abs() * ddt + dc2.abs() * ddt.square() + dc3.abs() * ddt.pow(3)
        scale = torch.clamp_min(scale, torch.finfo(dtype).tiny)
        tol = 128 * torch.finfo(dtype).eps * scale[:, None]
        lzero, rzero = fl.abs() <= tol, fr.abs() <= tol
        bracket = ((fl < 0) & (fr > 0)) | ((fl > 0) & (fr < 0))
        lo, hi, flo = left.clone(), right.clone(), fl.clone()
        for _ in range(48):
            mid = (lo + hi) / 2
            fm = search_poly(mid)
            same = (flo < 0) == (fm < 0)
            lo = torch.where(bracket & same, mid, lo)
            flo = torch.where(bracket & same, fm, flo)
            hi = torch.where(bracket & ~same, mid, hi)
        root = torch.where(lzero, left, torch.where(rzero, right, (lo + hi) / 2))
        root = torch.where(bracket | lzero | rzero, root, torch.full_like(root, float("nan")))
    def poly(t):
        return ((c3[:, None] * t + c2[:, None]) * t + c1[:, None]) * t + c0[:, None]

    root = root.detach()
    safe_root = torch.where(torch.isfinite(root), root, torch.zeros_like(root))
    f = poly(safe_root)
    df = (3 * c3[:, None] * safe_root + 2 * c2[:, None]) * safe_root + c1[:, None]
    root = torch.where(torch.isfinite(root), safe_root - f / torch.where(df.abs() > torch.finfo(dtype).tiny, df, torch.ones_like(df)), root)
    # The first and last cut are the requested endpoints; the interval roots
    # include duplicates at shared critical points, which are harmless.
    return _in_window(root, dt)


def _coordinate_bounds(position: Any, velocity: Any, acceleration: Any, dt: Any):
    """Exact coordinate min/max for batched parabolic motion on [0,dt]."""
    torch = _torch()
    end = position + velocity * dt + 0.5 * acceleration * dt.square()
    safe_a = torch.where(acceleration.abs() > torch.finfo(position.dtype).tiny, acceleration, torch.ones_like(acceleration))
    vertex_t = -velocity / safe_a
    vertex = position + velocity * vertex_t + 0.5 * acceleration * vertex_t.square()
    has_vertex = (acceleration.abs() > torch.finfo(position.dtype).tiny) & (vertex_t > 0) & (vertex_t < dt)
    low = torch.minimum(position, end)
    high = torch.maximum(position, end)
    low = torch.where(has_vertex, torch.minimum(low, vertex), low)
    high = torch.where(has_vertex, torch.maximum(high, vertex), high)
    return low, high


def _bore_candidates(volume: Bore, state: Any, dt: Any, a: Any):
    """Use conservative broad-phase bounds, then solve only uncertain rows."""
    torch = _torch()
    cx, cy = _p(volume.x, state), _p(volume.y, state)
    z0, z1, radius = _p(volume.start, state), _p(volume.stop, state), _p(volume.radius, state)
    xlo, xhi = _coordinate_bounds(state[:, 0] - cx, state[:, 3], a[:, 0], dt)
    ylo, yhi = _coordinate_bounds(state[:, 1] - cy, state[:, 4], a[:, 1], dt)
    zlo, zhi = _coordinate_bounds(state[:, 2], state[:, 5], a[:, 2], dt)
    xmax = torch.maximum(xlo.abs(), xhi.abs())
    ymax = torch.maximum(ylo.abs(), yhi.abs())
    entirely_clear = xmax.square() + ymax.square() < radius.square()
    axially_disjoint = (zhi < z0) | (zlo > z1)
    uncertain = ~(entirely_clear | axially_disjoint)
    indices = torch.nonzero(uncertain, as_tuple=False).flatten()
    if indices.numel() == 0:
        return torch.full((state.shape[0], 1), float("nan"), device=state.device, dtype=state.dtype)
    # Quartic bracketing creates several temporary [batch, interval] tensors.
    # Chunk broad-phase survivors to keep peak CUDA memory bounded for million
    # particle simulations, including runs where almost every row is uncertain.
    chunks = []
    chunk_size = 65_536
    for offset in range(0, indices.numel(), chunk_size):
        local_indices = indices[offset : offset + chunk_size]
        local = _bore_candidates_exact(
            volume,
            state.index_select(0, local_indices),
            dt.index_select(0, local_indices),
            a.index_select(0, local_indices),
        )
        chunks.append((local_indices, local))
    local_width = chunks[0][1].shape[1]
    full = torch.full((state.shape[0], local_width), float("nan"), device=state.device, dtype=state.dtype)
    return full.index_copy(0, torch.cat([item[0] for item in chunks]), torch.cat([item[1] for item in chunks]))


def _bore_candidates_exact(volume: Bore, state: Any, dt: Any, a: Any):
    """Return up to four radial roots plus z-endpoint entry candidates."""
    torch = _torch()
    dtype, device = state.dtype, state.device
    cx, cy = _p(volume.x, state), _p(volume.y, state)
    z0, z1, radius = _p(volume.start, state), _p(volume.stop, state), _p(volume.radius, state)
    r0 = state[:, :2] - torch.stack((cx, cy))
    v0, at = state[:, 3:5], a[:, :2]
    c0 = r0.square().sum(1) - radius.square()
    c1 = 2 * (r0 * v0).sum(1)
    c2 = v0.square().sum(1) + (r0 * at).sum(1)
    c3 = (v0 * at).sum(1)
    c4 = 0.25 * at.square().sum(1)

    # The quartic is monotone between roots of its cubic derivative. Those
    # critical points split the interval into at most four root brackets.
    d0, d1, d2, d3 = c1, 2 * c2, 3 * c3, 4 * c4
    critical = _cubic_roots_window(d0, d1, d2, d3, dt)
    boundaries = torch.cat((torch.zeros((state.shape[0], 1), device=device, dtype=dtype), critical, dt[:, None]), dim=1)
    boundaries = torch.sort(torch.nan_to_num(boundaries, nan=float("inf")), dim=1).values
    # Infinite placeholders sort last; replace them with duration so each row
    # has ordered, harmless zero-width trailing intervals.
    boundaries = torch.where(torch.isfinite(boundaries), boundaries, dt[:, None])

    with torch.no_grad():
        dc0, dc1, dc2, dc3, dc4, ddt = (
            c0.detach(), c1.detach(), c2.detach(), c3.detach(), c4.detach(), dt.detach()
        )
        dboundaries = boundaries.detach()

        def search_poly(t):
            return ((((dc4[:, None] * t + dc3[:, None]) * t + dc2[:, None]) * t + dc1[:, None]) * t + dc0[:, None])

        left, right = dboundaries[:, :-1], dboundaries[:, 1:]
        fl, fr = search_poly(left), search_poly(right)
        value_scale = dc0.abs() + dc1.abs() * ddt + dc2.abs() * ddt.square() + dc3.abs() * ddt.pow(3) + dc4.abs() * ddt.pow(4)
        value_scale = torch.clamp_min(value_scale, torch.finfo(dtype).tiny)
        zero_tol = 128 * torch.finfo(dtype).eps * value_scale[:, None]
        left_zero, right_zero = fl.abs() <= zero_tol, fr.abs() <= zero_tol
        bracket = ((fl < 0) & (fr > 0)) | ((fl > 0) & (fr < 0))
        valid_interval = bracket | left_zero | right_zero
        lo, hi = left.clone(), right.clone()
        flo = fl.clone()
        for _ in range(52):
            mid = (lo + hi) / 2
            fm = search_poly(mid)
            same = (flo < 0) == (fm < 0)
            lo = torch.where(bracket & same, mid, lo)
            flo = torch.where(bracket & same, fm, flo)
            hi = torch.where(bracket & ~same, mid, hi)
        bisected = (lo + hi) / 2
        roots = torch.where(left_zero, left, torch.where(right_zero, right, bisected))
        roots = torch.where(valid_interval, roots, torch.full_like(roots, float("nan")))
        roots = _in_window(roots, ddt)

    def poly(t):
        return ((((c4[:, None] * t + c3[:, None]) * t + c2[:, None]) * t + c1[:, None]) * t + c0[:, None])

    roots = roots.detach()
    safe_roots = torch.where(torch.isfinite(roots), roots, torch.zeros_like(roots))
    q = poly(safe_roots)
    dq = ((4 * c4[:, None] * safe_roots + 3 * c3[:, None]) * safe_roots + 2 * c2[:, None]) * safe_roots + c1[:, None]
    safe_dq = torch.where(dq.abs() > torch.finfo(dtype).tiny, dq, torch.ones_like(dq))
    roots = torch.where(torch.isfinite(roots), safe_roots - q / safe_dq, roots)
    roots = _in_window(roots, dt)
    # A particle placed exactly on the cylindrical wall and moving inward is
    # entering the clear region, so the t=0 root is not a collision. Outward
    # starts and tangencies remain contacts.
    time_tol = 64 * torch.finfo(dtype).eps * torch.maximum(
        torch.full_like(dt, torch.finfo(dtype).tiny), dt.abs()
    )
    b1, b2 = c1 * dt, c2 * dt.square()
    b3, b4 = c3 * dt.pow(3), c4 * dt.pow(4)
    directional_scale = (b1.abs() + b2.abs() + b3.abs() + b4.abs()).clamp_min(torch.finfo(dtype).tiny)
    direction_tol = 128 * torch.finfo(dtype).eps * directional_scale
    first_order_inward = b1 < -direction_tol
    first_order_zero = b1.abs() <= direction_tol
    second_order_inward = b2 < -direction_tol
    second_order_zero = b2.abs() <= direction_tol
    third_order_inward = b3 < -direction_tol
    leaves_clearance = first_order_inward | (
        first_order_zero & (second_order_inward | (second_order_zero & third_order_inward))
    )
    roots = torch.where((roots <= time_tol[:, None]) & leaves_clearance[:, None], torch.full_like(roots, float("nan")), roots)
    zroots = torch.cat((_in_window(_quadratic_roots(state[:, 2] - z0, state[:, 5], 0.5 * a[:, 2]), dt),
                        _in_window(_quadratic_roots(state[:, 2] - z1, state[:, 5], 0.5 * a[:, 2]), dt)), dim=1)
    all_candidates = torch.cat((roots, zroots), dim=1)
    # A side-wall root must be inside the axial span. An axial endpoint is a
    # hit only when the particle reaches that open end already outside radius.
    candidate_valid = torch.isfinite(all_candidates)
    safe_candidates = torch.where(candidate_valid, all_candidates, torch.zeros_like(all_candidates))
    candidate_state = state[:, None, :3] + state[:, None, 3:] * safe_candidates[:, :, None] + 0.5 * a[:, None, :] * safe_candidates[:, :, None].square()
    radial2 = (candidate_state[:, :, :2] - torch.stack((cx, cy))[None, None, :]).square().sum(2)
    z = candidate_state[:, :, 2]
    is_radial = torch.arange(all_candidates.shape[1], device=device)[None, :] < roots.shape[1]
    active = (z >= z0) & (z <= z1)
    at_end = ~is_radial & (radial2 >= radius.square() - zero_tol[:, :1])
    valid = candidate_valid & ((is_radial & active) | at_end)

    # Initial overlap, including a trajectory starting outside the clear bore.
    initial_active = (state[:, 2] >= z0) & (state[:, 2] <= z1)
    initial_on_or_outside = (c0 > zero_tol[:, 0]) | (
        (c0 >= -zero_tol[:, 0]) & ~leaves_clearance
    )
    initial_bad = initial_active & initial_on_or_outside
    valid = torch.cat((initial_bad[:, None], valid), dim=1)
    candidates = torch.cat((torch.zeros((state.shape[0], 1), device=device, dtype=dtype), all_candidates), dim=1)
    return torch.where(valid, candidates, torch.full_like(candidates, float("nan")))


def _bore_minimum_margin(volume: Bore, state: Any, dt: Any, a: Any):
    """Exact minimum radial clearance over the part of a step in the bore."""
    if state.shape[0] <= 65_536:
        return _bore_minimum_margin_exact(volume, state, dt, a)
    torch = _torch()
    pieces = []
    for offset in range(0, state.shape[0], 65_536):
        stop = min(offset + 65_536, state.shape[0])
        pieces.append(
            _bore_minimum_margin_exact(
                volume,
                state[offset:stop],
                dt[offset:stop],
                a[offset:stop],
            )
        )
    return torch.cat(pieces)


def _bore_minimum_margin_fast(volume: Bore, state: Any, dt: Any, a: Any):
    """Use a conservative rectangular bound for trajectories safely in-bore."""
    torch = _torch()
    cx, cy = _p(volume.x, state), _p(volume.y, state)
    z0, z1, radius = _p(volume.start, state), _p(volume.stop, state), _p(volume.radius, state)
    xlo, xhi = _coordinate_bounds(state[:, 0] - cx, state[:, 3], a[:, 0], dt)
    ylo, yhi = _coordinate_bounds(state[:, 1] - cy, state[:, 4], a[:, 1], dt)
    zlo, zhi = _coordinate_bounds(state[:, 2], state[:, 5], a[:, 2], dt)
    xmax, ymax = torch.maximum(xlo.abs(), xhi.abs()), torch.maximum(ylo.abs(), yhi.abs())
    lower_bound = radius - torch.sqrt(xmax.square() + ymax.square())
    disjoint = (zhi < z0) | (zlo > z1)
    safely_clear = (lower_bound > 0) & ~disjoint
    needs_exact = ~safely_clear & ~disjoint
    # The bound is deliberately conservative because independent x/y extrema
    # may occur at different times. Only rows near or beyond the wall need the
    # more expensive exact coupled radial extrema calculation.
    result = torch.where(disjoint, torch.full_like(dt, 1.0e6), lower_bound)
    indices = torch.nonzero(needs_exact, as_tuple=False).flatten()
    if indices.numel() == 0:
        return result
    exact = _bore_minimum_margin(
        volume,
        state.index_select(0, indices),
        dt.index_select(0, indices),
        a.index_select(0, indices),
    )
    return result.index_copy(0, indices, exact)


def _bore_minimum_margin_exact(
    volume: Bore, state: Any, dt: Any, a: Any, *, _filter_stationary: bool = True
):
    """Unchunked exact minimum radial clearance implementation."""
    torch = _torch()
    cx, cy = _p(volume.x, state), _p(volume.y, state)
    z0, z1, radius = _p(volume.start, state), _p(volume.stop, state), _p(volume.radius, state)
    r0, v0, at = state[:, :2] - torch.stack((cx, cy)), state[:, 3:5], a[:, :2]
    if _filter_stationary and state.shape[0]:
        stationary = (v0 == 0).all(dim=1) & (at == 0).all(dim=1)
        if bool(stationary.any().item()):
            zlo, zhi = _coordinate_bounds(state[:, 2], state[:, 5], a[:, 2], dt)
            overlaps_span = (zhi >= z0) & (zlo <= z1)
            static_margin = radius - torch.linalg.vector_norm(r0, dim=1)
            result = torch.where(
                overlaps_span,
                static_margin,
                torch.full_like(static_margin, 1.0e6),
            )
            result = torch.where(stationary, result, torch.zeros_like(result))
            moving = torch.nonzero(~stationary, as_tuple=False).flatten()
            if moving.numel() == 0:
                return result
            moving_result = _bore_minimum_margin_exact(
                volume,
                state.index_select(0, moving),
                dt.index_select(0, moving),
                a.index_select(0, moving),
                _filter_stationary=False,
            )
            return result.index_copy(0, moving, moving_result)
    c1 = 2 * (r0 * v0).sum(1)
    c2 = v0.square().sum(1) + (r0 * at).sum(1)
    c3 = (v0 * at).sum(1)
    c4 = 0.25 * at.square().sum(1)
    critical = _cubic_roots_window(c1, 2 * c2, 3 * c3, 4 * c4, dt)
    z_roots = torch.cat((
        _in_window(_quadratic_roots(state[:, 2] - z0, state[:, 5], 0.5 * a[:, 2]), dt),
        _in_window(_quadratic_roots(state[:, 2] - z1, state[:, 5], 0.5 * a[:, 2]), dt),
    ), dim=1)
    times = torch.cat((torch.zeros_like(dt[:, None]), dt[:, None], critical, z_roots), dim=1)
    r = state[:, None, :2] - torch.stack((cx, cy))[None, None, :]
    transverse_v = state[:, None, 3:5]
    transverse_a = a[:, None, :2]
    safe_times = torch.where(torch.isfinite(times), times, torch.zeros_like(times))
    t = safe_times[:, :, None]
    xy = r + transverse_v * t + 0.5 * transverse_a * t.square()
    z = state[:, None, 2] + state[:, None, 5] * safe_times + 0.5 * a[:, None, 2] * safe_times.square()
    # The boundary crossings lie on the span by construction. Rounding of z can
    # put them just outside, which would drop a hit at the end of the bore.
    on_boundary = torch.zeros_like(times, dtype=torch.bool)
    on_boundary[:, -z_roots.shape[1]:] = True
    active = torch.isfinite(times) & (on_boundary | ((z >= z0) & (z <= z1)))
    radial2 = xy.square().sum(2)
    max_radial2 = torch.where(active, radial2, torch.full_like(radial2, float("-inf"))).amax(dim=1)
    has_active = active.any(dim=1)
    margin = radius - torch.sqrt(torch.clamp_min(max_radial2, 0))
    return torch.where(has_active, margin, torch.full_like(margin, 1.0e6))


def _plate_boundary_times(volume: PlateElectrodes, state: Any, dt: Any, a: Any):
    """Return all roots of the six planes bounding the finite footprint."""
    torch = _torch()
    x0, y0, z0 = state[:, 0], state[:, 1], state[:, 2]
    vx, vy, vz = state[:, 3], state[:, 4], state[:, 5]
    ax, ay, az = a[:, 0], a[:, 1], a[:, 2]
    cx, cy = _p(volume.x, state), _p(volume.y, state)
    start, stop = _p(volume.start, state), _p(volume.stop, state)
    hy, hx = _p(volume.width, state) / 2, _p(volume.separation, state) / 2
    # Each of the six planes can be the first boundary through which the
    # trajectory enters the union of the two semi-infinite-x solids.
    roots = torch.cat((
        _quadratic_roots(x0 - (cx + hx), vx, 0.5 * ax),
        _quadratic_roots(x0 - (cx - hx), vx, 0.5 * ax),
        _quadratic_roots(y0 - (cy - hy), vy, 0.5 * ay),
        _quadratic_roots(y0 - (cy + hy), vy, 0.5 * ay),
        _quadratic_roots(z0 - start, vz, 0.5 * az),
        _quadratic_roots(z0 - stop, vz, 0.5 * az),
    ), dim=1)
    return _in_window(roots, dt)


def _plate_candidates(volume: PlateElectrodes, state: Any, dt: Any, a: Any):
    """Enumerate boundary-plane crossings and retain points in plate solids."""
    torch = _torch()
    x0, y0, z0 = state[:, 0], state[:, 1], state[:, 2]
    cx, cy = _p(volume.x, state), _p(volume.y, state)
    start, stop = _p(volume.start, state), _p(volume.stop, state)
    hy, hx = _p(volume.width, state) / 2, _p(volume.separation, state) / 2
    roots = _plate_boundary_times(volume, state, dt, a)
    # Keep candidates on the closed solid boundary. The closed test counts
    # tangencies and corner contacts as collisions.
    safe_roots = torch.where(torch.isfinite(roots), roots, torch.zeros_like(roots))
    r = (state[:, None, :3] + state[:, None, 3:] * safe_roots[:, :, None]
         + 0.5 * a[:, None, :] * safe_roots[:, :, None].square())
    # A root found from x(t)=face can evaluate a few ulps to the clear side of
    # that face. Use coordinate-scaled roundoff tolerances when checking the
    # other solid conditions, rather than dropping a real first contact.
    eps = torch.finfo(state.dtype).eps
    travel = state[:, 3:].abs() * dt[:, None] + 0.5 * a.abs() * dt[:, None].square()
    scale_x = state[:, 0].abs() + cx.abs() + hx.abs() + travel[:, 0]
    scale_y = state[:, 1].abs() + cy.abs() + hy.abs() + travel[:, 1]
    scale_z = state[:, 2].abs() + start.abs() + stop.abs() + travel[:, 2]
    tol_x, tol_y, tol_z = (64 * eps * scale for scale in (scale_x, scale_y, scale_z))
    inside_footprint = (
        ((r[:, :, 1] - cy).abs() <= hy + tol_y[:, None])
        & (r[:, :, 2] >= start - tol_z[:, None])
        & (r[:, :, 2] <= stop + tol_z[:, None])
    )
    material = ((r[:, :, 0] >= cx + hx - tol_x[:, None])
                | (r[:, :, 0] <= cx - hx + tol_x[:, None]))
    valid = torch.isfinite(roots) & inside_footprint & material
    initial_inside = ((y0 - cy).abs() <= hy) & (z0 >= start) & (z0 <= stop) & ((x0 >= cx + hx) | (x0 <= cx - hx))
    candidates = torch.cat((torch.zeros((state.shape[0], 1), device=state.device, dtype=state.dtype), roots), dim=1)
    valid = torch.cat((initial_inside[:, None], valid), dim=1)
    return torch.where(valid, candidates, torch.full_like(candidates, float("nan")))


def _plate_minimum_margin(volume: PlateElectrodes, state: Any, dt: Any, a: Any, samples: int):
    """Adaptive margin samples at plane crossings and between crossings."""
    torch = _torch()
    chunk_size = 16_384
    result = []
    fractions = torch.linspace(0, 1, samples, device=state.device, dtype=state.dtype)
    for offset in range(0, state.shape[0], chunk_size):
        stop = min(offset + chunk_size, state.shape[0])
        chunk, duration, acceleration = state[offset:stop], dt[offset:stop], a[offset:stop]
        roots = _plate_boundary_times(volume, chunk, duration, acceleration)
        boundaries = torch.cat((torch.zeros_like(duration[:, None]), duration[:, None], roots), dim=1)
        boundaries = torch.sort(torch.nan_to_num(boundaries, nan=float("inf")), dim=1).values
        boundaries = torch.where(torch.isfinite(boundaries), boundaries, duration[:, None])
        midpoints = 0.5 * (boundaries[:, :-1] + boundaries[:, 1:])
        uniform = duration[:, None] * fractions[None, :]
        times = torch.cat((boundaries, midpoints, uniform), dim=1)
        count = times.shape[1]
        flat_times = times.reshape(-1)
        flat_state = chunk[:, None, :].expand(-1, count, -1).reshape(-1, 6)
        flat_acceleration = acceleration[:, None, :].expand(-1, count, -1).reshape(-1, 3)
        trajectory = constant_acceleration_state(flat_state, flat_acceleration, flat_times)
        margins = volume.signed_margin(trajectory).reshape(chunk.shape[0], count)
        result.append(margins.amin(dim=1))
    return torch.cat(result)


def first_hit_constant_acceleration(
    volume: Any,
    state0: Any,
    time0: Any,
    dt: Any,
    acceleration: Any,
):
    """Find each particle's earliest contact with a supported volume.

    Args:
        volume: One of ``SUPPORTED_VOLUMES``: a bore or plate pair, tilted or not.
        state0: Tensor ``[N, 6]`` in ``[x,y,z,vx,vy,vz]`` order.
        time0: Per-particle absolute start time ``[N]``; accepted to align with
            propagation APIs. Geometry is static, so only relative time enters
            the calculation.
        dt: Maximum forward interval, scalar or per-particle ``[N]``.
        acceleration: Constant acceleration ``[3]`` or ``[N,3]``.

    Returns:
        ``(hit, tau)`` with bool ``hit[N]`` and relative event time ``tau[N]``.
        ``tau`` is NaN for particles with no hit. Event selection is
        nondifferentiable at competing roots; away from those switches, the
        selected time and state retain autograd gradients.
    """
    torch = _torch()
    if getattr(state0, "ndim", None) != 2 or state0.shape[1] != 6:
        raise ValueError("state0 must have shape [N, 6]")
    a = _acceleration(acceleration, state0)
    duration = _p(dt, state0)
    if duration.ndim == 0:
        duration = duration.expand(state0.shape[0])
    if duration.shape != (state0.shape[0],):
        raise ValueError("dt must be a scalar or have shape [N]")
    _validate_nonnegative_duration(duration)
    # Validate/broadcast time0 even though static geometry makes it irrelevant.
    initial_time = _p(time0, state0)
    if initial_time.ndim == 0:
        initial_time = initial_time.expand(state0.shape[0])
    if initial_time.shape != (state0.shape[0],):
        raise ValueError("time0 must be a scalar or have shape [N]")
    kind, local, local_state, local_a = _local_problem(volume, state0, a)
    find = _bore_candidates if kind == "bore" else _plate_candidates
    candidates = find(local, local_state, duration, local_a)
    hit = torch.isfinite(candidates).any(dim=1)
    tau = torch.where(hit, torch.nan_to_num(candidates, nan=float("inf")).amin(dim=1), torch.full_like(duration, float("nan")))
    return hit, tau


def minimum_margin_constant_acceleration(
    volume: Any,
    state0: Any,
    dt: Any,
    acceleration: Any,
    *,
    plate_samples: int = 17,
    fast_bore: bool = False,
):
    """Return the minimum geometry margin along a ballistic step.

    Bore and tilted-bore margins are exact by default: the maximum transverse
    distance is evaluated at both interval endpoints, all roots of its cubic
    derivative, and every finite-span boundary crossing. ``fast_bore=True`` returns a
    conservative rectangular bound for trajectories whose full x/y bounds
    remain inside the bore, and computes exact extrema only for other rows.
    Plate margins use samples at every face/footprint crossing, every interval
    midpoint, and the requested uniform samples (including both endpoints).
    Exact hard plate contact is provided by :func:`first_hit_constant_acceleration`.
    """
    if getattr(state0, "ndim", None) != 2 or state0.shape[1] != 6:
        raise ValueError("state0 must have shape [N, 6]")
    a = _acceleration(acceleration, state0)
    duration = _p(dt, state0)
    if duration.ndim == 0:
        duration = duration.expand(state0.shape[0])
    if duration.shape != (state0.shape[0],):
        raise ValueError("dt must be a scalar or have shape [N]")
    _validate_nonnegative_duration(duration)
    kind, local, local_state, local_a = _local_problem(volume, state0, a)
    if kind == "bore":
        margin = _bore_minimum_margin_fast if fast_bore else _bore_minimum_margin
        return margin(local, local_state, duration, local_a)
    if isinstance(plate_samples, bool) or not isinstance(plate_samples, int) or plate_samples < 2:
        raise ValueError("plate_samples must be an integer of at least 2")
    return _plate_minimum_margin(local, local_state, duration, local_a, plate_samples)
