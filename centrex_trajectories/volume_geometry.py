"""Tensor-native margins for finite-length beamline collision geometry.

The classes in this module are optional PyTorch helpers. Importing this module
does not import PyTorch; the dependency is loaded only when ``signed_margin``
is evaluated.

Margins are in metres and follow the aperture convention used by the
differentiable backend: positive means clear, zero is on a collision boundary,
and negative means inside a collision region. Geometry values may be
scalars or tensors, including tensors requiring gradients.
"""

from __future__ import annotations

import numbers
from functools import lru_cache
from typing import Any

__all__ = ["Bore", "TiltedBore", "PlateElectrodes", "TiltedPlateElectrodes"]


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "Volume geometry margins require PyTorch. Install torch separately."
        ) from exc
    return torch


def _parameter(value: Any, state: Any):
    """Convert constants to the state's device/dtype without severing autograd."""
    torch = _torch()
    if isinstance(value, torch.Tensor):
        if value.dtype == state.dtype and value.device == state.device:
            return value
        return value.to(device=state.device, dtype=state.dtype)
    if isinstance(value, numbers.Real):
        return _constant(float(value), state.device, state.dtype)
    return torch.as_tensor(value, device=state.device, dtype=state.dtype)


@lru_cache(maxsize=4096)
def _constant(value: float, device: Any, dtype: Any):
    """A shared scalar tensor. Creating one costs a transfer on a GPU."""
    torch = _torch()
    with torch.inference_mode(False):
        return torch.tensor(value, device=device, dtype=dtype)


def _is_plain_zero(value: Any) -> bool:
    """True only for an ordinary number, so tensor angles keep their gradient."""
    return isinstance(value, numbers.Real) and value == 0


def rotate_to_local(vector: Any, tilt_x: Any, tilt_y: Any = 0.0):
    """Rotate lab vectors ``[N, 3]`` into a frame tilted about x and y.

    The local-to-lab rotation is ``Ry(-tilt_y) @ Rx(-tilt_x)``. A positive
    ``tilt_x`` moves the downstream end of the local axis towards ``+y``; a
    positive ``tilt_y`` moves it towards ``-x``.
    """
    torch = _torch()
    x, y, z = vector.unbind(dim=1)
    if not _is_plain_zero(tilt_y):
        angle = _parameter(tilt_y, vector)
        c, s = torch.cos(angle), torch.sin(angle)
        x, z = c * x + s * z, c * z - s * x
    if not _is_plain_zero(tilt_x):
        angle = _parameter(tilt_x, vector)
        c, s = torch.cos(angle), torch.sin(angle)
        y, z = c * y - s * z, s * y + c * z
    return torch.stack((x, y, z), dim=1)


def rotate_to_lab(vector: Any, tilt_x: Any, tilt_y: Any = 0.0):
    """Inverse of :func:`rotate_to_local`."""
    torch = _torch()
    x, y, z = vector.unbind(dim=1)
    if not _is_plain_zero(tilt_x):
        angle = _parameter(tilt_x, vector)
        c, s = torch.cos(angle), torch.sin(angle)
        y, z = c * y + s * z, c * z - s * y
    if not _is_plain_zero(tilt_y):
        angle = _parameter(tilt_y, vector)
        c, s = torch.cos(angle), torch.sin(angle)
        x, z = c * x - s * z, s * x + c * z
    return torch.stack((x, y, z), dim=1)


class _FiniteGeometry:
    """Shared state validation for finite geometry models."""

    @staticmethod
    def _check_scalar_parameters(**parameters: Any) -> None:
        """Reject vector-valued geometry while permitting scalar tensors."""
        for name, value in parameters.items():
            if isinstance(value, numbers.Real):
                continue
            torch = _torch()
            if isinstance(value, torch.Tensor):
                if value.ndim != 0:
                    raise ValueError(f"geometry parameter {name!r} must be scalar")
            else:
                raise TypeError(f"geometry parameter {name!r} must be a scalar or tensor")

    @staticmethod
    def _initial_scalar_value(value: Any) -> float:
        """Read a scalar for constructor validation only, never margin evaluation."""
        if isinstance(value, numbers.Real):
            return float(value)
        torch = _torch()
        if isinstance(value, torch.Tensor):
            return float(value.detach().cpu())
        return float(value)

    @staticmethod
    def _check_state(state: Any) -> None:
        if getattr(state, "ndim", None) != 2 or state.shape[1] != 6:
            raise ValueError("state must have shape [N, 6] in [x,y,z,vx,vy,vz] order")


class Bore(_FiniteGeometry):
    """Open-ended cylindrical bore with a finite active z span.

    ``x`` and ``y`` are the bore centre [m], ``start``/``stop`` are its axial
    endpoints [m], and ``radius`` is its clear radius [m]. Inside the span,
    the margin is ``radius - hypot(x_particle-x, y_particle-y)``. Outside the
    span, the point is clear. This models the cylindrical side wall; the axial
    endpoints are not caps.

    Inputs can be ordinary scalars or PyTorch scalar tensors. Tensor geometry
    stays connected to autograd while evaluating the margin.
    """

    def __init__(
        self, x: Any, y: Any, start: Any, stop: Any, radius: Any, *, name: str | None = None
    ):
        self._check_scalar_parameters(x=x, y=y, start=start, stop=stop, radius=radius)
        if not self._initial_scalar_value(stop) > self._initial_scalar_value(start):
            raise ValueError("stop must be greater than start")
        if not self._initial_scalar_value(radius) > 0:
            raise ValueError("radius must be positive")
        self.x, self.y = x, y
        self.start, self.stop, self.radius = start, stop, radius
        self.name = name

    def convex_clear_regions(self, state: Any):
        """Membership ``[regions, N]`` in convex regions that contain no wall."""
        torch = _torch()
        dx = state[:, 0] - _parameter(self.x, state)
        dy = state[:, 1] - _parameter(self.y, state)
        z = state[:, 2]
        return torch.stack((
            dx.square() + dy.square() < _parameter(self.radius, state).square(),
            z < _parameter(self.start, state),
            z > _parameter(self.stop, state),
        ))

    def signed_margin(self, state: Any):
        """Return [N] radial clearances in metres, positive for bore passage."""
        self._check_state(state)
        torch = _torch()
        cx, cy = _parameter(self.x, state), _parameter(self.y, state)
        start, stop = _parameter(self.start, state), _parameter(self.stop, state)
        radius = _parameter(self.radius, state)
        radial_distance = torch.linalg.vector_norm(
            torch.stack((state[:, 0] - cx, state[:, 1] - cy), dim=1), dim=1
        )
        radial_margin = radius - radial_distance
        active = (state[:, 2] >= start) & (state[:, 2] <= stop)
        # A finite positive sentinel means no bore wall is present beyond the
        # axial span. Root integration evaluates only active geometry spans.
        clear_outside = torch.full_like(radial_margin, 1.0e6)
        return torch.where(active, radial_margin, clear_outside)


class _TiltedGeometry(_FiniteGeometry):
    """Frame shared by finite geometry tilted about ``(x, y, pivot_z)``."""

    @property
    def unbounded_z(self) -> bool:
        """Whether a point far off axis can be level with the volume at any z."""
        return not (_is_plain_zero(self.tilt) and _is_plain_zero(self.tilt_y))

    def lens_frame_state(self, state: Any):
        """Return a copy of ``state`` with positions and velocities in lens frame."""
        self._check_state(state)
        torch = _torch()
        origin = torch.stack(
            [_parameter(value, state) for value in (self.x, self.y, self.pivot_z)]
        )
        return torch.cat(
            (
                rotate_to_local(state[:, :3] - origin, self.tilt, self.tilt_y),
                rotate_to_local(state[:, 3:6], self.tilt, self.tilt_y),
            ),
            dim=1,
        )

    def edge_plane_distances(self, state: Any):
        """Distances ``[N]`` to the end planes, positive on the inner side."""
        z = self.lens_frame_state(state)[:, 2]
        return z - _parameter(self.start, state), _parameter(self.stop, state) - z

    def _lab_z_bounds(self, extent_x: Any, extent_y: Any, *parameters: Any):
        torch = _torch()
        candidates = (self.start, self.stop, self.tilt, self.tilt_y, self.pivot_z) + parameters
        reference = next(
            (value for value in candidates if isinstance(value, torch.Tensor)),
            torch.zeros((), dtype=torch.float64),
        )
        start, stop, tilt_x, tilt_y, pivot, ex, ey = (
            _parameter(value, reference)
            for value in (
                self.start, self.stop, self.tilt, self.tilt_y, self.pivot_z, extent_x, extent_y
            )
        )
        axial = torch.cos(tilt_x) * torch.cos(tilt_y)
        z_start, z_stop = axial * start, axial * stop
        extent = torch.sin(tilt_x).abs() * ey + torch.sin(tilt_y).abs() * ex
        return (
            pivot + torch.minimum(z_start, z_stop) - extent,
            pivot + torch.maximum(z_start, z_stop) + extent,
        )


class TiltedBore(_TiltedGeometry):
    """Finite-span cylindrical bore tilted about the global x and y axes.

    ``x``/``y`` are the transverse center in the lab frame at ``pivot_z``. For
    ``tilt_y=0`` the bore axis uses the lens-frame transform

    ``y' = cos(tilt) * (y-y0) - sin(tilt) * (z-pivot_z)``

    ``z' = sin(tilt) * (y-y0) + cos(tilt) * (z-pivot_z)``.

    ``tilt_y`` adds a rotation about lab y with the convention of
    :class:`~centrex_trajectories.assembly.Alignment`.

    ``start`` and ``stop`` are bounds in this lens-frame ``z'`` coordinate,
    measured in metres from the plane ``z=pivot_z``. As with :class:`Bore`,
    these bounds delimit where the cylindrical side wall is active; the ends
    are open, and points outside the axial span are clear. The lens-frame
    radial margin is ``radius - hypot(x', y')``.

    Geometry parameters may be scalar tensors and remain differentiable.
    """

    def __init__(
        self,
        x: Any,
        y: Any,
        start: Any,
        stop: Any,
        radius: Any,
        *,
        tilt: Any = 0.0,
        tilt_y: Any = 0.0,
        pivot_z: Any = 0.0,
        name: str | None = None,
    ):
        self._check_scalar_parameters(
            x=x,
            y=y,
            start=start,
            stop=stop,
            radius=radius,
            tilt=tilt,
            tilt_y=tilt_y,
            pivot_z=pivot_z,
        )
        if not self._initial_scalar_value(stop) > self._initial_scalar_value(start):
            raise ValueError("stop must be greater than start")
        if not self._initial_scalar_value(radius) > 0:
            raise ValueError("radius must be positive")
        self.x, self.y = x, y
        self.start, self.stop, self.radius = start, stop, radius
        self.tilt, self.tilt_y, self.pivot_z = tilt, tilt_y, pivot_z
        self.name = name

    def convex_clear_regions(self, state: Any):
        """Membership ``[regions, N]`` in convex regions that contain no wall."""
        torch = _torch()
        local = self.lens_frame_state(state)
        return torch.stack((
            local[:, :2].square().sum(dim=1) < _parameter(self.radius, state).square(),
            local[:, 2] < _parameter(self.start, state),
            local[:, 2] > _parameter(self.stop, state),
        ))

    def signed_margin(self, state: Any):
        """Return [N] radial clearances in the finite lens-frame span."""
        torch = _torch()
        lens_state = self.lens_frame_state(state)
        start, stop = _parameter(self.start, state), _parameter(self.stop, state)
        radius = _parameter(self.radius, state)
        radial_distance = torch.linalg.vector_norm(lens_state[:, :2], dim=1)
        radial_margin = radius - radial_distance
        active = (lens_state[:, 2] >= start) & (lens_state[:, 2] <= stop)
        clear_outside = torch.full_like(radial_margin, 1.0e6)
        return torch.where(active, radial_margin, clear_outside)

    def lab_z_bounds(self):
        """Return the conservative global-z extent of the tilted bore [m].

        The returned scalar tensors keep geometry gradients when any defining
        parameter is a tensor.
        """
        return self._lab_z_bounds(self.radius, self.radius, self.radius)


class PlateElectrodes(_FiniteGeometry):
    """Pair of plate electrodes with a finite footprint along the beam.

    ``x``/``y`` locate the pair [m], ``start`` and ``stop`` bound the plate
    length along z [m], ``separation`` is the clear gap [m] and ``width`` the
    finite plate width across the gap [m]. ``gap_axis="x"`` (default) places
    the plates left and right of the beam, ``gap_axis="y"`` above and below it.
    The model treats the plates as extending without a specified outer boundary
    along the gap axis.

    The returned margin is a signed-distance function [m] to the union of the
    two plate solids (positive outside both plates, negative inside either).
    It equals ``separation/2 - abs(x_particle-x)`` inside the clear gap when
    y and z lie within the plate footprint (x and y swap for
    ``gap_axis="y"``). Plate thickness is not represented.
    """

    def __init__(
        self,
        x: Any,
        y: Any,
        start: Any,
        stop: Any,
        width: Any,
        separation: Any,
        *,
        gap_axis: str = "x",
        name: str | None = None,
    ):
        self._check_scalar_parameters(
            x=x, y=y, start=start, stop=stop, width=width, separation=separation
        )
        if gap_axis not in ("x", "y"):
            raise ValueError("gap_axis must be 'x' or 'y'")
        if not self._initial_scalar_value(stop) > self._initial_scalar_value(start):
            raise ValueError("stop must be greater than start")
        if not self._initial_scalar_value(width) > 0:
            raise ValueError("width must be positive")
        if not self._initial_scalar_value(separation) > 0:
            raise ValueError("separation must be positive")
        self.x, self.y = x, y
        self.start, self.stop = start, stop
        self.width, self.separation = width, separation
        self.gap_axis = gap_axis
        self.name = name

    def _plate_coordinates(self, state: Any):
        """Positions along the gap, along the width and along z."""
        dx = state[:, 0] - _parameter(self.x, state)
        dy = state[:, 1] - _parameter(self.y, state)
        return (dx, dy, state[:, 2]) if self.gap_axis == "x" else (dy, dx, state[:, 2])

    def edge_plane_distances(self, state: Any):
        """Distances ``[N]`` to the end and side planes, positive inside."""
        _, across, z = self._plate_coordinates(state)
        half_width = _parameter(self.width, state) / 2
        return (
            z - _parameter(self.start, state),
            _parameter(self.stop, state) - z,
            half_width - across,
            half_width + across,
        )

    def convex_clear_regions(self, state: Any):
        """Membership ``[regions, N]`` in convex regions that contain no plate."""
        gap, across, z = self._plate_coordinates(state)
        half_width = _parameter(self.width, state) / 2
        return _torch().stack((
            gap.abs() < _parameter(self.separation, state) / 2,
            z < _parameter(self.start, state),
            z > _parameter(self.stop, state),
            across > half_width,
            across < -half_width,
        ))

    def signed_margin(self, state: Any):
        """Return [N] clearances in metres; nonpositive values hit a plate."""
        self._check_state(state)
        torch = _torch()
        gap, across, z = self._plate_coordinates(state)
        start, stop = _parameter(self.start, state), _parameter(self.stop, state)
        width = _parameter(self.width, state)
        separation = _parameter(self.separation, state)

        # Signed distance to each semi-infinite rectangular plate. For each
        # plate, q<=0 on the solid side; the standard box SDF combines the
        # nearest outside distance with the largest signed face distance.
        dy = across.abs() - width / 2
        z_center = (start + stop) / 2
        dz = (z - z_center).abs() - (stop - start) / 2
        half_gap = separation / 2

        def half_plate_margin(qx):
            q = torch.stack((qx, dy, dz), dim=1)
            outside = torch.linalg.vector_norm(torch.clamp_min(q, 0), dim=1)
            inside = torch.minimum(torch.amax(q, dim=1), torch.zeros_like(q[:, 0]))
            return outside + inside

        return torch.minimum(half_plate_margin(half_gap - gap), half_plate_margin(gap + half_gap))


class TiltedPlateElectrodes(_TiltedGeometry):
    """:class:`PlateElectrodes` tilted about the global x and y axes.

    Uses the frame of :class:`TiltedBore`: ``x``/``y`` are the lab position of
    the pair at ``pivot_z``, and ``start``/``stop`` are measured along the
    tilted axis from ``pivot_z``.
    """

    def __init__(
        self,
        x: Any,
        y: Any,
        start: Any,
        stop: Any,
        width: Any,
        separation: Any,
        *,
        gap_axis: str = "x",
        tilt: Any = 0.0,
        tilt_y: Any = 0.0,
        pivot_z: Any = 0.0,
        name: str | None = None,
    ):
        self._check_scalar_parameters(x=x, y=y, tilt=tilt, tilt_y=tilt_y, pivot_z=pivot_z)
        PlateElectrodes(0.0, 0.0, start, stop, width, separation, gap_axis=gap_axis)  # validates
        self.x, self.y = x, y
        self.start, self.stop = start, stop
        self.width, self.separation, self.gap_axis = width, separation, gap_axis
        self.tilt, self.tilt_y, self.pivot_z = tilt, tilt_y, pivot_z
        self.name = name

    @property
    def local_plates(self) -> PlateElectrodes:
        """The untilted pair in its own frame, with the current sizes."""
        plates = PlateElectrodes.__new__(PlateElectrodes)
        plates.x = plates.y = 0.0
        plates.start, plates.stop = self.start, self.stop
        plates.width, plates.separation = self.width, self.separation
        plates.gap_axis, plates.name = self.gap_axis, self.name
        return plates

    def edge_plane_distances(self, state: Any):
        """Distances ``[N]`` to the end and side planes, positive inside."""
        return self.local_plates.edge_plane_distances(self.lens_frame_state(state))

    def convex_clear_regions(self, state: Any):
        """Membership ``[regions, N]`` in convex regions that contain no plate."""
        return self.local_plates.convex_clear_regions(self.lens_frame_state(state))

    def signed_margin(self, state: Any):
        """Return [N] clearances in metres; nonpositive values hit a plate."""
        return self.local_plates.signed_margin(self.lens_frame_state(state))

    def lab_z_bounds(self):
        """Global-z extent [m] of the plate footprint next to the gap."""
        half_gap, half_width = self.separation / 2, self.width / 2
        extents = (half_gap, half_width) if self.gap_axis == "x" else (half_width, half_gap)
        return self._lab_z_bounds(*extents, self.separation, self.width)
