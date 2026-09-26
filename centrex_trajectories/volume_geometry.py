"""Tensor-native margins for finite-length beamline collision geometry.

The classes in this module are optional PyTorch helpers. Importing this module
does not import PyTorch; the dependency is loaded only when ``signed_margin``
is evaluated.

Margins are in metres and follow the aperture convention used by the
differentiable backend: positive means clear, zero is on a collision boundary,
and negative means inside a legacy collision region. Geometry values may be
scalars or tensors, including tensors requiring gradients.
"""

from __future__ import annotations

import numbers
from typing import Any

__all__ = ["Bore", "PlateElectrodes"]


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
        return value.to(device=state.device, dtype=state.dtype)
    return torch.as_tensor(value, device=state.device, dtype=state.dtype)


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
    span, the point is clear. This models the cylindrical side wall used by
    legacy :class:`beamline_objects.Bore`; the axial endpoints are not caps.

    Inputs can be ordinary scalars or PyTorch scalar tensors. Tensor geometry
    stays connected to autograd while evaluating the margin.
    """

    def __init__(self, x: Any, y: Any, start: Any, stop: Any, radius: Any):
        self._check_scalar_parameters(x=x, y=y, start=start, stop=stop, radius=radius)
        if self._initial_scalar_value(stop) <= self._initial_scalar_value(start):
            raise ValueError("stop must be greater than start")
        if self._initial_scalar_value(radius) <= 0:
            raise ValueError("radius must be positive")
        self.x, self.y = x, y
        self.start, self.stop, self.radius = start, stop, radius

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


class PlateElectrodes(_FiniteGeometry):
    """Pair of legacy plate electrodes with a finite z/y footprint.

    ``x``/``y`` locate the pair [m], ``start`` and ``stop`` bound the plate
    length along z [m], ``width`` is the finite y width [m], and ``separation``
    is the clear x gap [m]. The legacy model treats the plates as extending
    without a specified outer x boundary; this class preserves that assumption.

    The returned margin is a signed-distance function [m] to the union of the
    two plate solids (positive outside both plates, negative inside either).
    It equals ``separation/2 - abs(x_particle-x)`` inside the clear gap when
    y and z lie within the plate footprint. As in the legacy model, plate
    thickness and outer x extent are not represented.
    """

    def __init__(
        self,
        x: Any,
        y: Any,
        start: Any,
        stop: Any,
        width: Any,
        separation: Any,
    ):
        self._check_scalar_parameters(
            x=x, y=y, start=start, stop=stop, width=width, separation=separation
        )
        if self._initial_scalar_value(stop) <= self._initial_scalar_value(start):
            raise ValueError("stop must be greater than start")
        if self._initial_scalar_value(width) <= 0:
            raise ValueError("width must be positive")
        if self._initial_scalar_value(separation) <= 0:
            raise ValueError("separation must be positive")
        self.x, self.y = x, y
        self.start, self.stop = start, stop
        self.width, self.separation = width, separation

    def signed_margin(self, state: Any):
        """Return [N] clearances in metres; nonpositive values hit a plate."""
        self._check_state(state)
        torch = _torch()
        cx, cy = _parameter(self.x, state), _parameter(self.y, state)
        start, stop = _parameter(self.start, state), _parameter(self.stop, state)
        width = _parameter(self.width, state)
        separation = _parameter(self.separation, state)

        # Signed distance to each semi-infinite-x rectangular plate. For each
        # plate, q<=0 on the solid side; the standard box SDF combines the
        # nearest outside distance with the largest signed face distance.
        dy = (state[:, 1] - cy).abs() - width / 2
        z_center = (start + stop) / 2
        dz = (state[:, 2] - z_center).abs() - (stop - start) / 2
        half_gap = separation / 2

        def half_plate_margin(qx):
            q = torch.stack((qx, dy, dz), dim=1)
            outside = torch.linalg.vector_norm(torch.clamp_min(q, 0), dim=1)
            inside = torch.minimum(torch.amax(q, dim=1), torch.zeros_like(q[:, 0]))
            return outside + inside

        right_qx = cx + half_gap - state[:, 0]
        left_qx = state[:, 0] - (cx - half_gap)
        right_margin = half_plate_margin(right_qx)
        left_margin = half_plate_margin(left_qx)
        return torch.minimum(right_margin, left_margin)
