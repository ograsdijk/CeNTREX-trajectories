"""User-facing fitted lens and rigidly aligned component assemblies.

Assemblies compile into the lower-level force, aperture, and volume sequences
used by :mod:`centrex_trajectories.differentiable`.  Geometry parameters stay
as tensors wherever the underlying propagation API supports gradients.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from typing import Any, Iterable

from .volume_geometry import (
    Bore,
    PlateElectrodes,
    TiltedBore,
    TiltedPlateElectrodes,
    _is_plain_zero,
)

__all__ = [
    "Alignment",
    "Assembly",
    "FittedPolynomialLens",
    "TiltedAperture",
    "TiltedCircularAperture",
    "compile_components",
]


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("Assemblies require PyTorch when expanded") from exc
    return torch


def _scalar(value: Any) -> float:
    torch = _torch()
    if isinstance(value, torch.Tensor):
        if value.ndim:
            raise ValueError("alignment values must be scalar")
        return float(value.detach().cpu())
    return float(value)


@dataclass(frozen=True)
class Alignment:
    """Rigid alignment of components about a lab-frame pivot plane.

    ``offset_x`` and ``offset_y`` give the assembly centerline at ``pivot_z``.
    ``tilt_x`` and ``tilt_y`` rotate it about lab x and y [rad]. A positive
    ``tilt_x`` moves the downstream end towards ``+y``, a positive ``tilt_y``
    towards ``-x``. Use a tensor to fit an angle that starts at zero.
    """

    pivot_z: Any = 0.0
    offset_x: Any = 0.0
    offset_y: Any = 0.0
    tilt_x: Any = 0.0
    tilt_y: Any = 0.0

    @property
    def is_tilted(self) -> bool:
        """False only if both tilts are ordinary zeros; tensors keep gradients."""
        return not (_is_plain_zero(self.tilt_x) and _is_plain_zero(self.tilt_y))


class TiltedAperture:
    """A thin aperture in an oblique plane.

    ``aperture`` describes the opening in the local transverse coordinates of
    ``alignment``. The propagators locate where each trajectory crosses the
    plane.
    """

    def __init__(self, aperture: Any, alignment: Alignment, *, name: str | None = None):
        self.aperture, self.alignment = aperture, alignment
        self.name = getattr(aperture, "name", None) if name is None else name

    @property
    def z(self) -> Any:
        """Position of the plane along the untilted axis."""
        return self.aperture.z

    @z.setter
    def z(self, value: Any) -> None:
        self.aperture.z = value

    @property
    def center(self) -> Any:
        """Local transverse center of the opening."""
        return self.aperture.center

    @center.setter
    def center(self, value: Any) -> None:
        self.aperture.center = value

    def _rotation(self, reference: Any):
        torch = _torch()
        tx = torch.as_tensor(self.alignment.tilt_x, device=reference.device, dtype=reference.dtype)
        ty = torch.as_tensor(self.alignment.tilt_y, device=reference.device, dtype=reference.dtype)
        cx, sx, cy, sy = torch.cos(tx), torch.sin(tx), torch.cos(ty), torch.sin(ty)
        # Local to lab rotation Ry(-tilt_y) @ Rx(-tilt_x).
        rx = torch.stack((
            torch.stack((torch.ones_like(cx), torch.zeros_like(cx), torch.zeros_like(cx))),
            torch.stack((torch.zeros_like(cx), cx, sx)),
            torch.stack((torch.zeros_like(cx), -sx, cx)),
        ))
        ry = torch.stack((
            torch.stack((cy, torch.zeros_like(cy), -sy)),
            torch.stack((torch.zeros_like(cy), torch.ones_like(cy), torch.zeros_like(cy))),
            torch.stack((sy, torch.zeros_like(cy), cy)),
        ))
        return ry @ rx

    def _plane_center(self, reference: Any):
        torch = _torch()
        pivot = torch.as_tensor(self.alignment.pivot_z, device=reference.device, dtype=reference.dtype)
        offset = torch.stack((
            torch.as_tensor(self.alignment.offset_x, device=reference.device, dtype=reference.dtype),
            torch.as_tensor(self.alignment.offset_y, device=reference.device, dtype=reference.dtype),
            pivot,
        ))
        local = torch.stack((torch.zeros_like(pivot), torch.zeros_like(pivot),
                             torch.as_tensor(self.z, device=reference.device, dtype=reference.dtype) - pivot))
        return offset + self._rotation(reference) @ local

    def local_state(self, state: Any):
        if getattr(state, "ndim", None) != 2 or state.shape[1] != 6:
            raise ValueError("state must have shape [N, 6]")
        rotation = self._rotation(state)
        center = self._plane_center(state)
        local_position = (state[:, :3] - center) @ rotation
        local_velocity = state[:, 3:6] @ rotation
        return _torch().cat((local_position, local_velocity), dim=1)

    def signed_margin(self, state: Any):
        """Clearance [m] of the opening in the aperture plane."""
        return self.aperture.signed_margin(self.local_state(state))

    def plane_signed_distance(self, state: Any):
        """Signed distance to the plane, negative on its upstream side."""
        return self.local_state(state)[:, 2]

    def hard_acceptance(self, state: Any):
        """Return the hard opening mask at the aperture plane intersection."""
        return self.signed_margin(state) >= 0

    def smooth_acceptance(self, state: Any, width: Any):
        """Return differentiable sigmoid acceptance for a positive width."""
        torch = _torch()
        scale = torch.as_tensor(width, device=state.device, dtype=state.dtype)
        if bool(torch.any(scale <= 0).item()):
            raise ValueError("width must be positive")
        return torch.sigmoid(self.signed_margin(state) / scale)

    def crossing_fraction(self, state0: Any, state1: Any):
        """Return forward plane crossings and linear fractions in a z step."""
        z0 = self.local_state(state0)[:, 2]
        z1 = self.local_state(state1)[:, 2]
        crossed = (z0 <= 0) & (z1 >= 0) & (z1 > z0)
        denom = torch_where_safe(z0, z1)
        fraction = z0 / denom
        return crossed, fraction.clamp(0, 1)

    def _reference(self):
        torch = _torch()
        values = (self.z, *vars(self.alignment).values(), *vars(self.aperture).values())
        return next(
            (value for value in values if isinstance(value, torch.Tensor)),
            torch.zeros((), dtype=torch.float64),
        )

    def lab_z_bounds(self):
        """Global-z range of the opening."""
        torch = _torch()
        reference = self._reference()
        slope_x, slope_y = self._rotation(reference)[2, :2]

        def value(parameter: Any):
            return torch.as_tensor(parameter, device=reference.device, dtype=reference.dtype)

        center = (
            self._plane_center(reference)[2]
            + slope_x * value(self.center[0]) + slope_y * value(self.center[1])
        )
        if hasattr(self.aperture, "radius"):
            extent = value(self.aperture.radius) * torch.hypot(slope_x, slope_y)
        else:
            extent = (
                value(self.aperture.width_x) * slope_x.abs()
                + value(self.aperture.width_y) * slope_y.abs()
            ) / 2
        return center - extent, center + extent


class TiltedCircularAperture(TiltedAperture):
    """Circular opening in an oblique plane."""

    def __init__(
        self,
        z: Any,
        radius: Any,
        center: tuple[Any, Any],
        alignment: Alignment,
        *,
        name: str | None = None,
    ):
        from .differentiable import CircularAperture

        super().__init__(CircularAperture(z, radius, center, name=name), alignment)

    @property
    def radius(self) -> Any:
        """Radius of the opening [m]."""
        return self.aperture.radius

    @radius.setter
    def radius(self, value: Any) -> None:
        self.aperture.radius = value


def torch_where_safe(z0: Any, z1: Any):
    torch = _torch()
    delta = z0 - z1
    return torch.where(delta.abs() > torch.finfo(delta.dtype).tiny, delta, torch.ones_like(delta))


class FittedPolynomialLens:
    """A polynomial EQL field and its separate physical cylindrical bore.

    Axial coordinates are measured from the assembly pivot. Supply a
    tensor-compatible ``axial_profile`` with ``derivative`` and
    ``second_derivative`` methods; the default ``full_potential`` force model
    requires both, ``full`` only the first and ``fast`` neither. ``field_radius`` limits trusted field
    evaluation and is independent of ``bore_radius``, which controls physical
    rejection. ``name`` labels the bore in loss counts (default ``"lens"``).
    """

    def __init__(
        self,
        voltage: Any,
        potential_xy_coefficients: Any,
        axial_profile: Any,
        field_start: Any,
        field_stop: Any,
        field_radius: Any,
        bore_radius: Any,
        mass: Any,
        *,
        center: tuple[Any, Any] = (0.0, 0.0),
        bore_start: Any | None = None,
        bore_stop: Any | None = None,
        stark_coefficients: Any | None = None,
        force_model: str = "full_potential",
        name: str | None = None,
    ):
        from .differentiable import PolynomialElectrostaticLens

        if axial_profile is None or not callable(axial_profile):
            raise TypeError("axial_profile must be a tensor-compatible callable")
        needed = {
            "full": ("derivative",), "full_potential": ("derivative", "second_derivative")
        }.get(force_model, ())
        if not all(callable(getattr(axial_profile, item, None)) for item in needed):
            raise ValueError(
                f"{force_model} requires " + " and ".join(f"axial_profile.{item}" for item in needed)
            )
        if not _scalar(field_stop) > _scalar(field_start):
            raise ValueError("field_stop must be greater than field_start")
        if not (_scalar(field_radius) > 0 and _scalar(bore_radius) > 0):
            raise ValueError("field_radius and bore_radius must be positive")
        self.voltage = voltage
        self.potential_xy_coefficients = potential_xy_coefficients
        self.axial_profile = axial_profile
        self.field_start, self.field_stop = field_start, field_stop
        self.field_radius, self.bore_radius = field_radius, bore_radius
        self.mass, self.center = mass, center
        self.bore_start = field_start if bore_start is None else bore_start
        self.bore_stop = field_stop if bore_stop is None else bore_stop
        self.stark_coefficients = stark_coefficients
        self.force_model = force_model
        self.name = name
        # The force is rebuilt at expand time so alignment tensors are retained.
        self._force_type = PolynomialElectrostaticLens

    def expand(self, alignment: Alignment | None = None):
        from .lens_frame_force import LensFrameSegment

        alignment = alignment or Alignment(pivot_z=(self._scalar_midpoint()))
        pivot = alignment.pivot_z
        force = self._force_type(
            self.voltage,
            self.potential_xy_coefficients,
            self.mass,
            center=(alignment.offset_x + self.center[0], alignment.offset_y + self.center[1]),
            tilt=alignment.tilt_x,
            tilt_y=alignment.tilt_y,
            pivot_z=pivot,
            stark_coefficients=self.stark_coefficients,
            potential_z=self.axial_profile,
            potential_z_derivative=getattr(self.axial_profile, "derivative", None),
            potential_z_second_derivative=getattr(
                self.axial_profile, "second_derivative", None
            ),
            force_model=self.force_model,
        )
        region = TiltedBore(
            alignment.offset_x + self.center[0],
            alignment.offset_y + self.center[1],
            self.field_start - pivot,
            self.field_stop - pivot,
            self.field_radius,
            tilt=alignment.tilt_x,
            tilt_y=alignment.tilt_y,
            pivot_z=pivot,
        )
        bore = TiltedBore(
            alignment.offset_x + self.center[0],
            alignment.offset_y + self.center[1],
            self.bore_start - pivot,
            self.bore_stop - pivot,
            self.bore_radius,
            tilt=alignment.tilt_x,
            tilt_y=alignment.tilt_y,
            pivot_z=pivot,
            name=self.name or "lens",
        )
        return (LensFrameSegment(force, region),), (), (bore,)

    def _scalar_midpoint(self):
        return (self.field_start + self.field_stop) / 2


class Assembly:
    """A collection of components sharing one alignment transform.

    Components are fitted lenses, circular and rectangular apertures, bores
    and plate pairs, all given at their aligned position. ``name`` prefixes the
    names of its components in loss counts.
    """

    def __init__(
        self, components: Iterable[Any], alignment: Alignment, *, name: str | None = None
    ):
        self.components = tuple(components)
        self.alignment = alignment
        self.name = name
        if not self.components:
            raise ValueError("components must not be empty")
        if any(isinstance(component, Assembly) for component in self.components):
            raise TypeError("nested Assembly instances are not supported")

    def _aligned_aperture(self, aperture: Any):
        from .differentiable import (
            CircularAperture,
            RectangularAperture,
            RectangularApertureFinite,
        )

        kinds = (CircularAperture, RectangularAperture, RectangularApertureFinite)
        if not isinstance(aperture, kinds):
            raise NotImplementedError(
                f"alignment is not implemented for {type(aperture).__name__}"
            )
        if self.alignment.is_tilted:
            if isinstance(aperture, CircularAperture):
                return TiltedCircularAperture(
                    aperture.z, aperture.radius, aperture.center, self.alignment
                )
            return TiltedAperture(aperture, self.alignment)
        aligned = copy(aperture)
        aligned.center = (
            self.alignment.offset_x + aperture.center[0],
            self.alignment.offset_y + aperture.center[1],
        )
        return aligned

    def _aligned_volume(self, volume: Any):
        alignment = self.alignment
        x, y = alignment.offset_x + volume.x, alignment.offset_y + volume.y
        if isinstance(volume, (TiltedBore, TiltedPlateElectrodes)):
            # Translation can be composed directly, but a second rotation would
            # require composing its original frame with the assembly frame.
            if alignment.is_tilted:
                raise NotImplementedError(
                    "cannot apply assembly tilt to an already tilted volume; "
                    "compose frames explicitly before adding it"
                )
            aligned = copy(volume)
            aligned.x, aligned.y = x, y
            return aligned
        # Lab z endpoints become positions along the tilted axis from the pivot
        frame = dict(
            tilt=alignment.tilt_x, tilt_y=alignment.tilt_y, pivot_z=alignment.pivot_z
        )
        start, stop = volume.start - alignment.pivot_z, volume.stop - alignment.pivot_z
        if isinstance(volume, Bore):
            return TiltedBore(x, y, start, stop, volume.radius, **frame)
        return TiltedPlateElectrodes(
            x, y, start, stop, volume.width, volume.separation, gap_axis=volume.gap_axis, **frame
        )

    def expand(self):
        from .differentiable import Aperture, Segment

        forces: list[Any] = []
        apertures: list[Any] = []
        volumes: list[Any] = []

        def named(item: Any, component: Any):
            name = item.name if component is None else getattr(component, "name", None)
            if name is not None and self.name is not None:
                name = f"{self.name}/{name}"
            elif name is None and self.name is not None:
                name = f"{self.name}/{type(component).__name__}"
            item.name = name
            return item

        for component in self.components:
            if isinstance(component, FittedPolynomialLens):
                f, _, v = component.expand(self.alignment)
                forces.extend(f)
                volumes.extend(named(bore, None) for bore in v)
            elif isinstance(component, Aperture):
                apertures.append(named(self._aligned_aperture(component), component))
            elif isinstance(
                component, (Bore, TiltedBore, PlateElectrodes, TiltedPlateElectrodes)
            ):
                volumes.append(named(self._aligned_volume(component), component))
            elif isinstance(component, Segment):
                if self.alignment.is_tilted or any(
                    _scalar(value) != 0
                    for value in (self.alignment.offset_x, self.alignment.offset_y)
                ):
                    raise NotImplementedError(
                        "arbitrary force segments cannot be translated or tilted by Assembly"
                    )
                forces.append(component)
            elif callable(getattr(component, "signed_margin", None)):
                raise NotImplementedError(
                    f"assembly transform is not implemented for {type(component).__name__}"
                )
            else:
                raise TypeError(f"unsupported assembly component {type(component).__name__}")
        return tuple(forces), tuple(apertures), tuple(volumes)


def compile_components(components: Iterable[Any]):
    """Compile user-facing assembly components into ``forces, apertures, volumes``."""
    from .beamline_elements import Beamline, BeamlineElement
    from .differentiable import ForceComponent, Segment, _is_aperture

    forces: list[Any] = []
    apertures: list[Any] = []
    volumes: list[Any] = []
    for component in components:
        if isinstance(component, (Assembly, FittedPolynomialLens)):
            f, a, v = component.expand()
            forces.extend(f)
            apertures.extend(a)
            volumes.extend(v)
        elif isinstance(component, (Beamline, BeamlineElement)):
            if isinstance(component, BeamlineElement):
                component = Beamline((component,))
            compiled = component.compile()
            forces.extend(compiled.forces)
            for target, items, names in (
                (apertures, compiled.apertures, compiled.aperture_element_names),
                (volumes, compiled.volumes, compiled.volume_element_names),
            ):
                for item, name in zip(items, names):
                    if getattr(item, "name", None) is None:
                        item = copy(item)
                        item.name = name
                    target.append(item)
        elif isinstance(component, (Segment, ForceComponent)):
            forces.append(component)
        elif _is_aperture(component):
            apertures.append(component)
        elif callable(getattr(component, "signed_margin", None)):
            volumes.append(component)
        else:
            raise TypeError(f"unsupported component {type(component).__name__}")
    return tuple(forces), tuple(apertures), tuple(volumes)
