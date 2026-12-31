"""Named physical elements for assembling the tensor propagation API.

This small layer keeps a force span and the geometry associated with a
physical component together, while compiling to the lower-level ``forces``,
``apertures`` and ``volumes`` arguments accepted by :mod:`differentiable`.
It imports no optional tensor dependency at module import time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numbers
from typing import Any, Iterable

from .differentiable import ForceComponent, Segment, _is_aperture

__all__ = ["BeamlineElement", "CompiledBeamline", "Beamline", "RejectionRecord"]


@dataclass(frozen=True)
class BeamlineElement:
    """One named object with an optional force span and collision geometry.

    ``start`` and ``stop`` define the half-open force span when ``force`` is
    provided. Geometry can contain thin apertures, tilted or not, and/or
    finite volume margin providers such as ``Bore``. A physical lens can thus
    keep its force and bore in one element declaration. Geometry retains its
    own span; if that differs from the force span, opt in with
    ``allow_span_mismatch=True`` (useful for fringe fields or separate mounts).
    """

    name: str
    force: ForceComponent | None = None
    start: Any | None = None
    stop: Any | None = None
    geometry: Any = field(default_factory=tuple)
    allow_span_mismatch: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("element name must not be empty")
        geometry = self.geometry
        if geometry is None:
            normalized_geometry = ()
        elif isinstance(geometry, (tuple, list)):
            normalized_geometry = tuple(geometry)
        else:
            normalized_geometry = (geometry,)
        object.__setattr__(self, "geometry", normalized_geometry)
        if self.force is None:
            if self.start is not None or self.stop is not None:
                raise ValueError("start and stop require a force")
        elif self.start is None or self.stop is None:
            raise ValueError("a force element requires both start and stop")
        for geometry in self.geometry:
            if not _is_aperture(geometry) and not callable(
                getattr(geometry, "signed_margin", None)
            ):
                raise TypeError("geometry must be an Aperture or provide signed_margin(state)")
            if (
                self.force is not None
                and not _is_aperture(geometry)
                and hasattr(geometry, "start")
                and hasattr(geometry, "stop")
                and not self.allow_span_mismatch
            ):
                force_start = _static_scalar(self.start)
                force_stop = _static_scalar(self.stop)
                geometry_start = _static_scalar(geometry.start)
                geometry_stop = _static_scalar(geometry.stop)
                if None not in (force_start, force_stop, geometry_start, geometry_stop) and (
                    not math.isclose(force_start, geometry_start, rel_tol=0.0, abs_tol=1e-12)
                    or not math.isclose(force_stop, geometry_stop, rel_tol=0.0, abs_tol=1e-12)
                ):
                    raise ValueError(
                        f"element {self.name!r} force and volume spans differ; "
                        "set allow_span_mismatch=True to make this explicit"
                    )


def _static_scalar(value: Any) -> float | None:
    """Read ordinary/scalar tensor coordinates for eager consistency checks."""
    if isinstance(value, numbers.Real):
        return float(value)
    if getattr(value, "ndim", None) == 0 and callable(getattr(value, "detach", None)):
        return float(value.detach().cpu().item())
    return None


@dataclass(frozen=True)
class CompiledBeamline:
    """Low-level propagation inputs and maps back to named elements."""

    forces: tuple[Any, ...]
    apertures: tuple[Any, ...]
    volumes: tuple[Any, ...]
    aperture_element_names: tuple[str, ...]
    volume_element_names: tuple[str, ...]

    def rejection_element(self, kind: str, index: int) -> str:
        """Map a low-level aperture/volume index to its declared element."""
        if kind in {"aperture", "apertures"}:
            names = self.aperture_element_names
        elif kind in {"volume", "volumes"}:
            names = self.volume_element_names
        else:
            raise ValueError("kind must be 'aperture' or 'volume'")
        try:
            return names[index]
        except IndexError as exc:
            raise IndexError(f"no {kind} element at index {index}") from exc

    def rejection_records(self, result: Any) -> tuple["RejectionRecord", ...]:
        """Resolve hard result rejection codes/indices to named elements.

        This is an on-demand diagnostic conversion; propagation itself keeps
        tensor metadata and does not copy collision records to the host. Each
        returned record carries the first-crossing ``(x, y, z, vx, vy, vz)``
        state and time, and records follow original source-row order.

        The beamline can have been passed in ``components``, or its compiled
        ``apertures`` and ``volumes`` as (the start of) the arguments of the
        same name. Particles stopped by an element outside this beamline are
        recorded with the name that ``result.rejection_counts()`` uses. A
        particle whose force made it stop has kind and name ``"diverged"``.
        """
        required = (
            "source_particle_ids",
            "hard_survival",
            "rejection_kind",
            "rejection_index",
            "rejection_z",
            "rejection_time",
            "rejection_state",
        )
        if any(not hasattr(result, name) for name in required):
            raise TypeError("result does not contain hard rejection metadata")
        ids = result.source_particle_ids.detach().cpu().tolist()
        alive = result.hard_survival.detach().cpu().tolist()
        kinds = result.rejection_kind.detach().cpu().tolist()
        indices = result.rejection_index.detach().cpu().tolist()
        locations = result.rejection_z.detach().cpu().tolist()
        times = result.rejection_time.detach().cpu().tolist()
        states = result.rejection_state.detach().cpu().tolist()
        elements = {
            "aperture": self._result_elements(
                getattr(result, "aperture_names", None), self.apertures,
                self.aperture_element_names,
            ),
            "volume": self._result_elements(
                getattr(result, "volume_names", None), self.volumes, self.volume_element_names
            ),
        }
        records = []
        for source_index, (particle_id, survived, code, index, z) in enumerate(
            zip(ids, alive, kinds, indices, locations)
        ):
            if survived:
                continue
            kind = {1: "aperture", 2: "volume", 3: "diverged"}.get(int(code))
            if kind is None:
                raise ValueError(f"unknown hard rejection kind code {code}")
            records.append(
                RejectionRecord(
                    source_index=source_index,
                    particle_id=int(particle_id),
                    kind=kind,
                    element_name=kind if kind == "diverged" else elements[kind][int(index)],
                    z=float(z),
                    time=float(times[source_index]),
                    state=tuple(float(value) for value in states[source_index]),
                )
            )
        return tuple(records)

    @staticmethod
    def _result_elements(
        names: tuple[str, ...] | None, items: tuple[Any, ...], elements: tuple[str, ...]
    ) -> tuple[str, ...]:
        """Element name for each geometry index of a result.

        Elements of one beamline are consecutive there. ``components`` names
        unnamed geometry after its element, which shows where they start.
        """
        if names is None or not items:
            return elements if names is None else names
        own = [getattr(item, "name", None) for item in items]
        in_components = [name or element for name, element in zip(own, elements)]
        direct = [name or type(item).__name__ for name, item in zip(own, items)]
        for expected in (in_components, direct):
            for first in range(len(names) - len(items) + 1):
                if all(
                    names[index] in (name, f"{name}[{index}]")
                    for index, name in enumerate(expected, first)
                ):
                    return names[:first] + elements + names[first + len(items):]
        raise ValueError("the result does not contain the geometry of this beamline")


@dataclass(frozen=True)
class RejectionRecord:
    """One rejected source particle and its first collision state/time."""

    source_index: int
    particle_id: int
    kind: str
    element_name: str
    z: float
    time: float
    state: tuple[float, float, float, float, float, float]


class Beamline:
    """Ordered collection of named elements with a tensor-API compiler."""

    def __init__(self, elements: Iterable[BeamlineElement] = ()) -> None:
        self.elements = tuple(elements)
        if any(not isinstance(element, BeamlineElement) for element in self.elements):
            raise TypeError("elements must contain BeamlineElement instances")
        names = [element.name for element in self.elements]
        if len(set(names)) != len(names):
            raise ValueError("beamline element names must be unique")

    def compile(self) -> CompiledBeamline:
        forces: list[Any] = []
        apertures: list[Any] = []
        volumes: list[Any] = []
        aperture_names: list[str] = []
        volume_names: list[str] = []
        for element in self.elements:
            if element.force is not None:
                forces.append(Segment(element.start, element.stop, element.force))
            for geometry in element.geometry:
                if _is_aperture(geometry):
                    apertures.append(geometry)
                    aperture_names.append(element.name)
                else:
                    volumes.append(geometry)
                    volume_names.append(element.name)
        return CompiledBeamline(
            tuple(forces),
            tuple(apertures),
            tuple(volumes),
            tuple(aperture_names),
            tuple(volume_names),
        )
