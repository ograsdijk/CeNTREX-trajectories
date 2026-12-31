"""Side view of a beamline and, optionally, its trajectories.

Matplotlib is needed only when :func:`plot_beamline` is called. Install it with
``pip install centrex-trajectories[plot]``.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional

from .assembly import TiltedAperture, compile_components
from .differentiable import (
    CircularAperture,
    LensFrameSegment,
    RectangularAperture,
    RectangularApertureFinite,
    Segment,
)
from .volume_geometry import (
    Bore,
    PlateElectrodes,
    TiltedBore,
    TiltedPlateElectrodes,
    _torch,
    rotate_to_lab,
)

__all__ = ["plot_beamline"]

_WALL = "#52514e"
_FIELD = "#d9d8d3"
_PASSED = "#257de0"
_LOST = "#f47230"


def _number(value: Any) -> float:
    return float(value.detach()) if hasattr(value, "detach") else float(value)


def _frame(item: Any):
    """Offset, tilts and pivot of a tilted aperture or volume, else ``None``."""
    if isinstance(item, TiltedAperture):
        frame = item.alignment
        values = (frame.offset_x, frame.offset_y, frame.pivot_z, frame.tilt_x, frame.tilt_y)
    elif isinstance(item, (TiltedBore, TiltedPlateElectrodes)):
        values = (item.x, item.y, item.pivot_z, item.tilt, item.tilt_y)
    else:
        return None
    return tuple(map(_number, values))


def _project(points: list, frame: Any, axis: str) -> list:
    """Map (z, transverse) points of an element to lab z and transverse position."""
    if frame is None:
        return points
    torch = _torch()
    x0, y0, pivot, tilt_x, tilt_y = frame
    local = torch.tensor(
        [(u, 0.0, z) if axis == "x" else (0.0, u, z) for z, u in points], dtype=torch.float64
    )
    lab = rotate_to_lab(local, tilt_x, tilt_y)
    column, offset = (0, x0) if axis == "x" else (1, y0)
    return [(pivot + z, offset + u) for z, u in zip(lab[:, 2].tolist(), lab[:, column].tolist())]


def _aperture_opening(aperture: Any, axis: str):
    """Plane, opening edges and outer plate edges along ``axis``."""
    frame = _frame(aperture)
    if frame is not None:
        pivot = frame[2]
        aperture = aperture.aperture
    else:
        pivot = 0.0
    center = _number(aperture.center[0 if axis == "x" else 1])
    outer = math.inf
    if isinstance(aperture, CircularAperture):
        half = _number(aperture.radius)
    elif isinstance(aperture, (RectangularAperture, RectangularApertureFinite)):
        half = _number(getattr(aperture, f"width_{axis}")) / 2
        if isinstance(aperture, RectangularApertureFinite):
            outer = _number(getattr(aperture, f"plate_width_{axis}")) / 2
    else:
        return None
    return frame, _number(aperture.z) - pivot, center, half, outer


def plot_beamline(
    components: Iterable[Any] = (),
    *,
    forces: Iterable[Any] = (),
    apertures: Iterable[Any] = (),
    volumes: Iterable[Any] = (),
    result: Optional[Any] = None,
    axis: str = "x",
    max_particles: int = 100,
    ax: Optional[Any] = None,
):
    """Draw walls, field regions and trajectories against z.

    The element arguments are those of ``propagate_z`` and
    ``propagate_z_hard``. The view cuts through the center of each element.
    Custom geometry without a known shape is left out.

    Args:
        result: Result whose sampled planes are joined by straight lines. Use
            ``z_save`` or ``record_path=True`` to show the path inside lenses.
            Lost particles of ``propagate_z_hard`` end at their wall contact;
            those of ``propagate_z`` are drawn up to the last plane they reached.
        axis: Transverse coordinate to show, ``"x"`` or ``"y"``.
        max_particles: Number of trajectories to draw, from the start of the batch.
        ax: Existing Matplotlib axes. A new figure is created by default.

    Returns:
        The Matplotlib axes.
    """
    if axis not in ("x", "y"):
        raise ValueError("axis must be 'x' or 'y'")
    try:
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        from matplotlib.patches import Patch
    except ImportError as exc:
        raise ImportError(
            "plot_beamline needs Matplotlib: pip install centrex-trajectories[plot]"
        ) from exc

    extra = compile_components(tuple(components))
    forces = tuple(forces) + extra[0]
    apertures = tuple(apertures) + extra[1]
    volumes = tuple(volumes) + extra[2]
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")

    openings = [item for item in (_aperture_opening(a, axis) for a in apertures) if item]
    tubes, slabs = [], []  # walls as (points of one side ...), and plates seen face on
    for volume in volumes:
        frame = _frame(volume)
        if not isinstance(volume, (Bore, TiltedBore, PlateElectrodes, TiltedPlateElectrodes)):
            continue
        center = 0.0 if frame is not None else _number(getattr(volume, axis))
        ends = (_number(volume.start), _number(volume.stop))
        if isinstance(volume, (Bore, TiltedBore)):
            tubes.append((frame, ends, center, _number(volume.radius)))
        elif volume.gap_axis == axis:
            tubes.append((frame, ends, center, _number(volume.separation) / 2))
        else:
            slabs.append((frame, ends, center, _number(volume.width) / 2))

    lines = _trajectories(result, 0 if axis == "x" else 1, max_particles)

    edges = [
        abs(u)
        for frame, z, center, half, outer in openings
        for _, u in _project([(z, center - half), (z, center + half)], frame, axis)
    ]
    edges += [
        abs(u)
        for frame, ends, center, half in tubes + slabs
        for _, u in _project([(z, center + sign * half) for z in ends for sign in (-1, 1)],
                             frame, axis)
    ]
    if not edges:
        edges = [abs(u) for line, _ in lines for _, u in line]
    limit = 1.25 * max(edges, default=0.0) or 0.01

    handles = []
    spans = []
    for force in forces:
        if isinstance(force, Segment):
            spans.append((_number(force.start), _number(force.stop)))
        elif isinstance(force, LensFrameSegment):
            spans.append(tuple(map(_number, force.lab_z_bounds())))
    for low, high in spans:
        ax.axvspan(low, high, color=_FIELD, lw=0, zorder=0)
    if spans:
        handles.append(Patch(color=_FIELD, label="field region"))

    far = 10 * limit
    for frame, z, center, half, outer in openings:
        for sign in (-1, 1):
            wall = [(z, center + sign * half), (z, center + sign * min(outer, far))]
            ax.plot(*zip(*_scaled(_project(wall, frame, axis))), color=_WALL, lw=2, zorder=3,
                    solid_capstyle="butt")
    for frame, (start, stop), center, half in tubes:
        for sign in (-1, 1):
            inner, outer = center + sign * half, center + sign * (half + 0.04 * limit)
            corners = [(start, inner), (stop, inner), (stop, outer), (start, outer)]
            ax.fill(*zip(*_scaled(_project(corners, frame, axis))), color=_WALL, lw=0, zorder=3)
    for frame, (start, stop), center, half in slabs:
        corners = [(start, center - half), (stop, center - half),
                   (stop, center + half), (start, center + half)]
        ax.fill(*zip(*_scaled(_project(corners, frame, axis))), facecolor="none",
                edgecolor=_WALL, hatch="////", lw=1, zorder=1)
    if openings or tubes:
        handles.append(Patch(color=_WALL, label="wall"))
    if slabs:
        handles.append(Patch(facecolor="none", edgecolor=_WALL, hatch="////",
                             label="plates in front of and behind the view"))

    for survived, color, label in ((True, _PASSED, "transmitted"), (False, _LOST, "lost")):
        paths = [_scaled(line) for line, alive in lines if alive is survived]
        if paths:
            ax.add_collection(LineCollection(paths, colors=color, lw=0.8, alpha=0.6, zorder=2))
            handles.append(Patch(color=color, label=label))
            if not survived:
                ax.plot(*zip(*(path[-1] for path in paths)), "x", color=color, ms=4, zorder=4)

    if lines:
        ax.set_xlim(min(line[0][0] for line, _ in lines), max(line[-1][0] for line, _ in lines))
    else:
        ax.autoscale(axis="x")
    ax.set_ylim(-limit * 1e3, limit * 1e3)
    ax.set_xlabel("z [m]")
    ax.set_ylabel(f"{axis} [mm]")
    ax.spines[["top", "right"]].set_visible(False)
    if len(handles) > 1:
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                  ncols=len(handles), frameon=False)
    return ax


def _scaled(points: list) -> list:
    """Transverse positions in millimetres."""
    return [(z, 1e3 * u) for z, u in points]


def _trajectories(result: Any, column: int, count: int) -> list:
    """Return ``([(z, u), ...], survived)`` for the first ``count`` particles."""
    if result is None:
        return []
    alive = result.hard_survival[:count].tolist()
    paths: list = [[] for _ in alive]
    planes = result.sampled_z.tolist()
    if hasattr(result, "sampled_source_indices"):
        for z, rows, states in zip(planes, result.sampled_source_indices, result.sampled_states):
            chosen = rows < count
            values = states[chosen, column].tolist()
            for row, value in zip(rows[chosen].tolist(), values):
                paths[row].append((z, value))
        ends = result.rejection_state[:count, [2, column]].tolist()
        for path, survived, (z, value) in zip(paths, alive, ends):
            if not survived:
                path.append((z, value))
    else:
        values = result.sampled_states[:, :count, column].tolist()
        reached = result.sampled_hard_survival[:, :count].tolist()
        for z, row, inside in zip(planes, values, reached):
            for path, value, survives in zip(paths, row, inside):
                if survives:
                    path.append((z, value))
    return [(path, survived) for path, survived in zip(paths, alive) if path]
