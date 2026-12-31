"""Compiled backend of ``propagate_z`` and ``propagate_z_hard``.

The validated run of the PyTorch implementation is translated into plain
numbers for the extension module ``_rust``. Only the built-in elements can be
translated; :class:`Unsupported` names anything else, and the caller then uses
PyTorch. ``propagate_z`` has gradients in reverse mode, ``propagate_z_hard`` none.
"""

from __future__ import annotations

import itertools
import math
import numbers
import os
import warnings
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np
import torch
from torch.autograd import forward_ad

from . import differentiable as d
from .assembly import TiltedAperture, TiltedCircularAperture

try:
    from . import _rust
except ImportError:  # a source checkout without the compiled extension
    _rust = None

__all__ = ["Unsupported", "available", "propagate", "propagate_smooth"]


class Unsupported(Exception):
    """A run needs something that the compiled backend does not have."""


def available() -> bool:
    """Whether the compiled extension is installed."""
    return _rust is not None


def _threads() -> int:
    """All processors, unless PyTorch was told to use only a few of them.

    By default PyTorch uses one thread per physical core. The compiled code
    gains from the second logical processor of a core, PyTorch does not.
    """
    chosen = os.environ.get("RAYON_NUM_THREADS", "")
    if chosen.isdecimal() and int(chosen):
        return int(chosen)
    available, torch_threads = _rust.processors(), torch.get_num_threads()
    return available if 2 * torch_threads >= available else torch_threads


def _refuse(value: Any, what: str) -> Any:
    """Refuse tensors of forward-mode AD and ``torch.func``."""
    if isinstance(value, torch.Tensor) and (
        torch._C._functorch.is_functorch_wrapped_tensor(value)
        or forward_ad.unpack_dual(value).tangent is not None
    ):
        raise Unsupported(f"{what} in forward mode or torch.func")
    return value


def _needs_gradient(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.requires_grad and torch.is_grad_enabled()


def _to_double(value: Any) -> Any:
    return value.to("cpu", torch.float64)


def _cos(angle: Any) -> Any:
    return torch.cos(angle) if isinstance(angle, torch.Tensor) else math.cos(angle)


def _sin(angle: Any) -> Any:
    return torch.sin(angle) if isinstance(angle, torch.Tensor) else math.sin(angle)


def _float(value: Any) -> float:
    return float(value.detach() if isinstance(value, torch.Tensor) else value)


def _floats(values: Sequence[Any]) -> list:
    return [_float(value) for value in values]


class _Translation:
    """Elements as plain numbers for the extension.

    The numbers that a gradient can reach also get an index: element ``base`` and
    those behind it, in the order in which the extension expects them. With
    ``gradients``, a number computed from tensors that need a gradient stays a
    tensor until then, so that PyTorch differentiates the translation itself.
    """

    def __init__(self, count: int, gradients: bool):
        self.count, self.gradients = count, gradients
        self.size = 0
        self.tensors: list = []  # needing gradients, each one-dimensional
        self.indices: list = []  # of their elements
        self.own: list = []  # tensors with one value per particle

    def constant(self, value: Any, what: str) -> Any:
        if _needs_gradient(_refuse(value, what)):
            raise Unsupported(f"{what} needs gradients")
        return value

    def number(self, value: Any, what: str) -> Any:
        if isinstance(_refuse(value, what), torch.Tensor):
            if value.ndim:
                raise Unsupported(f"{what} is not a single number")
            if _needs_gradient(value) and self.gradients:
                return _to_double(value)
            return float(self.constant(value, what))
        if isinstance(value, (numbers.Real, np.ndarray)) and np.ndim(value) == 0:
            return float(value)
        raise Unsupported(f"{what} is not a single number")

    def numbers(self, values: Sequence[Any], what: str) -> list:
        return [self.number(value, what) for value in values]

    def base(self, *values: Any) -> int:
        """Index of the first of these numbers or one-dimensional tensors."""
        first = self.size
        for value in values:
            tensor = isinstance(value, torch.Tensor)
            length = value.numel() if tensor else 1
            if tensor and _needs_gradient(value):
                self.tensors.append(value.reshape(-1))
                self.indices.extend(range(self.size, self.size + length))
            self.size += length
        return first

    def frame(self, tilt_x: Any, tilt_y: Any, origin: Sequence[Any], swap: bool = False) -> tuple:
        """Rotation into a tilted frame, as in ``rotate_to_local``, and its origin."""
        tilt_x, tilt_y = self.numbers((tilt_x, tilt_y), "a tilt")
        cx, sx, cy, sy = _cos(tilt_x), _sin(tilt_x), _cos(tilt_y), _sin(tilt_y)
        rows = [[cy, 0.0, sy], [sx * sy, cx, -sx * cy], [-cx * sy, sx, cx * cy]]
        if swap:
            rows[0], rows[1] = rows[1], rows[0]
        return rows, self.numbers(origin, "a position")

    def volume(self, volume: Any) -> Dict[str, Any]:
        kind = type(volume)
        tilted = kind in (d.TiltedBore, d.TiltedPlateElectrodes)
        if kind in (d.Bore, d.TiltedBore):
            swap, sizes = False, [volume.radius]
        elif kind in (d.PlateElectrodes, d.TiltedPlateElectrodes):
            # The first local axis crosses the gap
            swap, sizes = volume.gap_axis == "y", [volume.width / 2, volume.separation / 2]
        else:
            raise Unsupported(f"volume {kind.__name__}")
        rows, origin = self.frame(
            volume.tilt if tilted else 0.0, volume.tilt_y if tilted else 0.0,
            (volume.x, volume.y, volume.pivot_z if tilted else 0.0), swap,
        )
        start, stop, *sizes = self.numbers((volume.start, volume.stop, *sizes), "a volume")
        return {
            "frame": _frame_floats(rows, origin),
            "start": _float(start),
            "stop": _float(stop),
            "sizes": _floats(sizes),
            "edges": kind is not d.Bore,
            "base": self.base(*sum(rows, []), *origin, start, stop, *sizes),
        }

    def aperture(self, aperture: Any) -> Dict[str, Any]:
        rows, origin = self.frame(0.0, 0.0, (0.0, 0.0, 0.0))
        if type(aperture) in (TiltedAperture, TiltedCircularAperture):
            alignment, aperture = aperture.alignment, aperture.aperture
            offset = self.numbers(
                (alignment.offset_x, alignment.offset_y, alignment.pivot_z), "an alignment"
            )
            rows, _ = self.frame(alignment.tilt_x, alignment.tilt_y, offset)
            depth = self.number(aperture.z, "an aperture") - offset[2]
            # The opening's plane passes the alignment axis at this point
            origin = [start + depth * axis for start, axis in zip(offset, rows[2])]
        names = {
            d.CircularAperture: ("radius",),
            d.RectangularAperture: ("width_x", "width_y"),
            d.RectangularApertureFinite: ("width_x", "width_y", "plate_width_x", "plate_width_y"),
        }.get(type(aperture))
        if names is None:
            raise Unsupported(f"aperture {type(aperture).__name__}")
        center = self.numbers(aperture.center, "an aperture")
        sizes = self.numbers([getattr(aperture, name) for name in names], "an aperture")
        return {
            "frame": _frame_floats(rows, origin),
            "center": _floats(center),
            "sizes": _floats(sizes),
            "base": self.base(*sum(rows, []), *origin, *center, *sizes),
        }

    def profile(self, lens: Any) -> Optional[list]:
        """Parameters of the axial profile, or ``None`` for a uniform field."""
        profile = lens.potential_z
        needed = {"fast": 0, "full": 1, "full_potential": 2}[lens.force_model]
        given = (lens.potential_z_derivative, lens.potential_z_second_derivative)[:needed]
        if profile is d._ones and all(item is d._zeros for item in given):
            return None
        if type(profile) is d.DoubleRichardsProfile and given == (
            profile.derivative, profile.second_derivative
        )[:needed]:
            names = ("c1", "c2", "y0", "dy", "Q", "B", "nu")
            return self.numbers([getattr(profile, name) for name in names], "the axial profile")
        raise Unsupported("a custom axial profile")

    def force(self, force: Any) -> Dict[str, Any]:
        kind = type(force)
        if kind is d.LensFrameSegment:
            if type(force.region) is not d.TiltedBore or type(force.force) is d.LensFrameSegment:
                raise Unsupported("a custom field region")
            return {**self.force(force.force), "region": self.volume(force.region)}
        if kind in (d.Gravity, d.ConstantAcceleration):
            vector = self.numbers(force.acceleration_vector, "an acceleration")
            return {"kind": "constant", "vector": _floats(vector), "base": self.base(*vector)}
        if kind is d.HarmonicForce:
            omega2 = self.numbers(d._tuple3(force.omega2), "a harmonic force")
            center = self.numbers(d._tuple3(force.center), "a harmonic force")
            return {
                "kind": "harmonic",
                "omega2": _floats(omega2),
                "center": _floats(center),
                "base": self.base(*omega2, *center),
            }
        if kind in (d.ElectricQuadrupole, d.MagneticHexapole):
            gradient = self.number(force.gradient, "a multipole")
            center = self.numbers(force.center, "a multipole")
            if kind is d.ElectricQuadrupole:
                angle = self.number(force.angle, "a multipole")
                c, s = gradient * _cos(2 * angle), gradient * _sin(2 * angle)
                matrix = [c, s, s, -c]
            elif force.order == 3:
                matrix = [gradient, 0.0, 0.0, gradient]
            else:
                power = (float(self.constant(force.order, "a multipole order")) - 3) / 2
                return {
                    "kind": "multipole",
                    "gradient": _float(gradient),
                    "power": power,
                    "center": _floats(center),
                    "base": self.base(gradient, *center),
                }
            return {
                "kind": "linear",
                "matrix": _floats(matrix),
                "center": _floats(center),
                "base": self.base(*matrix, *center),
            }
        if kind not in (d.StarkQuadrupole, d.PolynomialElectrostaticLens):
            raise Unsupported(f"force {kind.__name__}")
        return self.electric(force)

    def electric(self, force: Any) -> Dict[str, Any]:
        voltage, own_voltage = _refuse(torch.as_tensor(force.voltage), "a voltage"), None
        if voltage.ndim and voltage.shape != (self.count,):
            raise Unsupported("the shape of a voltage")
        if not self.gradients:
            self.constant(voltage, "a voltage")
        voltage = _to_double(voltage)
        if voltage.ndim and _needs_gradient(voltage):
            own_voltage = len(self.own)
            self.own.append(voltage)
        rows, origin = self.frame(force.tilt, force.tilt_y, (*force.center, force.pivot_z))
        mass = self.number(force.mass, "a mass")
        stark = self.numbers(force.stark_coefficients, "a Stark coefficient")
        slopes = [power * value / mass for power, value in enumerate(stark)][1:]
        plan = {
            "frame": _frame_floats(rows, origin),
            "slopes": _floats(slopes),
            "voltage": voltage.detach().reshape(-1).tolist(),
        }
        if own_voltage is not None:
            plan["own_voltage"] = own_voltage
        if type(force) is d.StarkQuadrupole:
            scale = 2 / self.number(force.bore_radius, "a bore radius") ** 2
            plan.update(kind="quadrupole", scale=_float(scale))
            field = [scale]
        else:
            coefficients = _refuse(
                torch.as_tensor(force.potential_xy_coefficients), "a lens coefficient"
            )
            if not self.gradients:
                self.constant(coefficients, "a lens coefficient")
            shape, coefficients = tuple(coefficients.shape), _to_double(coefficients).reshape(-1)
            profile = self.profile(force)
            plan.update(
                kind="polynomial",
                shape=shape,
                coefficients=coefficients.detach().tolist(),
                profile=None if profile is None else _floats(profile),
                model=force.force_model,
            )
            field = [coefficients, *(profile or ())]
        shared_voltage = 0.0 if voltage.ndim else voltage
        plan["base"] = self.base(*sum(rows, []), *origin, *field, *slopes, shared_voltage)
        return plan


def _frame_floats(rows: Sequence[Any], origin: Sequence[Any]) -> tuple:
    return [_floats(row) for row in rows], _floats(origin)


def _plan(run: Any, values: _Translation) -> tuple:
    """Translate a run. Returns the plan and the intervals of the PyTorch code."""
    forces: list = []
    known: Dict[int, int] = {}

    def force_index(force: Any) -> int:
        if id(force) not in known:
            known[id(force)] = len(forces)
            forces.append(values.force(force))
        return known[id(force)]

    def elements(items: Sequence[tuple]) -> list:
        return [index for index, _ in items]

    def translate(interval: Any) -> Dict[str, Any]:
        planes = values.numbers((interval.start, interval.target), "a plane")
        return {
            "start": _float(planes[0]),
            "target": _float(planes[1]),
            "steps": 1 if interval.single_step else interval.scheduled_steps,
            "forces": [force_index(force) for force in interval.forces],
            "volumes": elements(interval.volumes),
            "check": (
                "none" if not interval.volumes else "exact" if interval.analytic_events
                else "probes" if interval.probe_events else "nodes"
            ),
            "end_volumes": elements(run.volumes_at(interval.key)),
            "end_apertures": elements(run.apertures_at(interval.key)),
            "sample": interval.key in run.output_keys,
            "base": values.base(*planes),
        }

    source_z = run.current_z
    try:
        intervals = list(run.intervals())
    finally:
        run.current_z = source_z  # moved while listing the intervals
    plan = {
        "volumes": [values.volume(volume) for volume in run.volumes],
        "apertures": [values.aperture(aperture) for aperture in run.apertures],
        "tilted_apertures": elements(run.tilted_apertures),
        "start_volumes": elements(run.volumes_at(run.start_key)),
        "start_apertures": elements(run.apertures_at(run.start_key)),
        "integrator": run.integrator,
        "tolerance": None if run.rtol is None else (float(run.rtol), float(run.atol)),
        "first_step": 1.0 / run.steps_per_m,
        "substeps": int(run.collision_substeps),
        "threads": _threads(),
        "intervals": [translate(interval) for interval in intervals],
    }
    plan["forces"] = forces
    return plan, intervals


def _array(value: Any) -> np.ndarray:
    return np.ascontiguousarray(_to_double(value.detach()).contiguous().numpy())


def _tensor(value: np.ndarray, like: Any, dtype: Any = None) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return torch.from_numpy(value).to(device=like.device, dtype=dtype or like.dtype)


def _check_installed(run: Any) -> None:
    if _rust is None:
        raise Unsupported("the compiled extension, which is not installed")
    if run.reference.shape[0] == 0:
        raise Unsupported("an empty batch")


def propagate(run: Any, warn: Callable[[int], None]) -> Any:
    """Run a validated ``propagate_z_hard`` call with the compiled extension.

    Raises :class:`Unsupported` before any work if the run cannot be translated.
    Calculations use double precision; results have the input's type and device.
    """
    _check_installed(run)
    state = run.reference
    values = _Translation(state.shape[0], gradients=False)
    for value, what in ((state, "the initial state"), (run.time, "the start time")):
        values.constant(value, what)
    plan, intervals = _plan(run, values)
    out = _rust.propagate(_array(state), _array(run.time), plan)

    def tensor(value: np.ndarray, dtype: Any = state.dtype) -> Any:
        return _tensor(value, state, dtype)

    samples = []
    for rows, states, times in out["samples"]:
        rows = tensor(rows, torch.int64)
        samples.append((tensor(states), tensor(times), run.particle_ids[rows], rows))
    planes = [state[0, 2]] + [
        interval.target for interval in intervals if interval.key in run.output_keys
    ]
    reports = []
    for interval, (alive, steps) in zip(intervals, out["progress"]):
        interval.steps = steps
        reports.append(interval.report() if alive else interval.skipped_report())
    kind = tensor(out["kind"], torch.int8)
    lost_states = tensor(out["lost_states"])
    warn(int((out["kind"] == 3).sum()))
    final_state, final_time, final_ids, final_rows = samples[-1]
    return d.HardSimulationResult(
        final_state=final_state,
        final_time=final_time,
        particle_ids=final_ids,
        source_particle_ids=run.particle_ids,
        hard_survival=kind == 0,
        rejection_kind=kind,
        rejection_index=tensor(out["index"], torch.int64),
        rejection_z=lost_states[:, 2].clone(),
        rejection_time=tensor(out["lost_times"]),
        rejection_state=lost_states,
        final_source_indices=final_rows,
        sampled_z=torch.stack(planes),
        sampled_states=tuple(sample[0] for sample in samples),
        sampled_times=tuple(sample[1] for sample in samples),
        sampled_particle_ids=tuple(sample[2] for sample in samples),
        sampled_source_indices=tuple(sample[3] for sample in samples),
        integration_report=run.report(reports, "rust"),
        aperture_names=d._geometry_names(run.apertures),
        volume_names=d._geometry_names(run.volumes),
    )


class _Smooth(torch.autograd.Function):
    """``propagate_z`` as one step of the autograd graph, in double precision.

    ``shared`` holds the parameters that need a gradient and ``own`` those with a
    value per particle, shaped ``[N, slots]``. Their values are already in the plan.
    """

    @staticmethod
    def forward(ctx, state, time, shared, own, job):
        out = job["out"] = _rust.propagate_smooth(_array(state), _array(time), job["plan"])
        # Not the job itself, because the graph would then keep all outputs alive
        ctx.walk = {
            **{key: job[key] for key in ("plan", "needed", "indices")},
            **{key: out[key] for key in ("sizes", "diverged_at")},
        }
        ctx.save_for_backward(state, time)
        return tuple(_tensor(out[key], state) for key in ("states", "times", "weights"))

    @staticmethod
    def backward(ctx, by_states, by_times, by_weights):
        if torch.is_grad_enabled():
            raise RuntimeError(
                "the compiled backend has no second derivatives (create_graph=True); "
                "call propagate_z with backend='torch'"
            )
        given = (by_states, by_times, by_weights, *ctx.saved_tensors)
        if any(_is_batched(value) for value in given):
            # Gradients of several losses at once; PyTorch calls the operator for each
            key = next(_keys)
            _walks[key] = ctx.walk
            try:
                gradients = _pull_operator(*given, key)
            finally:
                del _walks[key]
        else:
            gradients = _pull(*given, ctx.walk)
        return (*(
            value if needed else None
            for value, needed in zip(gradients, ctx.needs_input_grad)
        ), None)


def _is_batched(value: Any) -> bool:
    functorch = torch._C._functorch
    return functorch.is_batchedtensor(value) or functorch.is_legacy_batchedtensor(value)


def _pull(by_states: Any, by_times: Any, by_weights: Any, state: Any, time: Any, walk: Any) -> tuple:
    """Gradients by the state, time, shared and own parameters of ``_Smooth``."""
    on_state, on_time, on_shared, on_own = _rust.pull_smooth(
        _array(state), _array(time), walk["plan"], walk["needed"], walk["sizes"],
        walk["diverged_at"], _array(by_states.reshape(len(by_states), -1)),
        _array(by_times), _array(by_weights),
    )
    gradients = (on_state, on_time, on_shared[walk["indices"]], on_own)
    return tuple(_tensor(value, state) for value in gradients)


# An operator only takes tensors and numbers, so it finds the rest by its key
_walks: Dict[int, Dict[str, Any]] = {}
_keys = itertools.count()


@torch.library.custom_op("centrex_trajectories::pull_smooth", mutates_args=())
def _pull_operator(
    by_states: torch.Tensor, by_times: torch.Tensor, by_weights: torch.Tensor,
    state: torch.Tensor, time: torch.Tensor, key: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _pull(by_states, by_times, by_weights, state, time, _walks[key])


@_pull_operator.register_vmap
def _pull_batched(info: Any, in_dims: tuple, *inputs: Any) -> tuple:
    results = [
        _pull_operator(*(
            value if dim is None else value.select(dim, index)
            for value, dim in zip(inputs, in_dims)
        ))
        for index in range(info.batch_size)
    ]
    return tuple(torch.stack(values) for values in zip(*results)), (0, 0, 0, 0)


def propagate_smooth(
    run: Any, smooth_width: Any, record_path: bool, warn: Callable[[int], None]
) -> Any:
    """Run a validated ``propagate_z`` call with the compiled extension.

    Like :func:`propagate`, but with gradients in reverse mode. The extension
    computes them by going through the steps backwards.
    """
    _check_installed(run)
    state = run.reference
    count = state.shape[0]
    _refuse(state, "the initial state")
    _refuse(run.time, "the start time")
    values = _Translation(count, gradients=True)
    width = float(values.constant(smooth_width, "smooth_width"))
    plan, intervals = _plan(run, values)
    plan.update(smooth_width=width, record_path=bool(record_path), own_parameters=len(values.own))
    if record_path:
        for item, interval in zip(plan["intervals"], intervals):
            item["steps"] = interval.scheduled_steps
    needed = np.zeros(values.size, dtype=bool)
    needed[values.indices] = True
    empty = torch.zeros(0, dtype=torch.float64)
    job = {"plan": plan, "indices": values.indices, "needed": needed.tolist()}
    states, times, weights = _Smooth.apply(
        _to_double(state), _to_double(run.time),
        torch.cat(values.tensors) if values.tensors else empty,
        torch.stack(values.own, dim=1) if values.own else empty.reshape(0, 0),
        job,
    )
    states, times, weights = (
        value.to(device=state.device, dtype=state.dtype) for value in (states, times, weights)
    )
    out = job.pop("out")
    hard = _tensor(out["hard"], state, torch.bool)
    for interval, steps in zip(intervals, out["steps"]):
        interval.steps = steps
    warn(out["warned"])
    return d.SimulationResult(
        final_state=states[-1],
        final_time=times[-1],
        particle_ids=run.particle_ids,
        hard_survival=hard[-1],
        smooth_survival=weights[-1],
        sampled_z=states[:, 0, 2],
        sampled_states=states,
        sampled_times=times,
        sampled_hard_survival=hard,
        sampled_smooth_survival=weights,
        integration_report=run.report([interval.report() for interval in intervals], "rust"),
        diverged=_tensor(out["diverged_at"] != np.iinfo(np.uint32).max, state, torch.bool),
    )
