"""Production-scale synthetic laser-trace fit on the collision benchmark line.

The source, aperture, transport bore, COMSOL-fit polynomial lens, lens bore,
and 1 m endpoint match ``benchmarks/run_pruning_benchmark.py``. Global gravity
is explicit; recognized constant acceleration propagates exactly outside the
active lens segment, where RK4 integrates the COMSOL-fit force. A fixed seeded
ensemble generates its own synthetic target; the same particles are replayed
in two passes per optimizer iteration so exact gradients of the additive trace
loss are accumulated while retaining only one chunk's RK graph at a time.

Example smoke run from the repository root::

    python Examples/inverse/production_scale_laser_fit.py --particles 256 --chunk-size 64 --steps 16 --iterations 3 --device cpu

The default is one million particles. Full-scale runs are intentionally not
started automatically by this script's development smoke checks.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from centrex_trajectories.beamline_objects import (
    ElectrostaticLensPolynomial,
    lens_coeffs_default,
)
from centrex_trajectories.differentiable import (
    Bore,
    CircularAperture,
    DoubleRichardsProfile,
    Gravity,
    PolynomialElectrostaticLens,
    Segment,
    propagate_z,
    propagate_z_hard,
)
from centrex_trajectories.particles import TlF
from centrex_trajectories.polynomials import Polynomial2D
from centrex_trajectories.utils import double_richards_symmetric

try:  # Support both direct-script and package-style execution.
    from .chunked_laser_fit import two_pass_additive_objective
    from .laser_scan_adapter import laser_height_traces
except ImportError:  # pragma: no cover - exercised by direct script execution
    from chunked_laser_fit import two_pass_additive_objective
    from laser_scan_adapter import laser_height_traces


SEED = 20260926
Z_STOP = 1.0
APERTURE_Z = 0.10
LENS_START = 0.25
LENS_STOP = 0.75
TRUE_VOLTAGE_V = 30_000.0
LENS_BORE_RADIUS_M = 0.022225
TRANSPORT_BORE_START = 0.12
TRANSPORT_BORE_STOP = 0.22
TRANSPORT_BORE_RADIUS_M = 0.0042
STEPS = 128
APERTURE_RADII_M = {"severe": 0.0045, "mild": 0.018}
SOURCE_SIGMAS_M = {"severe": 0.008, "mild": 0.001}
PROFILE_PARAMETERS = {
    "c1": -0.2772285477882198,
    "c2": 0.2772285477882198,
    "y0": 0.0,
    "dy": 1.0,
    "Q": 0.17549989486349324,
    "B": 199.16917527732758,
    "nu": 3.3589614392622846,
}


class BoreLimitedForce:
    """Keep the fitted field evaluation inside its COMSOL-valid clear bore."""

    def __init__(self, inner_force: Any, radius: float):
        self.inner_force = inner_force
        self.radius = radius

    def acceleration(self, time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        in_bore = torch.linalg.vector_norm(state[:, :2], dim=1) < self.radius
        safe_xy = torch.where(in_bore[:, None], state[:, :2], torch.zeros_like(state[:, :2]))
        safe_state = torch.cat((safe_xy, state[:, 2:]), dim=1)
        acceleration = self.inner_force.acceleration(time, safe_state)
        return torch.where(in_bore[:, None], acceleration, torch.zeros_like(acceleration))


def make_physics(voltage: torch.Tensor):
    """Build the same legacy-mapped COMSOL force used by the pruning benchmark."""
    lens_middle = (LENS_START + LENS_STOP) / 2
    legacy_profile = lambda z: double_richards_symmetric(z, **PROFILE_PARAMETERS)
    legacy_lens = ElectrostaticLensPolynomial(
        "benchmark COMSOL-fit polynomial lens",
        [],
        LENS_START,
        LENS_STOP,
        TRUE_VOLTAGE_V,
        LENS_BORE_RADIUS_M,
        potential_xy=Polynomial2D(kx=6, ky=6, coeffs=lens_coeffs_default),
        potential_z=lambda z: legacy_profile(z - lens_middle),
    )
    profile = DoubleRichardsProfile(**PROFILE_PARAMETERS)
    force = PolynomialElectrostaticLens.from_legacy(
        legacy_lens,
        mass=float(TlF().mass),
        potential_z=lambda z: profile(z - lens_middle),
        potential_z_derivative=lambda z: profile.derivative(z - lens_middle),
        legacy_force="fast",
    )
    force.voltage = voltage
    return BoreLimitedForce(force, LENS_BORE_RADIUS_M)


def make_source(count: int, seed: int, severity: str, dtype: torch.dtype) -> torch.Tensor:
    """Reproduce the benchmark's NumPy source draws exactly."""
    rng = np.random.default_rng(seed)
    source = np.empty((count, 6), dtype=np.float64)
    source[:, :2] = rng.normal(scale=SOURCE_SIGMAS_M[severity], size=(count, 2))
    source[:, 2] = 0.0
    source[:, 3:5] = rng.normal(scale=0.50, size=(count, 2))
    source[:, 5] = rng.uniform(120.0, 180.0, size=count)
    return torch.as_tensor(source, dtype=dtype)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=1_000_000)
    parser.add_argument("--chunk-size", type=int, default=16_384,
                        help="particles per replay chunk (default 16384; reduce to lower GPU memory use)")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--collision-detection", choices=("events", "nodes"), default="events")
    parser.add_argument("--collision-substeps", type=int, default=8)
    parser.add_argument(
        "--iterations", type=int, default=2,
        help="Adam updates (default 2 for a practical million-particle benchmark; increase for convergence)",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--held-out-seed", type=int, default=None,
                        help="optional independent source seed for post-fit soft validation")
    parser.add_argument("--severity", choices=("severe", "mild"), default="mild")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--smooth-width", type=float, default=2.5e-4,
                        help="soft aperture/bore edge width in metres")
    parser.add_argument("--laser-edge-width", type=float, default=2.5e-4,
                        help="soft laser footprint edge width in metres")
    parser.add_argument("--time-edge-width", type=float, default=2.0e-5,
                        help="Gaussian-CDF time-bin edge width in seconds")
    parser.add_argument("--scan-heights-mm", type=float, nargs="+",
                        default=(-3.0, -1.5, 0.0, 1.5, 3.0))
    parser.add_argument("--time-range-ms", type=float, nargs=2, default=(5.0, 9.0))
    parser.add_argument("--time-bins", type=int, default=16)
    parser.add_argument("--footprint-x-mm", type=float, default=4.0)
    parser.add_argument("--footprint-y-mm", type=float, default=1.0)
    parser.add_argument("--gradient-check-particles", type=int, default=1024)
    parser.add_argument("--skip-gradient-check", action="store_true",
                        help="skip the small central-difference/parity preflight")
    parser.add_argument("--true-y-offset-mm", type=float, default=0.7)
    parser.add_argument("--initial-y-offset-mm", type=float, default=-0.3)
    parser.add_argument("--initial-voltage-ratio", type=float, default=0.80)
    parser.add_argument("--hard-validation", action="store_true",
                        help="also compare hard-pruned traces/survivors at truth and fitted parameters")
    parser.add_argument("--output", type=Path, default=None,
                        help="optional JSON output path; JSON is always printed to stdout")
    args = parser.parse_args()
    for name in ("particles", "chunk_size", "steps", "iterations", "time_bins", "gradient_check_particles", "collision_substeps"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.learning_rate <= 0 or min(args.smooth_width, args.laser_edge_width, args.time_edge_width) <= 0:
        parser.error("learning rate and all smoothing widths must be positive")
    if not 0.2 <= args.initial_voltage_ratio <= 1.8:
        parser.error("--initial-voltage-ratio must be between 0.2 and 1.8")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    return args


def build_context(args: argparse.Namespace, device: torch.device, dtype: torch.dtype):
    heights = torch.tensor(args.scan_heights_mm, device=device, dtype=dtype) * 1e-3
    t0, t1 = args.time_range_ms
    edges = torch.linspace(t0 * 1e-3, t1 * 1e-3, args.time_bins + 1, device=device, dtype=dtype)
    aperture = CircularAperture(APERTURE_Z, APERTURE_RADII_M[args.severity])
    volumes = (
        Bore(0.0, 0.0, TRANSPORT_BORE_START, TRANSPORT_BORE_STOP, TRANSPORT_BORE_RADIUS_M),
        Bore(0.0, 0.0, LENS_START, LENS_STOP, LENS_BORE_RADIUS_M),
    )
    return heights, edges, aperture, volumes


def trace_chunk(
    source: torch.Tensor,
    y_offset_mm: torch.Tensor,
    voltage_ratio: torch.Tensor,
    *,
    args: argparse.Namespace,
    heights: torch.Tensor,
    edges: torch.Tensor,
    aperture: Any,
    volumes: Sequence[Any],
    smooth: bool = True,
    return_survivors: bool = False,
):
    initial = source.clone()
    initial[:, 1] = initial[:, 1] + y_offset_mm * 1e-3
    voltage = voltage_ratio * TRUE_VOLTAGE_V
    force = make_physics(voltage)
    propagate = propagate_z if smooth else propagate_z_hard
    propagation_args = dict(
        n_steps=args.steps,
        forces=(Gravity((0.0, -9.81, 0.0)), Segment(LENS_START, LENS_STOP, force)),
        apertures=(aperture,),
        volumes=volumes,
        collision_detection=args.collision_detection,
        collision_substeps=args.collision_substeps,
    )
    if smooth:
        result = propagate(initial, Z_STOP, smooth_width=args.smooth_width, **propagation_args)
    else:
        result = propagate(initial, Z_STOP, **propagation_args)
    if smooth:
        survival = result.smooth_survival
    else:
        # Hard propagation has already compacted the rows to survivors.
        survival = None
    scan = laser_height_traces(
        result.final_state,
        result.final_time,
        heights,
        edges,
        footprint_width_x=args.footprint_x_mm * 1e-3,
        footprint_width_y=args.footprint_y_mm * 1e-3,
        survival_weight=survival,
        smooth=smooth,
        spatial_edge_width=args.laser_edge_width,
        time_edge_width=args.time_edge_width,
    )
    if return_survivors:
        return scan["traces"], int(result.final_state.shape[0])
    return scan["traces"]


def chunks_of(source: torch.Tensor, size: int) -> tuple[torch.Tensor, ...]:
    return tuple(source.split(size))


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak_rss_bytes() -> int | None:
    """Return process peak resident memory using only platform standard APIs."""
    if sys.platform == "win32":
        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        get_info = psapi.GetProcessMemoryInfo
        get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ProcessMemoryCounters), ctypes.c_ulong]
        get_info.restype = ctypes.c_int
        if get_info(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return int(counters.PeakWorkingSetSize)
        return None
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
    return None


def timed_objective(chunks, predict, loss_fn, parameters):
    sync(chunks[0].device)
    start = time.perf_counter()
    result = two_pass_additive_objective(chunks, predict, loss_fn, parameters)
    sync(chunks[0].device)
    return result, time.perf_counter() - start


def predict_additive(chunks, predict):
    """Build an additive trace without retaining propagation graphs."""
    total = None
    with torch.no_grad():
        for chunk in chunks:
            contribution = predict(chunk)
            total = contribution.clone() if total is None else total + contribution
    if total is None:
        raise ValueError("chunks must not be empty")
    return total.detach()


def timed_prediction(chunks, predict, loss_fn):
    sync(chunks[0].device)
    start = time.perf_counter()
    prediction = predict_additive(chunks, predict)
    loss = loss_fn(prediction).detach()
    sync(chunks[0].device)
    return prediction, loss, time.perf_counter() - start


def git_metadata() -> dict[str, Any]:
    def git(*args: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", *args], stderr=subprocess.DEVNULL, text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = git("status", "--porcelain=v1") or ""
    return {
        "revision": git("rev-parse", "HEAD"),
        "dirty": bool(status),
        "dirty_paths": [line[3:] for line in status.splitlines() if len(line) >= 4],
    }


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def repository_version() -> str | None:
    try:
        with Path("pyproject.toml").open("rb") as stream:
            return str(tomllib.load(stream)["project"]["version"])
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return None


def rmse_metrics(prediction: torch.Tensor, target: torch.Tensor, count: int) -> dict[str, float]:
    delta = prediction - target
    return {
        "trace_rmse_counts": float(torch.sqrt(torch.mean(delta.square())).detach().cpu()),
        "trace_rmse_per_10000_source_particles": float(
            torch.sqrt(torch.mean((delta * (10_000.0 / count)).square())).detach().cpu()
        ),
        "trace_relative_l2": float(
            (torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(target).clamp_min(1e-12)).detach().cpu()
        ),
    }


def run_gradient_check(args, device, dtype, source, heights, edges, aperture, volumes):
    """Check chunk replay against one batch and centered finite differences."""
    check_count = min(args.gradient_check_particles, source.shape[0])
    check_source = source[:check_count]
    check_chunks = chunks_of(check_source, max(1, min(args.chunk_size, check_count // 2 or 1)))
    check_scale = 10_000.0 / check_count
    truth_y = torch.tensor(args.true_y_offset_mm, device=device, dtype=dtype)
    truth_voltage = torch.tensor(1.0, device=device, dtype=dtype)
    initial_y = torch.tensor(args.initial_y_offset_mm, device=device, dtype=dtype)
    initial_voltage = torch.tensor(args.initial_voltage_ratio, device=device, dtype=dtype)
    with torch.no_grad():
        check_target = sum(
            trace_chunk(chunk, truth_y, truth_voltage, args=args, heights=heights,
                        edges=edges, aperture=aperture, volumes=volumes)
            for chunk in check_chunks
        )

    def evaluate_chunks(chunks, y_value, v_value):
        y_parameter = torch.nn.Parameter(torch.tensor(float(y_value), device=device, dtype=dtype))
        v_parameter = torch.nn.Parameter(torch.tensor(float(v_value), device=device, dtype=dtype))

        def predict(chunk):
            return trace_chunk(chunk, y_parameter, v_parameter, args=args, heights=heights,
                               edges=edges, aperture=aperture, volumes=volumes)

        def objective(trace):
            return ((trace - check_target) * check_scale).square().mean()

        evaluated = two_pass_additive_objective(chunks, predict, objective, (y_parameter, v_parameter))
        return evaluated, predict

    chunked, _ = evaluate_chunks(check_chunks, initial_y.item(), initial_voltage.item())
    one_batch, _ = evaluate_chunks((check_source,), initial_y.item(), initial_voltage.item())
    parameter_values = (initial_y.item(), initial_voltage.item())
    finite_difference = []
    for index, initial_step in enumerate((1e-3, 1e-4)):
        def scalar_loss(values):
            with torch.no_grad():
                trace = sum(
                    trace_chunk(chunk, torch.tensor(values[0], device=device, dtype=dtype),
                                torch.tensor(values[1], device=device, dtype=dtype),
                                args=args, heights=heights, edges=edges,
                                aperture=aperture, volumes=volumes)
                    for chunk in check_chunks
                )
            return float((((trace - check_target) * check_scale).square().mean()).cpu())

        autodiff = float(chunked.gradients[index].cpu())
        trials = []
        for refinement in range(4):
            step = initial_step / (10 ** refinement)
            plus = list(parameter_values)
            minus = list(parameter_values)
            plus[index] += step
            minus[index] -= step
            fd = (scalar_loss(plus) - scalar_loss(minus)) / (2 * step)
            relative_error = abs(autodiff - fd) / max(abs(autodiff), abs(fd), 1e-12)
            trials.append({"step": step, "central_finite_difference": fd,
                           "relative_error": relative_error})
            # Exact collision events can change which trajectory sets a
            # minimum margin over a wide finite-difference interval. A
            # smaller interval tests the local derivative at the fit point.
            if relative_error <= 1e-4:
                break
        finite_difference.append({
            "parameter": "source_y_offset_mm" if index == 0 else "lens_voltage_ratio",
            "step": step,
            "autodiff": autodiff,
            "central_finite_difference": fd,
            "absolute_error": abs(autodiff - fd),
            "relative_error": relative_error,
            "step_refinement_trials": trials,
        })

    parity = []
    for index, (chunked_grad, full_grad) in enumerate(zip(chunked.gradients, one_batch.gradients)):
        a, b = float(chunked_grad.cpu()), float(full_grad.cpu())
        parity.append({
            "parameter": "source_y_offset_mm" if index == 0 else "lens_voltage_ratio",
            "chunked_gradient": a,
            "one_batch_gradient": b,
            "absolute_error": abs(a - b),
            "relative_error": abs(a - b) / max(abs(a), abs(b), 1e-12),
        })
    check_errors = [entry["relative_error"] for entry in finite_difference]
    parity_errors = [entry["relative_error"] for entry in parity]
    return {
        "particles": check_count,
        "chunk_sizes": [int(chunk.shape[0]) for chunk in check_chunks],
        "chunked_vs_one_batch": {
            "loss_absolute_error": abs(float(chunked.loss.cpu()) - float(one_batch.loss.cpu())),
            "gradient_comparison": parity,
        },
        "centered_finite_difference": finite_difference,
        "finite": all(math.isfinite(float(value)) for entry in finite_difference
                       for value in (entry["autodiff"], entry["central_finite_difference"], entry["relative_error"]))
                  and all(math.isfinite(float(value)) for entry in parity
                          for value in (entry["chunked_gradient"], entry["one_batch_gradient"], entry["relative_error"])),
        "checks_pass": max(check_errors, default=0.0) <= 1e-4
                       and max(parity_errors, default=0.0) <= 1e-10,
        "finite_difference_uses_same_seeded_target": True,
    }


def main() -> None:
    args = parse_args()
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    train_source = make_source(args.particles, args.seed, args.severity, dtype).to(device)
    train_chunks = chunks_of(train_source, args.chunk_size)
    heights, edges, aperture, volumes = build_context(args, device, dtype)
    true_y = torch.tensor(args.true_y_offset_mm, device=device, dtype=dtype)
    true_voltage_ratio = torch.tensor(1.0, device=device, dtype=dtype)
    scale = 10_000.0 / args.particles

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    target_start = time.perf_counter()
    with torch.no_grad():
        target = sum(
            trace_chunk(
                chunk, true_y, true_voltage_ratio, args=args, heights=heights,
                edges=edges, aperture=aperture, volumes=volumes,
            )
            for chunk in train_chunks
        )
    sync(device)
    target_seconds = time.perf_counter() - target_start

    if args.skip_gradient_check:
        gradient_check = {"skipped": True}
        gradient_check_seconds = 0.0
    else:
        gradient_check_start = time.perf_counter()
        gradient_check = run_gradient_check(
            args, device, dtype, train_source, heights, edges, aperture, volumes
        )
        sync(device)
        gradient_check_seconds = time.perf_counter() - gradient_check_start
        if not gradient_check["checks_pass"]:
            raise RuntimeError("chunk/full-batch or centered finite-difference gradient check failed")

    y_fit = torch.nn.Parameter(torch.tensor(args.initial_y_offset_mm, device=device, dtype=dtype))
    voltage_fit = torch.nn.Parameter(torch.tensor(args.initial_voltage_ratio, device=device, dtype=dtype))
    parameters = (y_fit, voltage_fit)
    optimizer = torch.optim.Adam(parameters, lr=args.learning_rate)

    def predict(chunk):
        return trace_chunk(
            chunk, y_fit, voltage_fit, args=args, heights=heights,
            edges=edges, aperture=aperture, volumes=volumes,
        )

    def loss_from_total(trace):
        return ((trace - target) * scale).square().mean()

    initial_prediction, initial_loss, initial_seconds = timed_prediction(
        train_chunks, predict, loss_from_total
    )
    losses: list[float] = []
    iteration_seconds: list[float] = []
    for _ in range(args.iterations):
        optimizer.zero_grad(set_to_none=True)
        evaluated, elapsed = timed_objective(train_chunks, predict, loss_from_total, parameters)
        if any(not torch.isfinite(gradient).all().item() for gradient in evaluated.gradients):
            raise FloatingPointError(
                "non-finite chunked inverse-fit gradient; inspect the COMSOL force gradient check"
            )
        y_fit.grad = evaluated.gradients[0]
        voltage_fit.grad = evaluated.gradients[1]
        optimizer.step()
        with torch.no_grad():
            y_fit.clamp_(-5.0, 5.0)
            voltage_fit.clamp_(0.2, 1.8)
        iteration_seconds.append(elapsed)
        losses.append(float(evaluated.loss.cpu()))

    final_prediction, final_loss, final_seconds = timed_prediction(
        train_chunks, predict, loss_from_total
    )
    fit_peak_allocated = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    fit_peak_reserved = int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None

    held_out_metrics = None
    held_out_target_seconds = None
    held_out_seconds = None
    if args.held_out_seed is not None:
        held_source = make_source(args.particles, args.held_out_seed, args.severity, dtype).to(device)
        held_chunks = chunks_of(held_source, args.chunk_size)
        sync(device)
        held_target_start = time.perf_counter()
        with torch.no_grad():
            held_target = sum(
                trace_chunk(
                    chunk, true_y, true_voltage_ratio, args=args, heights=heights,
                    edges=edges, aperture=aperture, volumes=volumes,
                )
                for chunk in held_chunks
            )
        sync(device)
        held_out_target_seconds = time.perf_counter() - held_target_start
        sync(device)
        held_start = time.perf_counter()
        with torch.no_grad():
            held_fit = sum((predict(chunk) for chunk in held_chunks))
        sync(device)
        held_out_seconds = time.perf_counter() - held_start
        held_out_metrics = rmse_metrics(held_fit, held_target, args.particles)

    hard_validation = None
    hard_seconds = None
    hard_peak_allocated = None
    hard_peak_reserved = None
    if args.hard_validation:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        hard_start = time.perf_counter()
        with torch.no_grad():
            truth_hard_parts = [
                trace_chunk(
                    chunk, true_y, true_voltage_ratio, args=args, heights=heights,
                    edges=edges, aperture=aperture, volumes=volumes, smooth=False,
                    return_survivors=True,
                )
                for chunk in train_chunks
            ]
            fit_hard_parts = [
                trace_chunk(
                    chunk, y_fit, voltage_fit, args=args, heights=heights,
                    edges=edges, aperture=aperture, volumes=volumes, smooth=False,
                    return_survivors=True,
                )
                for chunk in train_chunks
            ]
            truth_hard = sum(part[0] for part in truth_hard_parts)
            fit_hard = sum(part[0] for part in fit_hard_parts)
        sync(device)
        hard_seconds = time.perf_counter() - hard_start
        hard_peak_allocated = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        hard_peak_reserved = int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None
        hard_validation = {
            "truth_hard_survivor_count": sum(part[1] for part in truth_hard_parts),
            "fit_hard_survivor_count": sum(part[1] for part in fit_hard_parts),
            "hard_trace_metrics_fit_vs_truth": rmse_metrics(fit_hard, truth_hard, args.particles),
            "truth_hard_trace_counts": truth_hard.detach().cpu().tolist(),
            "fit_hard_trace_counts": fit_hard.detach().cpu().tolist(),
        }

    result: dict[str, Any] = {
        "schema_version": 1,
        "benchmark": "two-pass chunked inverse fit of additive laser height/time traces",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_version": torch.version.cuda,
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "numpy": np.__version__,
            "installed_distribution_version": package_version("centrex-trajectories"),
            "project_version": repository_version(),
            "git": git_metadata(),
        },
        "configuration": {
            "particles": args.particles,
            "chunk_size": args.chunk_size,
            "chunks": len(train_chunks),
            "steps": args.steps,
            "dense_propagation_mode": "exact constant acceleration outside active force segments; RK4 inside lens segment",
            "hard_propagation_mode": "exact constant acceleration outside active force segments; RK4 inside lens segment",
            "gravity_m_s2": [0.0, -9.81, 0.0],
            "collision_detection": args.collision_detection,
            "collision_substeps": args.collision_substeps,
            "iterations": args.iterations,
            "optimizer": "Adam",
            "learning_rate": args.learning_rate,
            "voltage_ratio_bounds": [0.2, 1.8],
            "source_y_offset_bounds_mm": [-5.0, 5.0],
            "loss": "mean squared error of trace counts scaled by (10000 / source particle count)",
            "loss_scale": scale,
            "gradient_check_particles": gradient_check.get("particles"),
            "seed": args.seed,
            "held_out_seed": args.held_out_seed,
            "severity": args.severity,
            "dtype": args.dtype,
            "endpoint_z_m": Z_STOP,
            "scan_heights_mm": list(args.scan_heights_mm),
            "time_range_ms": list(args.time_range_ms),
            "time_bins": args.time_bins,
            "smooth_width_m": args.smooth_width,
            "laser_edge_width_m": args.laser_edge_width,
            "time_edge_width_s": args.time_edge_width,
            "footprint_width_x_mm": args.footprint_x_mm,
            "footprint_width_y_mm": args.footprint_y_mm,
            "hard_validation_enabled": args.hard_validation,
        },
        "fit": {
            "parameters": {
                "source_y_offset_mm": {
                    "truth": args.true_y_offset_mm,
                    "initial": args.initial_y_offset_mm,
                    "fitted": float(y_fit.detach().cpu()),
                },
                "lens_voltage_V": {
                    "truth": TRUE_VOLTAGE_V,
                    "initial": args.initial_voltage_ratio * TRUE_VOLTAGE_V,
                    "fitted": float((voltage_fit.detach() * TRUE_VOLTAGE_V).cpu()),
                },
            },
            "initial_loss": float(initial_loss.cpu()),
            "final_loss": float(final_loss.cpu()),
            "loss_history_before_each_optimizer_update": losses,
            "training_trace_metrics_initial": rmse_metrics(initial_prediction, target, args.particles),
            "training_trace_metrics_final": rmse_metrics(final_prediction, target, args.particles),
            "training_trace_by_height_time_bin_truth": target.detach().cpu().tolist(),
            "training_trace_by_height_time_bin_initial": initial_prediction.detach().cpu().tolist(),
            "training_trace_by_height_time_bin_fitted": final_prediction.detach().cpu().tolist(),
        },
        "timing_seconds": {
            "synthetic_target": target_seconds,
            "gradient_check": gradient_check_seconds,
            "initial_forward_only_objective": initial_seconds,
            "optimizer_two_pass_objectives": iteration_seconds,
            "final_forward_only_objective": final_seconds,
            "held_out_validation": held_out_seconds,
            "held_out_target_generation": held_out_target_seconds,
            "hard_validation": hard_seconds,
            "total": target_seconds + gradient_check_seconds + initial_seconds + sum(iteration_seconds) + final_seconds
                    + (held_out_target_seconds or 0.0) + (held_out_seconds or 0.0) + (hard_seconds or 0.0),
        },
        "memory_bytes": {
            "peak_cuda_allocated": fit_peak_allocated,
            "peak_cuda_reserved": fit_peak_reserved,
            "hard_validation_peak_cuda_allocated": hard_peak_allocated,
            "hard_validation_peak_cuda_reserved": hard_peak_reserved,
            "cpu_peak_rss": peak_rss_bytes(),
        },
        "held_out_validation": held_out_metrics,
        "gradient_check": gradient_check,
        "hard_validation": hard_validation,
        "physics": {
            "model": "benchmark COMSOL-fit TlF PolynomialElectrostaticLens, legacy fast force",
            "force_geometry": "lens segment z=[0.25,0.75] m; finite lens bore radius 22.225 mm",
            "gravity": {"acceleration_m_s2": [0.0, -9.81, 0.0], "scope": "global"},
            "dense_propagation": "exact constant-acceleration propagation outside the lens segment; RK4 only inside the active lens segment",
            "hard_propagation": "exact constant-acceleration propagation outside the lens segment; RK4 only inside the active lens segment",
            "transport_bore": {"z_bounds_m": [TRANSPORT_BORE_START, TRANSPORT_BORE_STOP], "radius_m": TRANSPORT_BORE_RADIUS_M},
            "early_aperture": {"z_m": APERTURE_Z, "radius_m": APERTURE_RADII_M[args.severity]},
            "source": "benchmark seed/severity; x/y Gaussian, vx/vy Gaussian sigma 0.50 m/s, vz uniform 120–180 m/s",
            "target_and_fit_source": "same deterministic source rows; exact additive trace gradients recomputed in two chunk passes",
        },
    }
    payload = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
