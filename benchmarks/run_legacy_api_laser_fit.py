"""Fit synthetic laser traces with the legacy per-particle SciPy API.

The default is a 10k-particle CPU warm start. Use ``--particles 1000000`` for
the full refinement after reviewing expected runtime. The legacy path uses the
same seeded source, lens, apertures, scan heights, and time bins as
``Examples/inverse/production_scale_laser_fit.py`` but hard acceptance and
eight joblib SciPy RK45 workers.

Requires the old API, removed in 0.6.0. Run it in an environment with
``centrex-trajectories==0.4.2`` and joblib, not with the current package.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .run_pruning_benchmark import (
        APERTURE_RADII, APERTURE_Z, BORE_RADIUS, LENS_START, LENS_STOP,
        PROFILE_PARAMETERS, SEED, SOURCE_SIGMAS, TRANSPORT_BORE_RADIUS,
        TRANSPORT_BORE_START, TRANSPORT_BORE_STOP, VOLTAGE, Z_STOP,
        _initial_states,
    )
except ImportError:  # direct script execution from the repository root
    from run_pruning_benchmark import (
        APERTURE_RADII, APERTURE_Z, BORE_RADIUS, LENS_START, LENS_STOP,
        PROFILE_PARAMETERS, SEED, SOURCE_SIGMAS, TRANSPORT_BORE_RADIUS,
        TRANSPORT_BORE_START, TRANSPORT_BORE_STOP, VOLTAGE, Z_STOP,
        _initial_states,
    )


DEFAULT_PARTICLES = 10_000
DEFAULT_WORKERS = 8
DEFAULT_CHUNK_SIZE = 10_000
TRUE_Y_OFFSET_MM = 0.7
INITIAL_Y_OFFSET_MM = -0.3
INITIAL_VOLTAGE_RATIO = 0.80
SCAN_HEIGHTS_MM = (-3.0, -1.5, 0.0, 1.5, 3.0)
TIME_RANGE_MS = (5.0, 9.0)
TIME_BINS = 16
FOOTPRINT_X_MM = 4.0
FOOTPRINT_Y_MM = 1.0


class RadiusCollisionEvent:
    terminal = True

    def __init__(self, radius: float):
        self.radius_squared = radius * radius

    def __call__(self, _time: float, state: np.ndarray) -> float:
        return float(state[0] * state[0] + state[1] * state[1] - self.radius_squared)


class BoreLimitedLegacyForce:
    """Zero force outside the fitted lens bore, matching the tensor example."""

    def __init__(self, lens: Any, radius: float):
        self.lens = lens
        self.radius_squared = radius * radius

    def __call__(self, time: float, x: float, y: float, z: float):
        if x * x + y * y < self.radius_squared:
            return self.lens.force_fast_scalar(time, x, y, z)
        return 0.0, 0.0, 0.0


def _environment() -> dict[str, Any]:
    try:
        with Path("pyproject.toml").open("rb") as f:
            project_version = tomllib.load(f)["project"]["version"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        project_version = None
    try:
        scipy_version = importlib.metadata.version("scipy")
    except importlib.metadata.PackageNotFoundError:
        scipy_version = None
    try:
        joblib_version = importlib.metadata.version("joblib")
    except importlib.metadata.PackageNotFoundError:
        joblib_version = None
    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "project_version": project_version,
        "numpy": np.__version__,
        "scipy": scipy_version,
        "joblib": joblib_version,
        "git": _git_metadata(),
    }


def _peak_rss_bytes() -> int | None:
    if sys.platform == "win32":
        import ctypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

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
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(usage if sys.platform == "darwin" else usage * 1024)
    except (ImportError, AttributeError):
        return None


def _git_metadata() -> dict[str, Any]:
    def run(*args: str, binary: bool = False):
        try:
            value = subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL)
            return value if binary else value.decode("utf-8", errors="replace").strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = run("status", "--porcelain=v1", "-z", binary=True) or b""
    paths = [entry[3:].decode("utf-8", errors="replace") for entry in status.split(b"\0") if len(entry) >= 4]
    return {"revision": run("rev-parse", "HEAD"), "dirty": bool(status), "dirty_paths": paths}


def _build_legacy_lens():
    from functools import partial
    from centrex_trajectories.beamline_objects import ElectrostaticLensPolynomial, lens_coeffs_default
    from centrex_trajectories.particles import TlF
    from centrex_trajectories.polynomials import Polynomial2D
    from centrex_trajectories.utils import double_richards_symmetric

    middle = (LENS_START + LENS_STOP) / 2
    profile = partial(double_richards_symmetric, **PROFILE_PARAMETERS)
    lens = ElectrostaticLensPolynomial(
        "legacy API synthetic laser fit", [], LENS_START, LENS_STOP, VOLTAGE,
        BORE_RADIUS,
        potential_xy=Polynomial2D(kx=6, ky=6, coeffs=lens_coeffs_default),
        potential_z=lambda z: profile(z - middle),
    )
    return lens, float(TlF().mass)


def _drift(states: np.ndarray, times: np.ndarray, z0: float, z1: float) -> None:
    delta_t = (z1 - z0) / states[:, 5]
    states[:, 0] += states[:, 3] * delta_t
    states[:, 1] += states[:, 4] * delta_t
    states[:, 2] = z1
    times += delta_t


def _trace_hard(states: np.ndarray, times: np.ndarray, heights: np.ndarray,
                edges: np.ndarray) -> np.ndarray:
    traces = np.zeros((heights.size, edges.size - 1), dtype=np.float64)
    half_x = FOOTPRINT_X_MM * 0.5e-3
    half_y = FOOTPRINT_Y_MM * 0.5e-3
    for index, height in enumerate(heights):
        visible = ((np.abs(states[:, 0]) <= half_x)
                   & (np.abs(states[:, 1] - height) <= half_y)
                   & (times >= edges[0]) & (times < edges[-1]))
        traces[index], _ = np.histogram(times[visible], bins=edges)
    return traces


def evaluate_legacy_forward(
    source: np.ndarray,
    y_offset_mm: float,
    voltage_v: float,
    parallel: Any,
    lens: Any,
    mass: float,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    severity: str = "mild",
    scan_heights_mm: tuple[float, ...] = SCAN_HEIGHTS_MM,
    time_range_ms: tuple[float, float] = TIME_RANGE_MS,
    time_bins: int = TIME_BINS,
) -> dict[str, Any]:
    """Run one hard legacy forward pass and return traces plus final states/times.

    The returned state/time arrays contain particles reaching z=1 m after the
    early aperture, transport bore, and lens bore. This reusable entry point is
    also suitable for comparing trace counts with the tensor hard path.
    """
    from joblib import delayed
    from centrex_trajectories.data_structures import Coordinates, Force, Velocities
    from centrex_trajectories.propagation_ode import solve_ode

    lens.V = float(voltage_v)
    force = BoreLimitedLegacyForce(lens, BORE_RADIUS)
    event = RadiusCollisionEvent(BORE_RADIUS)
    survivors: list[np.ndarray] = []
    survivor_times: list[np.ndarray] = []
    survivor_ids: list[np.ndarray] = []
    counts = {"input": int(source.shape[0]), "rejected_at_aperture": 0,
              "rejected_at_transport_bore": 0, "rejected_at_lens_bore": 0}

    for first in range(0, source.shape[0], chunk_size):
        last = min(first + chunk_size, source.shape[0])
        block = source[first:last].copy()
        block[:, 1] += y_offset_mm * 1e-3
        block_times = np.zeros(block.shape[0], dtype=np.float64)
        block_ids = np.arange(first, last, dtype=np.int64)
        _drift(block, block_times, 0.0, APERTURE_Z)
        ok = block[:, 0] ** 2 + block[:, 1] ** 2 <= APERTURE_RADII[severity] ** 2
        counts["rejected_at_aperture"] += int((~ok).sum())
        block, block_times, block_ids = block[ok], block_times[ok], block_ids[ok]
        if not len(block):
            continue

        _drift(block, block_times, APERTURE_Z, TRANSPORT_BORE_START)
        entry = block[:, 0] ** 2 + block[:, 1] ** 2 <= TRANSPORT_BORE_RADIUS ** 2
        _drift(block, block_times, TRANSPORT_BORE_START, TRANSPORT_BORE_STOP)
        exit_ok = block[:, 0] ** 2 + block[:, 1] ** 2 <= TRANSPORT_BORE_RADIUS ** 2
        ok = entry & exit_ok
        counts["rejected_at_transport_bore"] += int((~ok).sum())
        block, block_times, block_ids = block[ok], block_times[ok], block_ids[ok]
        if not len(block):
            continue

        _drift(block, block_times, TRANSPORT_BORE_STOP, LENS_START)
        ok = block[:, 0] ** 2 + block[:, 1] ** 2 <= BORE_RADIUS ** 2
        counts["rejected_at_lens_bore"] += int((~ok).sum())
        block, block_times, block_ids = block[ok], block_times[ok], block_ids[ok]
        if not len(block):
            continue

        results = parallel(
            delayed(solve_ode)(float(t), Coordinates(*map(float, s[:3])),
                               Velocities(*map(float, s[3:])), LENS_STOP, mass,
                               force, Force(0.0, 0.0, 0.0), [event])
            for t, s in zip(block_times, block)
        )
        endpoints = []
        end_times = []
        end_ids = []
        for particle_id, result in zip(block_ids, results):
            if np.isclose(result.y[2, -1], LENS_STOP, rtol=0.0, atol=1e-10):
                endpoints.append(result.y[:, -1])
                end_times.append(result.t[-1])
                end_ids.append(particle_id)
            else:
                counts["rejected_at_lens_bore"] += 1
        if not endpoints:
            continue
        block = np.asarray(endpoints, dtype=np.float64)
        block_times = np.asarray(end_times, dtype=np.float64)
        _drift(block, block_times, LENS_STOP, Z_STOP)
        survivors.append(block)
        survivor_times.append(block_times)
        survivor_ids.append(np.asarray(end_ids, dtype=np.int64))
    states = np.concatenate(survivors) if survivors else np.empty((0, 6), dtype=np.float64)
    times = np.concatenate(survivor_times) if survivor_times else np.empty((0,), dtype=np.float64)
    ids = np.concatenate(survivor_ids) if survivor_ids else np.empty((0,), dtype=np.int64)
    counts["hard_survivors"] = int(states.shape[0])
    heights = np.asarray(scan_heights_mm, dtype=np.float64) * 1e-3
    lo, hi = time_range_ms
    edges = np.linspace(lo * 1e-3, hi * 1e-3, time_bins + 1)
    return {
        "traces": _trace_hard(states, times, heights, edges),
        "final_states": states,
        "final_times": times,
        "survivor_ids": ids,
        "counts": counts,
    }


def _rmse_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    difference = prediction - target
    return {"rmse_counts": float(np.sqrt(np.mean(difference ** 2))),
            "relative_l2": float(np.linalg.norm(difference) / max(np.linalg.norm(target), 1e-12)),
            "total_count_prediction": float(prediction.sum()),
            "total_count_target": float(target.sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=DEFAULT_PARTICLES)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--severity", choices=("severe", "mild"), default="mild")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-iterations", type=int, default=12)
    parser.add_argument("--max-evaluations", type=int, default=40)
    parser.add_argument("--initial-y-offset-mm", type=float, default=INITIAL_Y_OFFSET_MM)
    parser.add_argument("--initial-voltage-ratio", type=float, default=INITIAL_VOLTAGE_RATIO)
    parser.add_argument("--y-bounds-mm", type=float, nargs=2, default=(-5.0, 5.0),
                        help="bounded Powell search range for source y offset")
    parser.add_argument("--voltage-ratio-bounds", type=float, nargs=2, default=(0.2, 1.8),
                        help="bounded Powell search range for lens voltage / 30 kV")
    parser.add_argument("--score-y-offset-mm", type=float, default=None,
                        help="optional external fit y offset to score on this legacy hard target")
    parser.add_argument("--score-voltage-ratio", type=float, default=None,
                        help="optional external fit voltage ratio to score on this legacy hard target")
    parser.add_argument("--held-out-seed", type=int, default=None,
                        help="optional independent source seed for truth/best-fit hard-trace validation")
    parser.add_argument("--progress", action="store_true",
                        help="print and flush one compact line after each optimizer objective evaluation")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if min(args.particles, args.chunk_size, args.workers, args.max_iterations, args.max_evaluations) < 1:
        parser.error("particle count, chunk size, worker count, and optimizer limits must be positive")
    if (args.y_bounds_mm[0] >= args.y_bounds_mm[1]
            or args.voltage_ratio_bounds[0] >= args.voltage_ratio_bounds[1]):
        parser.error("each parameter bound must be an increasing pair")
    if not args.y_bounds_mm[0] <= args.initial_y_offset_mm <= args.y_bounds_mm[1]:
        parser.error("initial y offset must lie within --y-bounds-mm")
    if not args.voltage_ratio_bounds[0] <= args.initial_voltage_ratio <= args.voltage_ratio_bounds[1]:
        parser.error("initial voltage ratio must lie within --voltage-ratio-bounds")
    if (args.score_y_offset_mm is None) != (args.score_voltage_ratio is None):
        parser.error("provide both --score-y-offset-mm and --score-voltage-ratio together")
    from joblib import Parallel, delayed
    from scipy.optimize import minimize

    source = _initial_states(args.particles, args.seed, args.severity)
    lens, mass = _build_legacy_lens()
    heights = np.asarray(SCAN_HEIGHTS_MM) * 1e-3
    time_edges = np.linspace(TIME_RANGE_MS[0] * 1e-3, TIME_RANGE_MS[1] * 1e-3, TIME_BINS + 1)
    evaluations: list[dict[str, Any]] = []

    output = args.output or Path(
        f"benchmarks/results/inverse-legacy-api-{args.particles}-{args.severity}-"
        f"{dt.datetime.now().strftime('%Y%m%d')}.json"
    )
    with Parallel(n_jobs=args.workers, prefer="processes", return_as="list") as parallel:
        warm_start = time.perf_counter()
        parallel(delayed(_warmup)(i) for i in range(args.workers * 4))
        pool_warmup_seconds = time.perf_counter() - warm_start

        target_start = time.perf_counter()
        target_result = evaluate_legacy_forward(
            source, TRUE_Y_OFFSET_MM, VOLTAGE, parallel, lens, mass,
            chunk_size=args.chunk_size, severity=args.severity,
        )
        target_seconds = time.perf_counter() - target_start
        target = target_result["traces"]

        def objective(parameters: np.ndarray) -> float:
            y_mm, voltage_ratio = map(float, parameters)
            started = time.perf_counter()
            result = evaluate_legacy_forward(
                source, y_mm, voltage_ratio * VOLTAGE, parallel, lens, mass,
                chunk_size=args.chunk_size, severity=args.severity,
            )
            elapsed = time.perf_counter() - started
            value = float(np.mean(((result["traces"] - target) * (10_000.0 / args.particles)) ** 2))
            call = len(evaluations)
            evaluations.append({
                "evaluation": call,
                "source_y_offset_mm": y_mm,
                "lens_voltage_V": voltage_ratio * VOLTAGE,
                "voltage_ratio": voltage_ratio,
                "objective": value,
                "elapsed_seconds": elapsed,
                "hard_survivors": result["counts"]["hard_survivors"],
                "trace_metrics": _rmse_metrics(result["traces"], target),
            })
            if args.progress:
                print(
                    f"eval {call + 1}: y={y_mm:.6f} mm V={voltage_ratio * VOLTAGE:.2f} V "
                    f"loss={value:.8g} elapsed={elapsed:.3f} s",
                    flush=True,
                )
            return value

        initial_parameters = np.array([args.initial_y_offset_mm, args.initial_voltage_ratio])
        baseline_start = time.perf_counter()
        initial_forward = evaluate_legacy_forward(
            source, float(initial_parameters[0]), float(initial_parameters[1] * VOLTAGE),
            parallel, lens, mass, chunk_size=args.chunk_size, severity=args.severity,
        )
        baseline_seconds = time.perf_counter() - baseline_start
        initial_trace = initial_forward["traces"]
        initial_value = float(np.mean(((initial_trace - target) * (10_000.0 / args.particles)) ** 2))
        optimizer_start = time.perf_counter()
        result = minimize(
            objective, initial_parameters, method="Powell",
            bounds=(tuple(args.y_bounds_mm), tuple(args.voltage_ratio_bounds)),
            callback=lambda xk: None,
            options={"maxiter": args.max_iterations, "maxfev": args.max_evaluations,
                     "xtol": 1e-3, "ftol": 1e-5},
        )
        optimizer_elapsed = time.perf_counter() - optimizer_start
        best_evaluation = min(evaluations, key=lambda item: item["objective"])
        best_from_baseline = initial_value < best_evaluation["objective"]
        if best_from_baseline:
            best_parameters = initial_parameters
            best_objective = initial_value
            best_evaluation_number = None
        else:
            best_parameters = np.array([
                best_evaluation["source_y_offset_mm"], best_evaluation["voltage_ratio"]
            ])
            best_objective = float(best_evaluation["objective"])
            best_evaluation_number = best_evaluation["evaluation"]
        final_start = time.perf_counter()
        final_forward = evaluate_legacy_forward(
            source, float(best_parameters[0]), float(best_parameters[1] * VOLTAGE),
            parallel, lens, mass, chunk_size=args.chunk_size, severity=args.severity,
        )
        final_elapsed = time.perf_counter() - final_start
        final_value = float(np.mean(((final_forward["traces"] - target) * (10_000.0 / args.particles)) ** 2))
        external_fit = None
        external_fit_seconds = None
        if args.score_y_offset_mm is not None:
            external_start = time.perf_counter()
            external_forward = evaluate_legacy_forward(
                source, args.score_y_offset_mm, args.score_voltage_ratio * VOLTAGE,
                parallel, lens, mass, chunk_size=args.chunk_size, severity=args.severity,
            )
            external_fit_seconds = time.perf_counter() - external_start
            external_fit = {
                "source_y_offset_mm": args.score_y_offset_mm,
                "lens_voltage_V": args.score_voltage_ratio * VOLTAGE,
                "objective": float(np.mean(((external_forward["traces"] - target)
                                             * (10_000.0 / args.particles)) ** 2)),
                "trace_metrics": _rmse_metrics(external_forward["traces"], target),
                "hard_survivors": external_forward["counts"]["hard_survivors"],
                "trace_counts": external_forward["traces"].tolist(),
                "forward_seconds": external_fit_seconds,
            }
        held_out_validation = None
        held_out_seconds = None
        if args.held_out_seed is not None:
            held_source = _initial_states(args.particles, args.held_out_seed, args.severity)
            held_truth_start = time.perf_counter()
            held_truth = evaluate_legacy_forward(
                held_source, TRUE_Y_OFFSET_MM, VOLTAGE, parallel, lens, mass,
                chunk_size=args.chunk_size, severity=args.severity,
            )
            held_truth_seconds = time.perf_counter() - held_truth_start
            held_fit_start = time.perf_counter()
            held_fit = evaluate_legacy_forward(
                held_source, float(best_parameters[0]), float(best_parameters[1] * VOLTAGE),
                parallel, lens, mass, chunk_size=args.chunk_size, severity=args.severity,
            )
            held_fit_seconds = time.perf_counter() - held_fit_start
            held_out_seconds = held_truth_seconds + held_fit_seconds
            held_out_validation = {
                "seed": args.held_out_seed,
                "truth_hard_survivors": held_truth["counts"]["hard_survivors"],
                "fit_hard_survivors": held_fit["counts"]["hard_survivors"],
                "truth_trace_counts": held_truth["traces"].tolist(),
                "fit_trace_counts": held_fit["traces"].tolist(),
                "fit_trace_metrics": _rmse_metrics(held_fit["traces"], held_truth["traces"]),
                "truth_forward_seconds": held_truth_seconds,
                "fit_forward_seconds": held_fit_seconds,
                "total_seconds": held_out_seconds,
            }
        total_elapsed = time.perf_counter() - target_start

    payload = {
        "schema_version": 1,
        "benchmark": "legacy API SciPy RK45 derivative-free fit of hard laser height/time traces",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git": _git_metadata(),
        "environment": _environment(),
        "configuration": {
            "particles": args.particles, "chunk_size": args.chunk_size,
            "workers": args.workers, "parallel_backend": "joblib Loky processes",
            "seed": args.seed, "severity": args.severity,
            "held_out_seed": args.held_out_seed,
            "optimizer": "SciPy Powell", "optimizer_success": bool(result.success),
            "optimizer_message": str(result.message), "nit": int(result.nit),
            "nfev": int(result.nfev), "max_iterations": args.max_iterations,
            "max_evaluations": args.max_evaluations,
            "source_y_offset_bounds_mm": list(args.y_bounds_mm),
            "voltage_ratio_bounds": list(args.voltage_ratio_bounds),
            "true_y_offset_mm": TRUE_Y_OFFSET_MM,
            "initial_y_offset_mm": args.initial_y_offset_mm,
            "initial_voltage_ratio": args.initial_voltage_ratio,
            "scan_heights_mm": list(SCAN_HEIGHTS_MM),
            "time_range_ms": list(TIME_RANGE_MS), "time_bins": TIME_BINS,
            "footprint_width_x_mm": FOOTPRINT_X_MM,
            "footprint_width_y_mm": FOOTPRINT_Y_MM,
            "endpoint_z_m": Z_STOP,
            "solver": "legacy solve_ode / SciPy RK45, rtol=1e-7, atol=1e-7",
            "solver_rtol": 1e-7, "solver_atol": 1e-7,
            "trace_policy": "hard geometric footprints and hard aperture/bore acceptance",
            "loss": "mean squared difference of trace counts scaled by 10000 / particle count",
        },
        "fit": {
            "initial_objective": initial_value,
            "final_objective": best_objective,
            "parameters": {
                "source_y_offset_mm": {"truth": TRUE_Y_OFFSET_MM,
                                        "initial": args.initial_y_offset_mm,
                                        "fitted": float(best_parameters[0])},
                "lens_voltage_V": {"truth": VOLTAGE,
                                   "initial": args.initial_voltage_ratio * VOLTAGE,
                                   "fitted": float(best_parameters[1] * VOLTAGE)},
            },
            "best_evaluation": {
                "evaluation": best_evaluation_number,
                "was_initial_baseline": best_from_baseline,
                "objective": best_objective,
                "optimizer_returned_objective": float(result.fun),
                "optimizer_returned_source_y_offset_mm": float(result.x[0]),
                "optimizer_returned_voltage_ratio": float(result.x[1]),
            },
            "training_trace_metrics_initial": _rmse_metrics(initial_trace, target),
            "training_trace_metrics_final": _rmse_metrics(final_forward["traces"], target),
            "training_trace_by_height_time_bin_truth": target.tolist(),
            "training_trace_by_height_time_bin_final": final_forward["traces"].tolist(),
            "final_evaluation_seconds": final_elapsed,
            "hard_survivors_truth": target_result["counts"]["hard_survivors"],
            "hard_survivors_final": final_forward["counts"]["hard_survivors"],
        },
        "timing_seconds": {
            "worker_pool_warmup": pool_warmup_seconds,
            "synthetic_target": target_seconds,
            "optimizer_objective_evaluations_raw": [e["elapsed_seconds"] for e in evaluations],
            "optimizer_objective_evaluations_median": float(np.median([e["elapsed_seconds"] for e in evaluations])),
            "optimizer_evaluations": len(evaluations),
            "initial_baseline_forward": baseline_seconds,
            "optimizer_wall_time": optimizer_elapsed,
            "final_best_fit_forward": final_elapsed,
            "external_fit_scoring_forward": external_fit_seconds,
            "held_out_validation": held_out_seconds,
            "total_after_pool_warmup": total_elapsed,
        },
        "memory_bytes": {"process_peak_rss": _peak_rss_bytes()},
        "optimizer_evaluation_history": evaluations,
        "external_fit_scored_on_legacy_target": external_fit,
        "held_out_validation": held_out_validation,
        "survivor_id_sha256_truth": _sha256_ids(target_result["survivor_ids"]),
        "survivor_id_sha256_final": _sha256_ids(final_forward["survivor_ids"]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "particles": args.particles,
                      "fit": payload["fit"]["parameters"],
                      "initial_objective": initial_value,
                      "final_objective": result.fun,
                      "nfev": result.nfev}, indent=2))


def _warmup(value: int) -> int:
    return value


def _sha256_ids(ids: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(ids, dtype=np.int64).view(np.uint8)).hexdigest()


if __name__ == "__main__":
    main()
