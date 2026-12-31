"""Check that exact downstream drift does not change EQL step density.

The benchmark propagates the same 30 kV full-potential COMSOL-fit EQL to 1 m
and 10 m. It compares the short-run endpoint with the 1 m sample from the long
run, verifies the 1--10 m gravity segment against its analytic trajectory,
and saves both integration reports plus raw timing and memory records.

Examples::

    uv run python benchmarks/run_long_drift_step_density.py --device cpu \
        --warmups 0 --repeats 1 --output benchmarks/results/long-drift-smoke.json
    uv run python benchmarks/run_long_drift_step_density.py --million \
        --device cuda --chunk-size 32768 --output /tmp/long-drift-1m.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import torch

from centrex_trajectories.assembly import Alignment, Assembly, FittedPolynomialLens
from centrex_trajectories.differentiable import (
    DoubleRichardsProfile,
    Gravity,
    propagate_z,
)
from centrex_trajectories.lens_data import lens_coeffs_default
from centrex_trajectories.particles import TlF


SEED = 20260930
Z_FIELD_START = 0.05
Z_FIELD_STOP = 0.95
Z_BORE_START = 0.25
Z_BORE_STOP = 0.75
Z_SHORT = 1.0
Z_LONG = 10.0
VOLTAGE_V = 30_000.0
BORE_RADIUS_M = 0.022225
FIELD_GUARD_M = 0.001
GRAVITY_Y = -9.81
PROFILE_PARAMETERS = {
    "c1": -0.2772285477882198,
    "c2": 0.2772285477882198,
    "y0": 0.0,
    "dy": 1.0,
    "Q": 0.17549989486349324,
    "B": 199.16917527732758,
    "nu": 3.3589614392622846,
}


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], text=True, encoding="utf-8", stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _source(n: int, *, seed: int, dtype: Any, device: str) -> Any:
    rng = np.random.default_rng(seed)
    state = np.empty((n, 6), dtype=np.float64)
    state[:, 0:2] = rng.normal(scale=0.001, size=(n, 2))
    state[:, 2] = 0.0
    state[:, 3:5] = rng.normal(scale=0.5, size=(n, 2))
    state[:, 5] = rng.uniform(120.0, 180.0, size=n)
    return torch.as_tensor(state, dtype=dtype, device=device)


def _components(dtype: Any, device: str):
    """Return a full-potential fitted EQL assembly with gravity and bore."""
    profile = DoubleRichardsProfile(**PROFILE_PARAMETERS)
    lens = FittedPolynomialLens(
        torch.tensor(VOLTAGE_V, dtype=dtype, device=device),
        torch.as_tensor(lens_coeffs_default, dtype=dtype, device=device),
        profile,
        Z_FIELD_START,
        Z_FIELD_STOP,
        BORE_RADIUS_M + FIELD_GUARD_M,
        BORE_RADIUS_M,
        TlF().mass,
        bore_start=Z_BORE_START,
        bore_stop=Z_BORE_STOP,
        force_model="full_potential",
    )
    assembly = Assembly((lens,), Alignment(pivot_z=(Z_BORE_START + Z_BORE_STOP) / 2))
    gravity = Gravity((0.0, torch.tensor(GRAVITY_Y, dtype=dtype, device=device), 0.0))
    return gravity, assembly


def _synchronize(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def _rss_bytes() -> int | None:
    """Read process resident memory where the standard library supports it."""
    try:
        import resource

        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return value if sys.platform == "darwin" else value * 1024
    except (ImportError, AttributeError):
        if os.name != "nt":
            return None
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            process = kernel32.GetCurrentProcess()
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            ok = psapi.GetProcessMemoryInfo(
                process, ctypes.byref(counters), counters.cb
            )
            return int(counters.WorkingSetSize) if ok else None
        except Exception:
            return None


def _sample_at(result: Any, z: float) -> Any:
    index = int(torch.argmin(torch.abs(result.sampled_z - z)).item())
    if not torch.isclose(result.sampled_z[index], torch.as_tensor(z, device=result.sampled_z.device,
                                                                  dtype=result.sampled_z.dtype),
                         atol=1e-12, rtol=0):
        raise AssertionError(f"requested z={z} was not saved; samples={result.sampled_z}")
    return result.sampled_states[index]


def _parity_errors(short_state: Any, long_state_at_1m: Any, long_state_at_10m: Any):
    torch.testing.assert_close(short_state, long_state_at_1m, atol=2e-10, rtol=2e-12)
    dt = (Z_LONG - Z_SHORT) / short_state[:, 5]
    expected = short_state.clone()
    expected[:, 0] = short_state[:, 0] + short_state[:, 3] * dt
    expected[:, 1] = short_state[:, 1] + short_state[:, 4] * dt + 0.5 * GRAVITY_Y * dt.square()
    expected[:, 2] = Z_LONG
    expected[:, 4] = short_state[:, 4] + GRAVITY_Y * dt
    torch.testing.assert_close(long_state_at_10m, expected, atol=2e-10, rtol=2e-12)
    return {
        "max_abs_1m_state_parity": float((short_state - long_state_at_1m).abs().max().item()),
        "max_abs_1_to_10m_exact_drift_error": float((long_state_at_10m - expected).abs().max().item()),
    }


def _eql_intervals(report: Any):
    return [
        interval
        for interval in report.intervals
        if "LensFrameSegment" in interval.active_forces
    ]


def _assert_reports(short_report: Any, long_report: Any) -> dict[str, Any]:
    short_intervals = _eql_intervals(short_report)
    long_intervals = _eql_intervals(long_report)
    if len(short_intervals) != len(long_intervals):
        raise AssertionError("EQL interval count changed after adding downstream drift")
    for short, long in zip(short_intervals, long_intervals):
        if (short.z_start, short.z_stop, short.method, short.steps) != (
            long.z_start, long.z_stop, long.method, long.steps
        ):
            raise AssertionError("EQL interval schedule changed after adding downstream drift")
        if short.dz != long.dz:
            raise AssertionError(f"EQL dz changed: {short.dz} vs {long.dz}")
    long_tail = [i for i in long_report.intervals if i.z_start >= Z_SHORT - 1e-12]
    if not long_tail or any(i.method != "exact" for i in long_tail):
        raise AssertionError("the 1--10 m region was not reported as exact propagation")
    return {
        "short_integration_report": short_report.to_dict(),
        "long_integration_report": long_report.to_dict(),
        "eql_intervals_1m": [i.to_dict() for i in short_intervals],
        "eql_intervals_10m": [i.to_dict() for i in long_intervals],
        "long_run_intervals_after_1m": [i.to_dict() for i in long_tail],
        "eql_dz_identical": True,
        "downstream_exact": True,
    }


def _run_pair(source: Any, device: str, steps_per_m: float, integrator: str):
    gravity, assembly = _components(source.dtype, device)
    common = dict(
        steps_per_m=steps_per_m,
        integrator=integrator,
        components=(gravity, assembly),
        collision_detection="events",
    )
    short = propagate_z(source, Z_SHORT, **common)
    long = propagate_z(source, Z_LONG, z_save=(Z_SHORT,), **common)
    return short, long


def _measure(n: int, device: str, steps_per_m: float, chunk_size: int,
             warmups: int, repeats: int, integrator: str) -> dict[str, Any]:
    source = _source(n, seed=SEED, dtype=torch.float64, device=device)
    chunks = [source[i:i + chunk_size] for i in range(0, n, chunk_size)]

    def execute():
        errors = []
        schedules = None
        propagation_seconds = 0.0
        for chunk in chunks:
            _synchronize(device)
            pair_start = time.perf_counter()
            short, long = _run_pair(chunk, device, steps_per_m, integrator)
            _synchronize(device)
            propagation_seconds += time.perf_counter() - pair_start
            short_end = short.final_state
            long_at_1 = _sample_at(long, Z_SHORT)
            errors.append(_parity_errors(short_end, long_at_1, long.final_state))
            schedule = _assert_reports(short.integration_report, long.integration_report)
            if schedules is None:
                schedules = schedule
            del short, long
        return errors, schedules, propagation_seconds

    for _ in range(warmups):
        with torch.no_grad():
            execute()
    _synchronize(device)

    timing_records = []
    parity_records = []
    peak_cuda = []
    report_summary = None
    for repeat in range(repeats):
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        _synchronize(device)
        start = time.perf_counter()
        with torch.no_grad():
            errors, report_summary, propagation_seconds = execute()
        _synchronize(device)
        workflow_seconds = time.perf_counter() - start
        timing_records.append({
            "repeat": repeat,
            "propagation_pair_seconds": propagation_seconds,
            "workflow_seconds": workflow_seconds,
        })
        parity_records.append({
            "repeat": repeat,
            "max_abs_1m_state_parity": max(e["max_abs_1m_state_parity"] for e in errors),
            "max_abs_1_to_10m_exact_drift_error": max(
                e["max_abs_1_to_10m_exact_drift_error"] for e in errors
            ),
        })
        if device.startswith("cuda"):
            peak_cuda.append(int(torch.cuda.max_memory_allocated(device)))
    return {
        "particles": n,
        "device": device,
        "chunk_size": chunk_size,
        "chunks": len(chunks),
        "timings": timing_records,
        "median_pair_seconds": median(r["propagation_pair_seconds"] for r in timing_records),
        "parity": parity_records,
        "peak_process_rss_bytes": _rss_bytes(),
        "peak_cuda_allocated_bytes": peak_cuda or None,
        "schedule": report_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=32, help="particle count (default smoke: 32)")
    parser.add_argument("--million", action="store_true", help="run 1,000,000 particles")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps-per-m", type=float, default=64.0)
    parser.add_argument("--integrator", choices=("rk4", "dop853"), default="dop853")
    parser.add_argument("--chunk-size", type=int, default=32768)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    n = 1_000_000 if args.million else args.particles
    if n < 1 or args.chunk_size < 1 or args.steps_per_m <= 0 or args.repeats < 1 or args.warmups < 0:
        parser.error("particles, chunk-size, steps-per-m, and repeats must be positive; warmups nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    record = _measure(
        n, args.device, args.steps_per_m, args.chunk_size, args.warmups,
        args.repeats, args.integrator,
    )
    payload = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "worktree_revision": _git("rev-parse", "HEAD"),
        "worktree_dirty": bool(_git("status", "--porcelain")),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "logical_cpu_count": os.cpu_count(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(args.device) if args.device == "cuda" else None,
        },
        "settings": {
            "seed": SEED,
            "particles": n,
            "device": args.device,
            "dtype": "float64",
            "steps_per_m": args.steps_per_m,
            "integrator": args.integrator,
            "chunk_size": args.chunk_size,
            "warmups": args.warmups,
            "repeats": args.repeats,
        },
        "workload": {
            "force": "30 kV TlF COMSOL-fit polynomial EQL, full_potential",
            "field_z_m": [Z_FIELD_START, Z_FIELD_STOP],
            "mechanical_bore_z_m": [Z_BORE_START, Z_BORE_STOP],
            "field_guard_radius_m": BORE_RADIUS_M + FIELD_GUARD_M,
            "mechanical_bore_radius_m": BORE_RADIUS_M,
            "gravity_m_s2": [0.0, GRAVITY_Y, 0.0],
            "comparison_endpoints_m": [Z_SHORT, Z_LONG],
            "long_run_saved_z_m": [Z_SHORT],
        },
        "record": record,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"{n} particles on {args.device}: median pair {record['median_pair_seconds']:.3f} s")
    print("EQL dz identical:", record["schedule"]["eql_dz_identical"])
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
