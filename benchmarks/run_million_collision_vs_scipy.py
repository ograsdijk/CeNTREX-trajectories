"""Benchmark the legacy SciPy solver on the million-particle lens workload.

This reproduces the seeded severe and mild workloads from
``run_pruning_benchmark.py`` and records SciPy RK45 time and collision counts.
Free-flight sections and the transport bore are evaluated analytically. Only
the COMSOL-fit lens section uses per-particle ``solve_ivp`` with a cylindrical
bore event. Trajectories are processed in chunks so OptimizeResult histories
do not accumulate for the full source.

Requires the old API, removed in 0.6.0. Run it in an environment with
``centrex-trajectories==0.4.2`` and joblib, not with the current package.

Run from the repository root::

    python benchmarks/run_million_collision_vs_scipy.py \
      --output benchmarks/results/million-collision-vs-scipy-local.json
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
from typing import Any, Iterable

import numpy as np

from run_pruning_benchmark import (
    APERTURE_RADII,
    APERTURE_Z,
    BORE_RADIUS,
    LENS_START,
    LENS_STOP,
    STEPS_PER_M,
    PROFILE_PARAMETERS,
    SEED,
    SOURCE_SIGMAS,
    TRANSPORT_BORE_RADIUS,
    TRANSPORT_BORE_START,
    TRANSPORT_BORE_STOP,
    VOLTAGE,
    Z_STOP,
    _initial_states,
)


SCHEMA_VERSION = 1
DEFAULT_PARTICLES = 1_000_000
DEFAULT_CHUNK_SIZE = 10_000
DEFAULT_WORKERS = 8
class RadiusCollisionEvent:
    """Picklable SciPy event for a cylindrical side wall."""

    terminal = True

    def __init__(self, radius: float):
        self.radius_squared = radius * radius

    def __call__(self, _time: float, state: np.ndarray) -> float:
        return float(state[0] * state[0] + state[1] * state[1] - self.radius_squared)


class BoreLimitedLegacyForce:
    """Apply the tensor benchmark's zero-force guard outside the fitted bore."""

    def __init__(self, force: Any, radius: float):
        self.force = force
        self.radius_squared = radius * radius

    def __call__(self, time: float, x: float, y: float, z: float) -> tuple[float, float, float]:
        inside = x * x + y * y < self.radius_squared
        safe_x, safe_y = (x, y) if inside else (0.0, 0.0)
        result = self.force(time, safe_x, safe_y, z)
        return result if inside else (0.0, 0.0, 0.0)


def _pool_warmup_task(value: int) -> int:
    """Tiny picklable job used to start workers before timing."""
    return value


def _git_metadata() -> dict[str, Any]:
    def run(*args: str, binary: bool = False) -> Any:
        try:
            value = subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL)
            return value if binary else value.decode("utf-8", errors="replace").strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = run("status", "--porcelain=v1", "-z", binary=True) or b""
    paths = [entry[3:].decode("utf-8", errors="replace")
             for entry in status.split(b"\0") if len(entry) >= 4]
    return {"revision": run("rev-parse", "HEAD"), "dirty": bool(status), "dirty_paths": paths}


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _environment() -> dict[str, Any]:
    try:
        with Path("pyproject.toml").open("rb") as source:
            project_version = tomllib.load(source)["project"]["version"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        project_version = None
    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "project_version": project_version,
        "numpy": np.__version__,
        "scipy": _package_version("scipy"),
        "joblib": _package_version("joblib"),
        "git": _git_metadata(),
    }


def _build_legacy_lens() -> tuple[Any, Any, float]:
    from functools import partial

    from centrex_trajectories.beamline_objects import (
        Bore,
        ElectrostaticLensPolynomial,
        lens_coeffs_default,
    )
    from centrex_trajectories.particles import TlF
    from centrex_trajectories.polynomials import Polynomial2D
    from centrex_trajectories.utils import double_richards_symmetric

    mass = float(TlF().mass)
    middle = (LENS_START + LENS_STOP) / 2
    profile = partial(double_richards_symmetric, **PROFILE_PARAMETERS)
    bore = Bore(0.0, 0.0, LENS_START, LENS_STOP - LENS_START, BORE_RADIUS)
    lens = ElectrostaticLensPolynomial(
        "benchmark COMSOL-fit polynomial lens",
        [bore], LENS_START, LENS_STOP, VOLTAGE, BORE_RADIUS,
        potential_xy=Polynomial2D(kx=6, ky=6, coeffs=lens_coeffs_default),
        potential_z=lambda z: profile(z - middle),
    )
    return lens, bore, mass


def _drift(states: np.ndarray, times: np.ndarray, z_from: float, z_to: float) -> None:
    """Advance constant-velocity trajectories exactly to a z plane."""
    dz = z_to - z_from
    dt_s = dz / states[:, 5]
    states[:, 0] += states[:, 3] * dt_s
    states[:, 1] += states[:, 4] * dt_s
    states[:, 2] = z_to
    times += dt_s


def _radius_inside(states: np.ndarray, radius: float) -> np.ndarray:
    # Match CircularAperture's inclusive acceptance boundary (radius - distance >= 0).
    return states[:, 0] * states[:, 0] + states[:, 1] * states[:, 1] <= radius * radius


def _sha256_ids(ids: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(ids, dtype=np.int64).view(np.uint8)).hexdigest()


def _run_lens_chunk(
    state: np.ndarray,
    times: np.ndarray,
    ids: np.ndarray,
    parallel: Any,
    mass: float,
    force: Any,
    event: RadiusCollisionEvent,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Propagate one live chunk through the lens, retaining endpoint states only."""
    from joblib import delayed

    from centrex_trajectories.data_structures import Coordinates, Force, Velocities
    from centrex_trajectories.propagation_ode import solve_ode

    results: Iterable[Any] = parallel(
        delayed(solve_ode)(
            float(t),
            Coordinates(float(s[0]), float(s[1]), float(s[2])),
            Velocities(float(s[3]), float(s[4]), float(s[5])),
            LENS_STOP,
            mass,
            force,
            Force(0.0, 0.0, 0.0),
            [event],
        )
        for t, s in zip(times, state)
    )
    endpoints = np.empty_like(state)
    end_times = np.empty_like(times)
    reached = np.empty(state.shape[0], dtype=bool)
    for i, result in enumerate(results):
        endpoints[i] = result.y[:, -1]
        end_times[i] = result.t[-1]
        reached[i] = bool(np.isclose(result.y[2, -1], LENS_STOP, rtol=0.0, atol=1e-10))
    return endpoints[reached], end_times[reached], ids[reached], int((~reached).sum())


def _simulate(
    initial: np.ndarray,
    severity: str,
    chunk_size: int,
    parallel: Any,
    lens: Any,
    mass: float,
) -> dict[str, Any]:
    force = BoreLimitedLegacyForce(lens.force_fast_scalar, BORE_RADIUS)
    event = RadiusCollisionEvent(BORE_RADIUS)
    n = initial.shape[0]
    survivors: list[np.ndarray] = []
    rejected_aperture = rejected_transport = rejected_lens = 0
    lens_solved = 0

    for first in range(0, n, chunk_size):
        last = min(first + chunk_size, n)
        states = initial[first:last].copy()
        times = np.zeros(last - first, dtype=np.float64)
        ids = np.arange(first, last, dtype=np.int64)

        _drift(states, times, 0.0, APERTURE_Z)
        accepted = _radius_inside(states, APERTURE_RADII[severity])
        rejected_aperture += int((~accepted).sum())
        states, times, ids = states[accepted], times[accepted], ids[accepted]
        if ids.size == 0:
            continue

        _drift(states, times, APERTURE_Z, TRANSPORT_BORE_START)
        at_entry = _radius_inside(states, TRANSPORT_BORE_RADIUS)
        # For free flight, x(z),y(z) are linear and r² is convex, so its maximum
        # over the bore interval is at an endpoint. Any outside point is a wall hit.
        _drift(states, times, TRANSPORT_BORE_START, TRANSPORT_BORE_STOP)
        at_exit = _radius_inside(states, TRANSPORT_BORE_RADIUS)
        transport_ok = at_entry & at_exit
        rejected_transport += int((~transport_ok).sum())
        states, times, ids = states[transport_ok], times[transport_ok], ids[transport_ok]
        if ids.size == 0:
            continue

        _drift(states, times, TRANSPORT_BORE_STOP, LENS_START)
        lens_entry_ok = _radius_inside(states, BORE_RADIUS)
        rejected_lens += int((~lens_entry_ok).sum())
        states, times, ids = states[lens_entry_ok], times[lens_entry_ok], ids[lens_entry_ok]
        lens_solved += int(ids.size)
        if ids.size == 0:
            continue

        states, times, ids, lens_collisions = _run_lens_chunk(
            states, times, ids, parallel, mass, force, event
        )
        rejected_lens += lens_collisions
        if ids.size == 0:
            continue
        _drift(states, times, LENS_STOP, Z_STOP)
        survivors.append(ids)

    survivor_ids = np.concatenate(survivors) if survivors else np.empty(0, dtype=np.int64)
    return {
        "survivors": int(survivor_ids.size),
        "rejected_at_aperture": rejected_aperture,
        "rejected_at_transport_bore": rejected_transport,
        "rejected_at_lens_bore": rejected_lens,
        "lens_particles_solved": lens_solved,
        "survivor_id_sha256": _sha256_ids(survivor_ids),
    }


def _timed_case(
    severity: str,
    particles: int,
    chunk_size: int,
    repeats: int,
    parallel: Any,
    lens: Any,
    mass: float,
) -> dict[str, Any]:
    initial = _initial_states(particles, SEED, severity)
    timings: list[float] = []
    latest: dict[str, Any] | None = None
    for _ in range(repeats):
        started = time.perf_counter()
        latest = _simulate(initial, severity, chunk_size, parallel, lens, mass)
        timings.append(time.perf_counter() - started)
    assert latest is not None
    return {
        "severity": severity,
        "particles": particles,
        "source_seed": SEED,
        "source_sigma_xy_m": SOURCE_SIGMAS[severity],
        "aperture_radius_m": APERTURE_RADII[severity],
        "timing_seconds": {
            "raw": timings,
            "median": float(np.median(timings)),
            "min": float(np.min(timings)),
            "max": float(np.max(timings)),
            "repeats": repeats,
        },
        **latest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=DEFAULT_PARTICLES)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--severities", nargs="+", choices=("severe", "mild"),
                        default=["severe", "mild"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.particles, args.chunk_size, args.workers, args.repeats) < 1:
        parser.error("particles, chunk-size, workers, and repeats must be positive")

    try:
        import scipy  # noqa: F401
        from joblib import Parallel
    except ImportError as exc:
        parser.error(f"SciPy benchmark dependencies are unavailable: {exc}")

    lens, _bore, mass = _build_legacy_lens()
    # One reusable process pool avoids paying process startup once per chunk.
    with Parallel(n_jobs=args.workers, prefer="processes", return_as="list") as parallel:
        # Force the pool to start before the first measured workload.
        from joblib import delayed
        warmup_started = time.perf_counter()
        parallel(delayed(_pool_warmup_task)(i) for i in range(args.workers * 4))
        pool_warmup_seconds = time.perf_counter() - warmup_started
        cases = [
            _timed_case(severity, args.particles, args.chunk_size, args.repeats,
                        parallel, lens, mass)
            for severity in args.severities
        ]

    payload = {
        "schema_version": SCHEMA_VERSION,
        "benchmark": "chunked legacy SciPy RK45 on seeded COMSOL-fit lens collision workload",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git": _git_metadata(),
        "environment": _environment(),
        "settings": {
            "particles_per_case": args.particles,
            "chunk_size": args.chunk_size,
            "workers": args.workers,
            "parallel_backend": "joblib Loky process workers",
            "repeats": args.repeats,
            "warmups": 0,
            "pool_startup_included_in_first_timed_repetition": False,
            "worker_pool_warmup_seconds": pool_warmup_seconds,
            "solver": "legacy solve_ode: SciPy RK45, rtol=1e-7, atol=1e-7",
            "endpoint_z_m": Z_STOP,
            "tensor_comparison_reference": {
                "steps_per_m": STEPS_PER_M,
                "dtype": "float64",
                "collision_detection": "events",
                "collision_substeps": 8,
            },
        },
        "workload": {
            "description": "existing seeded TlF-like source through early aperture, finite transport bore, and COMSOL-fit polynomial lens bore",
            "state_order": ["x_m", "y_m", "z_m", "vx_m_per_s", "vy_m_per_s", "vz_m_per_s"],
            "source_distribution": "x/y independent normal; vx/vy independent normal sigma 0.50 m/s; vz uniform 120-180 m/s",
            "source_seed": SEED,
            "free_flight": "exact constant-velocity drift; zero force, same SI state evolution",
            "aperture": {"z_m": APERTURE_Z, "radius_m_by_severity": APERTURE_RADII},
            "transport_bore": {
                "z_bounds_m": [TRANSPORT_BORE_START, TRANSPORT_BORE_STOP],
                "radius_m": TRANSPORT_BORE_RADIUS,
                "collision_rule": "analytic free-flight wall check; rejects if outside at either endpoint (radial squared is convex along linear drift)",
            },
            "lens": {
                "model": "ElectrostaticLensPolynomial with package lens_coeffs_default and COMSOL-fit double Richards axial profile",
                "voltage_V": VOLTAGE,
                "z_bounds_m": [LENS_START, LENS_STOP],
                "bore_radius_m": BORE_RADIUS,
                "collision_rule": "SciPy terminal event r^2 - bore_radius^2; particles outside at lens entrance rejected explicitly",
                "event_limitation": "solve_ivp events detect sign changes over accepted adaptive steps, so an exceptionally brief exit and re-entry within one accepted step could be missed",
                "profile_parameters": PROFILE_PARAMETERS,
                "legacy_force": "force_fast_scalar with tensor-equivalent safe-axis zero-force guard outside bore",
            },
            "chunking": "input source generated exactly once; solve_ivp results released per chunk; only surviving particle IDs retained",
        },
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for case in cases:
        print(case["severity"], case["particles"], case["timing_seconds"]["median"],
              case["survivors"], case["survivor_id_sha256"])
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
