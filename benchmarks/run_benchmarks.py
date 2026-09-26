"""Reproducible propagation microbenchmarks and accuracy checks.

Run with ``python benchmarks/run_benchmarks.py --output benchmarks/results/run.json``.
The NumPy reference is analytic constant-velocity drift. The differentiable path
is optional and is imported only when the optional PyTorch backend is installed.
"""

from __future__ import annotations

import argparse
import datetime as dt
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


SCHEMA_VERSION = 1
SEED = 20260925


def _git_metadata() -> dict[str, Any]:
    def run(*args: str, binary: bool = False) -> Any:
        try:
            output = subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL)
            return output if binary else output.decode("utf-8", errors="replace").strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = run("status", "--porcelain=v1", "-z", binary=True) or b""
    dirty_paths = [
        entry[3:].decode("utf-8", errors="replace")
        for entry in status.split(b"\0")
        if len(entry) >= 4
    ]
    return {
        "revision": run("rev-parse", "HEAD"),
        "dirty": bool(status),
        "dirty_paths": dirty_paths,
    }


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _project_version() -> str | None:
    try:
        with Path("pyproject.toml").open("rb") as project_file:
            return tomllib.load(project_file)["project"]["version"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return None


def _initial_states(n: int, seed: int) -> np.ndarray:
    """Create reproducible forward-going particles in [x,y,z,vx,vy,vz] order."""
    rng = np.random.default_rng(seed)
    state = np.empty((n, 6), dtype=np.float64)
    state[:, :3] = rng.normal(scale=1e-3, size=(n, 3))
    # The current z-plane API advances a batch from one common source plane.
    state[:, 2] = 0.0
    state[:, 3:5] = rng.normal(scale=1e-2, size=(n, 2))
    state[:, 5] = rng.uniform(100.0, 200.0, size=n)
    return state


def _reference_drift(state: np.ndarray, z_stop: float) -> tuple[np.ndarray, np.ndarray]:
    dz = z_stop - state[:, 2]
    if np.any(dz <= 0) or np.any(state[:, 5] <= 0):
        raise ValueError("reference workload requires z_stop > z0 and vz > 0")
    flight_time = dz / state[:, 5]
    result = state.copy()
    result[:, :2] += state[:, 3:5] * flight_time[:, None]
    result[:, 2] = z_stop
    return result, flight_time


def _reference_harmonic_x(
    state: np.ndarray, z_stop: float, omega: float
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic crossing for a transverse x harmonic force and free z motion."""
    result, flight_time = _reference_drift(state, z_stop)
    phase = omega * flight_time
    cos_phase = np.cos(phase)
    sin_phase = np.sin(phase)
    result[:, 0] = state[:, 0] * cos_phase + state[:, 3] / omega * sin_phase
    result[:, 3] = state[:, 3] * cos_phase - state[:, 0] * omega * sin_phase
    return result, flight_time


def _existing_numpy_harmonic(
    state: np.ndarray, z_stop: float, omega: float, n_steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """Call the repository's existing vectorized fixed-step ODE implementation."""
    from centrex_trajectories.data_structures import Force
    from centrex_trajectories.propagation_ode_vectorized import (
        ode_fun_batch,
        rk4_batch_fixed_steps,
    )

    mass = 1.0

    def force(
        time: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        del time, y, z
        return -mass * omega**2 * x, np.zeros_like(x), np.zeros_like(x)

    saved_times, saved_states, _ = rk4_batch_fixed_steps(
        ode_fun_batch,
        np.zeros(state.shape[0], dtype=np.float64),
        z_stop,
        state,
        n_steps,
        1,
        mass,
        force,
        Force(0.0, 0.0, 0.0),
        (),
    )
    return saved_states[-1], saved_times[-1]


def _sync(torch: Any, device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def _retained_result_bytes(result: Any) -> int:
    """Count tensor bytes retained by the public result object."""
    return sum(
        int(value.numel() * value.element_size())
        for value in (
            result.final_state,
            result.final_time,
            result.particle_ids,
            result.hard_survival,
            result.smooth_survival,
            result.sampled_z,
            result.sampled_states,
            result.sampled_times,
        )
    )


def _timed(call: Any, torch: Any, device: str, warmup: int, repeats: int) -> dict[str, float]:
    for _ in range(warmup):
        call()
    _sync(torch, device)
    values: list[float] = []
    for _ in range(repeats):
        _sync(torch, device)
        start = time.perf_counter()
        call()
        _sync(torch, device)
        values.append(time.perf_counter() - start)
    return {
        "median_seconds": float(np.median(values)),
        "min_seconds": float(np.min(values)),
        "max_seconds": float(np.max(values)),
        "raw_seconds": values,
        "repeats": repeats,
        "warmup": warmup,
    }


def _numpy_case(n: int, state: np.ndarray, z_stop: float, warmup: int, repeats: int) -> dict[str, Any]:
    timings: list[float] = []
    out: np.ndarray | None = None
    for _ in range(warmup):
        out, _ = _reference_drift(state, z_stop)
    for _ in range(repeats):
        start = time.perf_counter()
        out, _ = _reference_drift(state, z_stop)
        timings.append(time.perf_counter() - start)
    exact, _ = _reference_drift(state, z_stop)
    assert out is not None
    scan_planes = [z_stop * (i + 1) / 8 for i in range(8)]

    def scan() -> list[np.ndarray]:
        return [_reference_drift(state, plane)[0] for plane in scan_planes]

    for _ in range(warmup):
        scan()
    scan_timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        scan()
        scan_timings.append(time.perf_counter() - start)
    omega = 30.0
    harmonic_state: np.ndarray | None = None
    harmonic_time: np.ndarray | None = None
    for _ in range(warmup):
        harmonic_state, harmonic_time = _existing_numpy_harmonic(
            state, z_stop, omega, 128
        )
    harmonic_timings: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        harmonic_state, harmonic_time = _existing_numpy_harmonic(
            state, z_stop, omega, 128
        )
        harmonic_timings.append(time.perf_counter() - start)
    assert harmonic_state is not None and harmonic_time is not None
    harmonic_exact, harmonic_exact_time = _reference_harmonic_x(state, z_stop, omega)
    return {
        "backend": "numpy_analytic_drift",
        "device": "cpu",
        "particles": n,
        "forward": {
            "median_seconds": float(np.median(timings)),
            "min_seconds": float(np.min(timings)),
            "max_seconds": float(np.max(timings)),
            "raw_seconds": timings,
            "warmup": warmup,
            "repeats": repeats,
        },
        "accuracy_vs_analytic": {
            "max_abs_position_m": float(np.max(np.abs(out[:, :3] - exact[:, :3]))),
            "max_abs_velocity_m_per_s": float(np.max(np.abs(out[:, 3:] - exact[:, 3:]))),
        },
        "multiple_crossing_planes": {
            "median_seconds": float(np.median(scan_timings)),
            "min_seconds": float(np.min(scan_timings)),
            "max_seconds": float(np.max(scan_timings)),
            "raw_seconds": scan_timings,
            "repeats": repeats,
            "warmup": warmup,
            "planes_m": scan_planes,
            "plane_count": len(scan_planes),
        },
        "harmonic_force": {
            "backend": "centrex_trajectories.propagation_ode_vectorized.rk4_batch_fixed_steps",
            "device": "cpu",
            "particles": n,
            "component": {"type": "HarmonicForce", "omega2_s-2": [omega**2, 0.0, 0.0]},
            "n_steps": 128,
            "forward": {
                "median_seconds": float(np.median(harmonic_timings)),
                "min_seconds": float(np.min(harmonic_timings)),
                "max_seconds": float(np.max(harmonic_timings)),
                "raw_seconds": harmonic_timings,
                "warmup": warmup,
                "repeats": repeats,
            },
            "accuracy_vs_analytic": {
                "max_abs_position_m": float(
                    np.max(np.abs(harmonic_state[:, :3] - harmonic_exact[:, :3]))
                ),
                "max_abs_velocity_m_per_s": float(
                    np.max(np.abs(harmonic_state[:, 3:] - harmonic_exact[:, 3:]))
                ),
                "max_abs_flight_time_s": float(
                    np.max(np.abs(harmonic_time - harmonic_exact_time))
                ),
            },
            "retained_input_bytes": int(state.nbytes),
            "retained_output_bytes": int(harmonic_state.nbytes + harmonic_time.nbytes),
            "peak_memory_bytes": None,
        },
        "peak_memory_bytes": None,
        "retained_input_bytes": int(state.nbytes),
        "retained_output_bytes": int(out.nbytes),
    }


def _torch_case(
    torch: Any,
    backend: Any,
    n: int,
    state_np: np.ndarray,
    z_stop: float,
    device: str,
    dtype: Any,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    setup_start = time.perf_counter()
    state = torch.as_tensor(state_np, dtype=dtype, device=device)
    _sync(torch, device)
    setup_seconds = time.perf_counter() - setup_start
    exact, exact_t = _reference_drift(state_np, z_stop)

    def propagate(source: Any = state) -> Any:
        return backend.propagate_z(
            source,
            z_stop,
            n_steps=128,
            forces=(),
            apertures=(),
        )

    def forward() -> Any:
        with torch.no_grad():
            return propagate()

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    forward_times = _timed(forward, torch, device, warmup, repeats)
    result = forward()
    actual = result.final_state.detach().cpu().numpy()
    final_time = result.final_time.detach().cpu().numpy()
    max_memory = (
        int(torch.cuda.max_memory_allocated(device)) if device.startswith("cuda") else None
    )

    # The input translation is the inverse-model gradient workload. It exercises
    # autograd through source coordinates and propagation without introducing a
    # measurement-specific objective.
    source = state.clone().detach()
    source.requires_grad_(True)

    def forward_backward() -> None:
        source.grad = None
        out = propagate(source)
        loss = out.final_state[:, 0].square().mean()
        loss.backward()

    gradient_times = _timed(forward_backward, torch, device, warmup, repeats)
    scan_planes = [z_stop * (i + 1) / 8 for i in range(8)]

    def repeated_scan() -> list[Any]:
        with torch.no_grad():
            return [
                backend.propagate_z(
                    state,
                    plane,
                    n_steps=128,
                    forces=(),
                    apertures=(),
                )
                for plane in scan_planes
            ]

    scan_times = _timed(repeated_scan, torch, device, warmup, repeats)
    result_record: dict[str, Any] = {
        "backend": "centrex_trajectories.differentiable.propagate_z",
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "particles": n,
        "n_steps": 128,
        "setup_seconds": setup_seconds,
        "forward": forward_times,
        "forward_backward": gradient_times,
        "multiple_crossing_planes": {
            **scan_times,
            "planes_m": scan_planes,
            "plane_count": len(scan_planes),
            "retained_input_bytes": int(state.numel() * state.element_size()),
            "retained_output_bytes": len(scan_planes) * _retained_result_bytes(result),
        },
        "accuracy_vs_analytic": {
            "max_abs_position_m": float(np.max(np.abs(actual[:, :3] - exact[:, :3]))),
            "max_abs_velocity_m_per_s": float(np.max(np.abs(actual[:, 3:] - exact[:, 3:]))),
            "max_abs_flight_time_s": float(np.max(np.abs(final_time - exact_t))),
        },
        "peak_memory_bytes": max_memory,
        "retained_input_bytes": int(state.numel() * state.element_size()),
        "retained_output_bytes": _retained_result_bytes(result),
        "gradient_finite": bool(torch.isfinite(source.grad).all().item()),
    }

    # A nontrivial smooth-force case checks both component dispatch and its
    # numerical effect against the closed-form harmonic oscillator solution.
    omega = 30.0
    harmonic_force = backend.HarmonicForce(omega2=(omega**2, 0.0, 0.0))
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    def harmonic_forward() -> Any:
        with torch.no_grad():
            return backend.propagate_z(
                state,
                z_stop,
                n_steps=128,
                forces=(harmonic_force,),
                apertures=(),
            )

    harmonic_times = _timed(harmonic_forward, torch, device, warmup, repeats)
    harmonic_result = harmonic_forward()
    harmonic_state = harmonic_result.final_state.detach().cpu().numpy()
    harmonic_exact, harmonic_time = _reference_harmonic_x(state_np, z_stop, omega)
    harmonic_record = {
        "backend": "centrex_trajectories.differentiable.propagate_z",
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "particles": n,
        "component": {"type": "HarmonicForce", "omega2_s-2": [omega**2, 0.0, 0.0]},
        "n_steps": 128,
        "forward": harmonic_times,
        "accuracy_vs_analytic": {
            "max_abs_position_m": float(
                np.max(np.abs(harmonic_state[:, :3] - harmonic_exact[:, :3]))
            ),
            "max_abs_velocity_m_per_s": float(
                np.max(np.abs(harmonic_state[:, 3:] - harmonic_exact[:, 3:]))
            ),
            "max_abs_flight_time_s": float(
                np.max(np.abs(harmonic_result.final_time.detach().cpu().numpy() - harmonic_time))
            ),
        },
        "peak_memory_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if device.startswith("cuda") else None
        ),
        "retained_input_bytes": int(state.numel() * state.element_size()),
        "retained_output_bytes": _retained_result_bytes(harmonic_result),
    }
    result_record["harmonic_force"] = harmonic_record
    return result_record


def _lens_case(
    torch: Any,
    backend: Any,
    n: int,
    state_np: np.ndarray,
    device: str,
    dtype: Any,
    warmup: int,
    repeats: int,
    scipy_cores: int,
) -> list[dict[str, Any]]:
    """Compare legacy per-particle SciPy ODE and batched differentiable Stark lens."""
    from centrex_trajectories.beamline_objects import ElectrostaticQuadrupoleLens
    from centrex_trajectories.data_structures import Coordinates, Force, Velocities
    from centrex_trajectories.differentiable import Segment, StarkQuadrupole
    from centrex_trajectories.particles import TlF
    from centrex_trajectories.propagation_ode import propagate_ODE_trajectories
    from centrex_trajectories.propagation_options import PropagationOptions

    mass = TlF().mass
    z_stop = 1.5
    lens_start, lens_stop = 0.25, 0.75
    voltage, bore_radius = 30000.0, 0.022225
    legacy_setup_start = time.perf_counter()
    legacy_lens = ElectrostaticQuadrupoleLens(
        "benchmark Stark quadrupole", [], lens_start, lens_stop, voltage, bore_radius
    )
    legacy_setup_seconds = time.perf_counter() - legacy_setup_start

    def zero_force(
        time: float, x: float, y: float, z: float
    ) -> tuple[float, float, float]:
        del time, x, y, z
        return (0.0, 0.0, 0.0)

    def scipy_forward() -> tuple[np.ndarray, np.ndarray, int]:
        # Solve each physical region separately. This forces solve_ivp to land
        # exactly at both lens boundaries, avoiding adaptive steps that straddle
        # the discontinuous lens entry/exit.
        current = state_np.copy()
        times = np.zeros(n, dtype=np.float64)
        failures = 0
        for plane, force_fn in (
            (lens_start, zero_force),
            (lens_stop, legacy_lens.force_fast_scalar),
            (z_stop, zero_force),
        ):
            trajectories = propagate_ODE_trajectories(
                times,
                Coordinates(current[:, 0], current[:, 1], current[:, 2]),
                Velocities(current[:, 3], current[:, 4], current[:, 5]),
                plane,
                mass,
                force_fn,
                Force(0.0, 0.0, 0.0),
                options=PropagationOptions(n_cores=scipy_cores, verbose=False),
            )
            failures += sum(not trajectory.success for trajectory in trajectories)
            current = np.stack([trajectory.y[:, -1] for trajectory in trajectories])
            times = np.asarray([trajectory.t[-1] for trajectory in trajectories])
        return current, times, failures

    scipy_timing = _timed(scipy_forward, torch, "cpu", warmup, repeats)
    scipy_result = scipy_forward()
    scipy_state, scipy_final_time, failures = scipy_result
    scipy_record = {
        "backend": "legacy scipy.solve_ivp per-particle ODE",
        "device": "cpu",
        "particles": n,
        "solver": f"RK45, rtol=1e-7, atol=1e-7, joblib n_cores={scipy_cores}",
        "n_cores": scipy_cores,
        "setup_seconds": legacy_setup_seconds,
        "forward": scipy_timing,
        "failed_trajectories": failures,
        "retained_input_bytes": int(state_np.nbytes),
        "retained_output_bytes": int(scipy_state.nbytes),
        "peak_memory_bytes": None,
    }
    records = [scipy_record]

    for selected_device in ([device] if device != "both" else ["cpu", "cuda"]):
        if selected_device == "cuda" and not torch.cuda.is_available():
            continue
        setup_start = time.perf_counter()
        state = torch.as_tensor(state_np, dtype=dtype, device=selected_device)
        lens = StarkQuadrupole(voltage, bore_radius, mass)
        lens_segment = Segment(lens_start, lens_stop, lens)
        _sync(torch, selected_device)
        setup_seconds = time.perf_counter() - setup_start

        def torch_forward() -> Any:
            with torch.no_grad():
                return backend.propagate_z(
                    state,
                    z_stop,
                    n_steps=256,
                    forces=(lens_segment,),
                    apertures=(),
                )

        if selected_device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(selected_device)
        timing = _timed(torch_forward, torch, selected_device, warmup, repeats)
        result = torch_forward()
        propagated = result.final_state.detach().cpu().numpy()
        peak_memory = (
            int(torch.cuda.max_memory_allocated(selected_device))
            if selected_device.startswith("cuda")
            else None
        )
        difference = propagated - scipy_state
        scan_voltages = [15000.0, 22500.0, 30000.0, 37500.0, 45000.0]

        def voltage_scan() -> list[Any]:
            with torch.no_grad():
                return [
                    backend.propagate_z(
                        state,
                        z_stop,
                        n_steps=256,
                        forces=(
                            Segment(
                                lens_start,
                                lens_stop,
                                StarkQuadrupole(voltage_v, bore_radius, mass),
                            ),
                        ),
                        apertures=(),
                    )
                    for voltage_v in scan_voltages
                ]

        voltage_scan_timing = _timed(
            voltage_scan, torch, selected_device, warmup, repeats
        )
        voltage_scan_results = voltage_scan()
        records.append(
            {
                "backend": "centrex_trajectories.differentiable.StarkQuadrupole",
                "device": selected_device,
                "dtype": str(dtype).replace("torch.", ""),
                "particles": n,
                "component": {
                    "type": "TlF StarkQuadrupole",
                    "voltage_V": voltage,
                    "bore_radius_m": bore_radius,
                    "active_z_m": [lens_start, lens_stop],
                    "detector_z_m": z_stop,
                },
                "n_steps_nominal_full_range": 256,
                "setup_seconds": setup_seconds,
                "forward": timing,
                "voltage_scan": {
                    **voltage_scan_timing,
                    "voltages_V": scan_voltages,
                    "retained_input_bytes": int(state.numel() * state.element_size()),
                    "retained_output_bytes": sum(
                        _retained_result_bytes(scan_result)
                        for scan_result in voltage_scan_results
                    ),
                },
                "failed_trajectories": 0,
                "accuracy_vs_legacy_scipy": {
                    "max_abs_position_m": float(np.max(np.abs(difference[:, :3]))),
                    "rms_position_m": float(np.sqrt(np.mean(difference[:, :3] ** 2))),
                    "max_abs_velocity_m_per_s": float(np.max(np.abs(difference[:, 3:]))),
                    "rms_velocity_m_per_s": float(np.sqrt(np.mean(difference[:, 3:] ** 2))),
                    "max_abs_final_time_s": float(
                        np.max(
                            np.abs(
                                result.final_time.detach().cpu().numpy()
                                - scipy_final_time
                            )
                        )
                    ),
                },
                "retained_input_bytes": int(state.numel() * state.element_size()),
                "retained_output_bytes": _retained_result_bytes(result),
                "peak_memory_bytes": peak_memory,
            }
        )
    return records


def _polynomial_lens_case(
    torch: Any,
    backend: Any,
    n: int,
    state_np: np.ndarray,
    device: str,
    dtype: Any,
    warmup: int,
    repeats: int,
    scipy_cores: int,
    input_distribution: str,
    include_hard_events: bool = False,
) -> list[dict[str, Any]]:
    """Compare parallel SciPy and tensor propagation for the COMSOL-fit polynomial lens."""
    from functools import partial

    from centrex_trajectories.beamline_objects import (
        Bore as LegacyBore,
        ElectrostaticLensPolynomial,
        lens_coeffs_default,
    )
    from centrex_trajectories.data_structures import Coordinates, Force, Velocities
    from centrex_trajectories.differentiable import (
        Bore,
        DoubleRichardsProfile,
        PolynomialElectrostaticLens,
        Segment,
    )
    from centrex_trajectories.particles import TlF
    from centrex_trajectories.polynomials import Polynomial2D
    from centrex_trajectories.propagation_ode import propagate_ODE_trajectories
    from centrex_trajectories.propagation_options import PropagationOptions
    from centrex_trajectories.utils import double_richards_symmetric

    mass = TlF().mass
    z_stop = 1.5
    lens_start, lens_stop = 0.25, 0.75
    lens_middle = (lens_start + lens_stop) / 2
    voltage, bore_radius = 30000.0, 0.022225
    # Fitted to the axial COMSOL profile in the extended beamline example.
    profile_parameters = {
        "c1": -0.2772285477882198,
        "c2": 0.2772285477882198,
        "y0": 0.0,
        "dy": 1.0,
        "Q": 0.17549989486349324,
        "B": 199.16917527732758,
        "nu": 3.3589614392622846,
    }
    legacy_profile = partial(double_richards_symmetric, **profile_parameters)
    legacy_bore = LegacyBore(0.0, 0.0, lens_start, lens_stop - lens_start, bore_radius)
    legacy_lens = ElectrostaticLensPolynomial(
        "benchmark polynomial COMSOL lens",
        [legacy_bore],
        lens_start,
        lens_stop,
        voltage,
        bore_radius,
        potential_xy=Polynomial2D(kx=6, ky=6, coeffs=lens_coeffs_default),
        potential_z=lambda z: legacy_profile(z - lens_middle),
    )
    tensor_profile = DoubleRichardsProfile(**profile_parameters)
    tensor_force = PolynomialElectrostaticLens.from_legacy(
        legacy_lens,
        mass=mass,
        potential_z=lambda z: tensor_profile(z - lens_middle),
        potential_z_derivative=lambda z: tensor_profile.derivative(z - lens_middle),
        legacy_force="fast",
    )
    tensor_segment = Segment(lens_start, lens_stop, tensor_force)
    tensor_bore = Bore(0.0, 0.0, lens_start, lens_stop, bore_radius)

    def zero_force(
        time: float, x: float, y: float, z: float
    ) -> tuple[float, float, float]:
        del time, x, y, z
        return (0.0, 0.0, 0.0)

    def scipy_forward() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        active_ids = np.arange(n, dtype=np.int64)
        current = state_np.copy()
        times = np.zeros(n, dtype=np.float64)
        for plane, force_fn, events in (
            (lens_start, zero_force, ()),
            (lens_stop, legacy_lens.force_fast_scalar, (legacy_bore.collision_event_function,)),
            (z_stop, zero_force, ()),
        ):
            trajectories = propagate_ODE_trajectories(
                times,
                Coordinates(current[:, 0], current[:, 1], current[:, 2]),
                Velocities(current[:, 3], current[:, 4], current[:, 5]),
                plane,
                mass,
                force_fn,
                Force(0.0, 0.0, 0.0),
                events=list(events),
                options=PropagationOptions(n_cores=scipy_cores, verbose=False),
            )
            reached_plane = np.asarray(
                [np.isclose(trajectory.y[2, -1], plane, rtol=0.0, atol=1e-10)
                 for trajectory in trajectories],
                dtype=bool,
            )
            current = np.stack([trajectory.y[:, -1] for trajectory in trajectories])
            times = np.asarray([trajectory.t[-1] for trajectory in trajectories])
            active_ids = active_ids[reached_plane]
            current = current[reached_plane]
            times = times[reached_plane]
            if active_ids.size == 0:
                break
        return active_ids, current, times

    scipy_timing = _timed(scipy_forward, torch, "cpu", warmup, repeats)
    scipy_ids, scipy_state, scipy_final_time = scipy_forward()
    scipy_survival = np.zeros(n, dtype=bool)
    scipy_survival[scipy_ids] = True
    scipy_record = {
        "backend": "legacy scipy.solve_ivp per-particle polynomial lens ODE",
        "device": "cpu",
        "particles": n,
        "solver": f"RK45, rtol=1e-7, atol=1e-7, joblib n_cores={scipy_cores}, LokyBackend",
        "forward": scipy_timing,
        "survivors": int(scipy_ids.size),
        "rejected_by_bore": int(n - scipy_ids.size),
        "retained_input_bytes": int(state_np.nbytes),
        "retained_output_bytes": int(scipy_state.nbytes + scipy_final_time.nbytes),
        "peak_memory_bytes": None,
    }
    common_params = {
        "model": "COMSOL-fit PolynomialElectrostaticLens using package lens_coeffs_default",
        "transverse_coefficients_source": "Examples/CeNTREX lens test extended beamline comsol field.ipynb potential_xy_coefficients; numerically identical to centrex_trajectories.beamline_objects.lens_coeffs_default",
        "axial_profile_source": "same notebook args_double_richards",
        "axial_profile_parameters": profile_parameters,
        "axial_profile_coordinate_origin_m": lens_middle,
        "voltage_V": voltage,
        "lens_z_bounds_m": [lens_start, lens_stop],
        "bore": {"center_m": [0.0, 0.0], "radius_m": bore_radius,
                 "collision_model": "finite cylindrical side wall; no end caps"},
        "legacy_force": "fast (matches propagation force_fast_scalar; ignores axial-force approximation)",
        "input_distribution": input_distribution,
    }
    records = [{**scipy_record, **common_params}]

    for selected_device in ([device] if device != "both" else ["cpu", "cuda"]):
        if selected_device == "cuda" and not torch.cuda.is_available():
            continue
        state = torch.as_tensor(state_np, dtype=dtype, device=selected_device)

        def tensor_forward(n_steps: int = 256, record_path: bool = False) -> Any:
            with torch.no_grad():
                return backend.propagate_z(
                    state,
                    z_stop,
                    n_steps=n_steps,
                    forces=(tensor_segment,),
                    volumes=(tensor_bore,),
                    record_path=record_path,
                )

        if selected_device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(selected_device)
        timing = _timed(lambda: tensor_forward(256), torch, selected_device, warmup, repeats)
        result = tensor_forward(256)
        propagated = result.final_state.detach().cpu().numpy()
        tensor_survival = result.hard_survival.detach().cpu().numpy().astype(bool)
        actual_ids = np.flatnonzero(tensor_survival)
        common_ids = np.intersect1d(scipy_ids, actual_ids, assume_unique=True)
        tensor_output = propagated[common_ids]
        scipy_positions = np.searchsorted(scipy_ids, common_ids)
        scipy_common = scipy_state[scipy_positions]
        time_output = result.final_time.detach().cpu().numpy()[common_ids]
        scipy_common_times = scipy_final_time[scipy_positions]
        errors = {
            "common_survivors": int(common_ids.size),
            "survival_count_difference": int(actual_ids.size - scipy_ids.size),
            "scipy_only_survivor_ids": np.flatnonzero(scipy_survival & ~tensor_survival).tolist(),
            "tensor_only_survivor_ids": np.flatnonzero(tensor_survival & ~scipy_survival).tolist(),
            "max_abs_position_m": (
                float(np.max(np.abs(tensor_output[:, :3] - scipy_common[:, :3])))
                if common_ids.size else None
            ),
            "max_abs_velocity_m_per_s": (
                float(np.max(np.abs(tensor_output[:, 3:] - scipy_common[:, 3:])))
                if common_ids.size else None
            ),
            "max_abs_final_time_s": (
                float(np.max(np.abs(time_output - scipy_common_times)))
                if common_ids.size else None
            ),
        }
        if common_ids.size:
            per_particle_position_error = np.max(
                np.abs(tensor_output[:, :3] - scipy_common[:, :3]), axis=1
            )
            worst_position_index = int(np.argmax(per_particle_position_error))
            errors["max_abs_position_component_m"] = float(
                per_particle_position_error[worst_position_index]
            )
            errors["worst_position_particle_id"] = int(common_ids[worst_position_index])
            errors["rms_position_component_m"] = float(
                np.sqrt(np.mean((tensor_output[:, :3] - scipy_common[:, :3]) ** 2))
            )

        collision_margin_diagnostics = None
        disagreement_ids = np.flatnonzero(scipy_survival != tensor_survival)
        if disagreement_ids.size:
            diagnostic = tensor_forward(256, record_path=True)
            path = diagnostic.sampled_states.detach()
            path_z = diagnostic.sampled_z.detach()
            in_bore = (path_z >= lens_start) & (path_z <= lens_stop)
            bore_steps = int(in_bore.sum().item())
            margins = tensor_bore.signed_margin(
                path[in_bore].reshape(-1, 6)
            ).reshape(bore_steps, n)
            min_margin = margins.min(dim=0).values.detach().cpu().numpy()
            entry_flight_time = (lens_start - state_np[:, 2]) / state_np[:, 5]
            entry_x = state_np[:, 0] + state_np[:, 3] * entry_flight_time
            entry_y = state_np[:, 1] + state_np[:, 4] * entry_flight_time
            entry_margin = bore_radius - np.hypot(entry_x, entry_y)
            collision_margin_diagnostics = [
                {
                    "particle_id": int(particle_id),
                    "scipy_survived": bool(scipy_survival[particle_id]),
                    "tensor_survived": bool(tensor_survival[particle_id]),
                    "bore_entry_margin_m": float(entry_margin[particle_id]),
                    "tensor_min_sampled_bore_margin_m": float(min_margin[particle_id]),
                }
                for particle_id in disagreement_ids
            ]

        step_convergence: list[dict[str, Any]] = []
        if n == 10000 and input_distribution.startswith("common source"):
            for convergence_steps in (512, 1024):
                convergence_timing = _timed(
                    lambda: tensor_forward(convergence_steps),
                    torch,
                    selected_device,
                    warmup,
                    repeats,
                )
                convergence_result = tensor_forward(convergence_steps)
                convergence_state = convergence_result.final_state.detach().cpu().numpy()
                convergence_survival = (
                    convergence_result.hard_survival.detach().cpu().numpy().astype(bool)
                )
                convergence_ids = np.flatnonzero(convergence_survival)
                convergence_common_ids = np.intersect1d(
                    scipy_ids, convergence_ids, assume_unique=True
                )
                convergence_sc_idx = np.searchsorted(scipy_ids, convergence_common_ids)
                convergence_position_errors = (
                    np.abs(
                        convergence_state[convergence_common_ids, :3]
                        - scipy_state[convergence_sc_idx, :3]
                    )
                    if convergence_common_ids.size else np.empty((0, 3))
                )
                convergence_velocity_errors = (
                    np.abs(
                        convergence_state[convergence_common_ids, 3:]
                        - scipy_state[convergence_sc_idx, 3:]
                    )
                    if convergence_common_ids.size else np.empty((0, 3))
                )
                convergence_per_particle = (
                    convergence_position_errors.max(axis=1)
                    if convergence_common_ids.size else np.empty(0)
                )
                worst_convergence_index = (
                    int(np.argmax(convergence_per_particle))
                    if convergence_common_ids.size else None
                )
                convergence_time = convergence_result.final_time.detach().cpu().numpy()
                step_convergence.append({
                    "n_steps": convergence_steps,
                    "forward": convergence_timing,
                    "survivors": int(convergence_ids.size),
                    "common_survivors": int(convergence_common_ids.size),
                    "survival_count_difference": int(
                        convergence_ids.size - scipy_ids.size
                    ),
                    "max_abs_position_component_m": (
                        float(convergence_per_particle[worst_convergence_index])
                        if worst_convergence_index is not None else None
                    ),
                    "worst_position_particle_id": (
                        int(convergence_common_ids[worst_convergence_index])
                        if worst_convergence_index is not None else None
                    ),
                    "rms_position_component_m": (
                        float(np.sqrt(np.mean(convergence_position_errors**2)))
                        if convergence_common_ids.size else None
                    ),
                    "max_abs_velocity_m_per_s": (
                        float(convergence_velocity_errors.max())
                        if convergence_common_ids.size else None
                    ),
                    "max_abs_final_time_s": (
                        float(np.max(np.abs(
                            convergence_time[convergence_common_ids]
                            - scipy_final_time[convergence_sc_idx]
                        )))
                        if convergence_common_ids.size else None
                    ),
                })
        records.append({
            "backend": "centrex_trajectories.differentiable.PolynomialElectrostaticLens",
            "device": selected_device,
            "dtype": str(dtype).replace("torch.", ""),
            "particles": n,
            "solver": "fixed-step RK4, 256 steps; segmented at lens bounds; finite Bore volume",
            "forward": timing,
            "survivors": int(actual_ids.size),
            "rejected_by_bore": int(n - actual_ids.size),
            "accuracy_vs_legacy_scipy_on_common_survivors": errors,
            "collision_disagreement_diagnostics": collision_margin_diagnostics,
            **({"step_convergence_vs_legacy_scipy": step_convergence} if step_convergence else {}),
            "peak_memory_bytes": (
                int(torch.cuda.max_memory_allocated(selected_device))
                if selected_device.startswith("cuda") else None
            ),
            "retained_input_bytes": int(state.numel() * state.element_size()),
            "retained_output_bytes": _retained_result_bytes(result),
            **common_params,
        })
        if include_hard_events:
            def hard_forward() -> Any:
                with torch.no_grad():
                    return backend.propagate_z_hard(
                        state,
                        z_stop,
                        n_steps=256,
                        forces=(tensor_segment,),
                        volumes=(tensor_bore,),
                        collision_detection="events",
                        collision_substeps=8,
                    )

            hard_timing = _timed(hard_forward, torch, selected_device, warmup, repeats)
            hard_result = hard_forward()
            hard_ids = hard_result.particle_ids.detach().cpu().numpy()
            records.append({
                "backend": "centrex_trajectories.differentiable.propagate_z_hard",
                "device": selected_device,
                "dtype": str(dtype).replace("torch.", ""),
                "particles": n,
                "solver": "fixed-step RK4, 256 steps; hard pruning; eight Hermite event probes",
                "forward": hard_timing,
                "survivors": int(hard_ids.size),
                "rejected_by_bore": int(n - hard_ids.size),
                "survivor_id_parity_with_dense": bool(np.array_equal(hard_ids, actual_ids)),
                "scipy_only_survivor_ids": np.setdiff1d(scipy_ids, hard_ids).tolist(),
                "tensor_only_survivor_ids": np.setdiff1d(hard_ids, scipy_ids).tolist(),
                **common_params,
            })
    return records


def _large_forward_case(
    torch: Any,
    backend: Any,
    n: int,
    state_np: np.ndarray,
    device: str,
    dtype: Any,
    warmup: int,
    repeats: int,
    harmonic: bool,
) -> dict[str, Any]:
    setup_start = time.perf_counter()
    if harmonic:
        # The repository's NumPy fixed-step reference stores float64 states;
        # keep this comparison at matching precision even if drift workloads
        # were requested in float32.
        dtype = torch.float64
    state = torch.as_tensor(state_np, dtype=dtype, device=device)
    force = backend.HarmonicForce(omega2=(900.0, 0.0, 0.0)) if harmonic else None
    _sync(torch, device)
    setup_seconds = time.perf_counter() - setup_start
    forces = (force,) if force is not None else ()

    def forward() -> Any:
        with torch.no_grad():
            return backend.propagate_z(
                state,
                1.0,
                n_steps=128,
                forces=forces,
                apertures=(),
            )

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    timing = _timed(forward, torch, device, warmup, repeats)
    result = forward()
    actual = result.final_state.detach().cpu().numpy()
    exact, exact_time = (
        _reference_harmonic_x(state_np, 1.0, 30.0)
        if harmonic
        else _reference_drift(state_np, 1.0)
    )
    final_time = result.final_time.detach().cpu().numpy()
    numpy_comparison: dict[str, Any] | None = None
    if harmonic:
        numpy_forward = lambda: _existing_numpy_harmonic(state_np, 1.0, 30.0, 128)
        numpy_timing = _timed(numpy_forward, torch, "cpu", warmup, repeats)
        numpy_state, numpy_time = numpy_forward()
        numpy_comparison = {
            "backend": "centrex_trajectories.propagation_ode_vectorized.rk4_batch_fixed_steps",
            "device": "cpu",
            "dtype": "float64",
            "n_steps": 128,
            "forward": numpy_timing,
            "accuracy_vs_torch": {
                "max_abs_position_m": float(
                    np.max(np.abs(numpy_state[:, :3] - actual[:, :3]))
                ),
                "max_abs_velocity_m_per_s": float(
                    np.max(np.abs(numpy_state[:, 3:] - actual[:, 3:]))
                ),
                "max_abs_flight_time_s": float(
                    np.max(np.abs(numpy_time - final_time))
                ),
            },
            "retained_input_bytes": int(state_np.nbytes),
            "retained_output_bytes": int(numpy_state.nbytes + numpy_time.nbytes),
            "peak_memory_bytes": None,
        }
    return {
        "backend": "centrex_trajectories.differentiable.propagate_z",
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "particles": n,
        "workload": "harmonic endpoint forward" if harmonic else "drift endpoint forward",
        "n_steps": 128,
        "requested_sample_planes": "start and final plane only",
        "setup_seconds": setup_seconds,
        "forward": timing,
        "accuracy_vs_analytic": {
            "max_abs_position_m": float(np.max(np.abs(actual[:, :3] - exact[:, :3]))),
            "max_abs_velocity_m_per_s": float(np.max(np.abs(actual[:, 3:] - exact[:, 3:]))),
            "max_abs_flight_time_s": float(np.max(np.abs(final_time - exact_time))),
        },
        "retained_input_bytes": int(state.numel() * state.element_size()),
        "retained_output_bytes": _retained_result_bytes(result),
        "peak_memory_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if device.startswith("cuda") else None
        ),
        "numpy_existing_rk4_comparison": numpy_comparison,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    from joblib.parallel import get_active_backend

    active_joblib_backend, _ = get_active_backend()
    try:
        import torch
        from centrex_trajectories import differentiable as backend
    except (ImportError, ModuleNotFoundError) as exc:
        torch = None
        backend = None
        torch_unavailable = f"{type(exc).__name__}: {exc}"
    else:
        torch_unavailable = None

    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git": _git_metadata(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor() or None,
            "logical_cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "scipy": _version("scipy"),
            "joblib": _version("joblib"),
            "joblib_backend": active_joblib_backend.__class__.__name__,
            "torch": getattr(torch, "__version__", None),
            "cuda_available": bool(torch is not None and torch.cuda.is_available()),
            "cuda_device_name": (
                torch.cuda.get_device_name(0)
                if torch is not None and torch.cuda.is_available()
                else None
            ),
            "project_version": _project_version(),
            "installed_distribution_version": _version("centrex-trajectories"),
        },
        "seed": args.seed,
        "workload": {
            "z_stop_m": args.z_stop,
            "particles": args.particles,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "dtype": args.dtype,
            "method": "forward z-plane crossing, 128 steps; no forces or apertures",
            "lens_particles": args.lens_particles,
            "polynomial_lens_particles": args.polynomial_lens_particles,
            "polynomial_collision_particles": args.polynomial_collision_particles,
            "lens_method": (
                "TlF electrostatic quadrupole: legacy SciPy RK45 vs batched "
                "StarkQuadrupole, z=0 to 1.5 m, lens active from 0.25 to 0.75 m"
            ),
            "legacy_scipy_n_cores": args.scipy_cores,
            "polynomial_lens_method": (
                "TlF COMSOL-fit PolynomialElectrostaticLens with DoubleRichardsProfile "
                "and finite Bore, z=0 to 1.5 m, lens active from 0.25 to 0.75 m"
            ),
            "large_drift_particles": args.large_particles,
            "large_harmonic_particles": args.large_harmonic_particles,
        },
        "runs": [],
        "lens_runs": [],
        "polynomial_lens_runs": [],
        "polynomial_collision_runs": [],
        "large_runs": [],
        "skipped": [],
    }
    for n in args.particles:
        initial = _initial_states(n, args.seed)
        result["runs"].append(
            _numpy_case(n, initial, args.z_stop, args.warmup, args.repeats)
        )
        if torch is None or backend is None:
            result["skipped"].append(
                {
                    "backend": "torch_differentiable",
                    "device": "cpu and cuda",
                    "particles": n,
                    "reason": torch_unavailable,
                }
            )
            continue
        dtype = torch.float64 if args.dtype == "float64" else torch.float32
        devices = ["cpu"]
        if args.cuda and torch.cuda.is_available():
            devices.append("cuda")
        elif args.cuda:
            result["skipped"].append(
                {"backend": "torch_differentiable", "device": "cuda", "particles": n,
                 "reason": "CUDA requested but torch.cuda.is_available() is false"}
            )
        for device in devices:
            try:
                result["runs"].append(
                    _torch_case(
                        torch, backend, n, initial, args.z_stop, device, dtype,
                        args.warmup, args.repeats,
                    )
                )
            except Exception as exc:  # Record partial support without hiding its cause.
                result["skipped"].append(
                    {"backend": "torch_differentiable", "device": device,
                     "particles": n, "reason": f"{type(exc).__name__}: {exc}"}
                )
    if torch is not None and backend is not None:
        dtype = torch.float64 if args.dtype == "float64" else torch.float32
        for n in args.lens_particles:
            lens_initial = _initial_states(n, args.seed)
            try:
                result["lens_runs"].extend(
                    _lens_case(
                        torch, backend, n, lens_initial,
                        "both" if args.cuda else "cpu", dtype,
                        args.warmup, args.repeats, args.scipy_cores,
                    )
                )
            except Exception as exc:
                result["skipped"].append(
                    {"backend": "legacy_scipy_vs_differentiable_stark_lens",
                     "device": "cpu and cuda", "particles": n,
                     "reason": f"{type(exc).__name__}: {exc}"}
                )
        for n in args.polynomial_collision_particles:
            collision_initial = _initial_states(n, args.seed)
            near_wall_count = n // 2
            collision_initial[:near_wall_count, 0] = 0.018
            collision_initial[:near_wall_count, 1] = 0.0
            collision_initial[:near_wall_count, 3] = 1.5
            collision_initial[:near_wall_count, 4] = 0.0
            try:
                result["polynomial_collision_runs"].extend(
                    _polynomial_lens_case(
                        torch, backend, n, collision_initial,
                        "both" if args.cuda else "cpu", dtype,
                        args.warmup, args.repeats, args.scipy_cores,
                        f"half source particles at x=18 mm with vx=1.5 m/s outward; remainder common source distribution (n_near_wall={near_wall_count})",
                    )
                )
            except Exception as exc:
                result["skipped"].append(
                    {"backend": "legacy_scipy_vs_differentiable_polynomial_lens_bore_stress",
                     "device": "cpu and cuda", "particles": n,
                     "reason": f"{type(exc).__name__}: {exc}"}
                )
        for n in args.polynomial_lens_particles:
            lens_initial = _initial_states(n, args.seed)
            try:
                result["polynomial_lens_runs"].extend(
                    _polynomial_lens_case(
                        torch, backend, n, lens_initial,
                        "both" if args.cuda else "cpu", dtype,
                        args.warmup, args.repeats, args.scipy_cores,
                        "common source distribution: x/y normal sigma=1 mm; vx/vy normal sigma=0.01 m/s",
                    )
                )
            except Exception as exc:
                result["skipped"].append(
                    {"backend": "legacy_scipy_vs_differentiable_polynomial_lens",
                     "device": "cpu and cuda", "particles": n,
                     "reason": f"{type(exc).__name__}: {exc}"}
                )
        large_devices = ["cpu"]
        if args.cuda:
            if torch.cuda.is_available():
                large_devices.append("cuda")
            else:
                result["skipped"].append(
                    {"backend": "large differentiable forward", "device": "cuda",
                     "particles": args.large_particles + args.large_harmonic_particles,
                     "reason": "CUDA requested but torch.cuda.is_available() is false"}
                )
        for n, harmonic in [
            *((n, False) for n in args.large_particles),
            *((n, True) for n in args.large_harmonic_particles),
        ]:
            large_initial = _initial_states(n, args.seed)
            for device in large_devices:
                try:
                    result["large_runs"].append(
                        _large_forward_case(
                            torch, backend, n, large_initial, device, dtype,
                            args.warmup, args.repeats, harmonic,
                        )
                    )
                except Exception as exc:
                    if device.startswith("cuda") and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    result["skipped"].append(
                        {"backend": "large differentiable forward",
                         "device": device, "particles": n,
                         "workload": "harmonic" if harmonic else "drift",
                         "reason": f"{type(exc).__name__}: {exc}"}
                    )
    else:
        result["skipped"].append(
            {"backend": "legacy_scipy_vs_differentiable_stark_lens",
             "device": "cpu and cuda", "particles": args.lens_particles,
             "reason": torch_unavailable}
        )
        result["skipped"].append(
            {"backend": "large differentiable forward", "device": "cpu and cuda",
             "particles": args.large_particles + args.large_harmonic_particles,
             "reason": torch_unavailable}
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, nargs="+", default=[1000, 10000])
    parser.add_argument("--lens-particles", type=int, nargs="+", default=[100, 1000])
    parser.add_argument("--polynomial-lens-particles", type=int, nargs="+", default=[100, 1000])
    parser.add_argument("--polynomial-collision-particles", type=int, nargs="+", default=[1000])
    parser.add_argument("--large-particles", type=int, nargs="+", default=[1000000])
    parser.add_argument("--large-harmonic-particles", type=int, nargs="+", default=[100000])
    parser.add_argument("--z-stop", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--scipy-cores", type=int, default=8,
        help="joblib workers for each legacy SciPy lens batch (default: common lens example setting, 8)",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--cuda", action="store_true", help="also benchmark CUDA when available")
    parser.add_argument("--output", type=Path, help="write JSON result to this path")
    args = parser.parse_args()
    if (
        args.warmup < 0
        or args.repeats < 1
        or args.scipy_cores == 0
        or any(n < 1 for n in args.particles)
        or any(n < 1 for n in args.lens_particles)
        or any(n < 1 for n in args.polynomial_lens_particles)
        or any(n < 1 for n in args.polynomial_collision_particles)
        or any(n < 1 for n in args.large_particles)
        or any(n < 1 for n in args.large_harmonic_particles)
    ):
        parser.error("warmup must be nonnegative; repeats and particle counts must be positive")
    result = run(args)
    payload = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + os.linesep, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
