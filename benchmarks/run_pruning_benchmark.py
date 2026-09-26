"""Compare dense and hard-pruned propagation on a collision-heavy lens stage.

Run from the repository root, for example::

    python benchmarks/run_pruning_benchmark.py --output benchmarks/results/pruning-run.json

The workload uses the packaged TlF COMSOL-fit polynomial lens, an early thin
aperture, and a finite cylindrical bore. Results are measurements for the
recorded machine and workload, not general speed guarantees.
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
from typing import Any, Callable

import numpy as np


SEED = 20260926
SCHEMA_VERSION = 1
Z_STOP = 1.0
APERTURE_Z = 0.10
LENS_START = 0.25
LENS_STOP = 0.75
VOLTAGE = 30000.0
BORE_RADIUS = 0.022225
TRANSPORT_BORE_START = 0.12
TRANSPORT_BORE_STOP = 0.22
TRANSPORT_BORE_RADIUS = 0.0042
N_STEPS = 128
APERTURE_RADII = {"severe": 0.0045, "mild": 0.018}
SOURCE_SIGMAS = {"severe": 0.008, "mild": 0.001}
PROFILE_PARAMETERS = {
    "c1": -0.2772285477882198,
    "c2": 0.2772285477882198,
    "y0": 0.0,
    "dy": 1.0,
    "Q": 0.17549989486349324,
    "B": 199.16917527732758,
    "nu": 3.3589614392622846,
}


def _git_metadata() -> dict[str, Any]:
    def run(*args: str, binary: bool = False) -> Any:
        try:
            value = subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL)
            return value if binary else value.decode("utf-8", errors="replace").strip()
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


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _project_version() -> str | None:
    try:
        with Path("pyproject.toml").open("rb") as source:
            return tomllib.load(source)["project"]["version"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return None


def _initial_states(n: int, seed: int, severity: str) -> np.ndarray:
    """Seeded TlF-like source in [x,y,z,vx,vy,vz] SI order."""
    rng = np.random.default_rng(seed)
    state = np.empty((n, 6), dtype=np.float64)
    # A broad source gives meaningful transmission differences at both aperture
    # sizes. Outward transverse velocity also exercises the finite lens bore.
    state[:, :2] = rng.normal(scale=SOURCE_SIGMAS[severity], size=(n, 2))
    state[:, 2] = 0.0
    state[:, 3:5] = rng.normal(scale=0.50, size=(n, 2))
    state[:, 5] = rng.uniform(120.0, 180.0, size=n)
    return state


def _make_physics():
    from functools import partial

    from centrex_trajectories.beamline_objects import (
        ElectrostaticLensPolynomial,
        lens_coeffs_default,
    )
    from centrex_trajectories.differentiable import (
        Bore,
        CircularAperture,
        DoubleRichardsProfile,
        PolynomialElectrostaticLens,
        Segment,
    )
    from centrex_trajectories.particles import TlF
    from centrex_trajectories.polynomials import Polynomial2D
    from centrex_trajectories.utils import double_richards_symmetric

    class BoreLimitedForce:
        """Keep the fitted field within its physically modelled lens bore."""

        def __init__(self, inner_force: Any, radius: float):
            self.inner_force, self.radius = inner_force, radius

        def acceleration(self, time: Any, state: Any) -> Any:
            torch = __import__("torch")
            in_bore = torch.linalg.vector_norm(state[:, :2], dim=1) < self.radius
            safe_xy = torch.where(in_bore[:, None], state[:, :2], torch.zeros_like(state[:, :2]))
            safe_state = torch.cat((safe_xy, state[:, 2:]), dim=1)
            acceleration = self.inner_force.acceleration(time, safe_state)
            return torch.where(in_bore[:, None], acceleration, torch.zeros_like(acceleration))

    mass = TlF().mass
    lens_middle = (LENS_START + LENS_STOP) / 2
    legacy_profile = partial(double_richards_symmetric, **PROFILE_PARAMETERS)
    legacy_lens = ElectrostaticLensPolynomial(
        "benchmark COMSOL-fit polynomial lens",
        [],
        LENS_START,
        LENS_STOP,
        VOLTAGE,
        BORE_RADIUS,
        potential_xy=Polynomial2D(kx=6, ky=6, coeffs=lens_coeffs_default),
        potential_z=lambda z: legacy_profile(z - lens_middle),
    )
    del legacy_profile
    tensor_profile = DoubleRichardsProfile(**PROFILE_PARAMETERS)
    force = PolynomialElectrostaticLens.from_legacy(
        legacy_lens,
        mass=mass,
        potential_z=lambda z: tensor_profile(z - lens_middle),
        potential_z_derivative=lambda z: tensor_profile.derivative(z - lens_middle),
        legacy_force="fast",
    )
    force = BoreLimitedForce(force, BORE_RADIUS)
    return {
        "force": force,
        "forces": (Segment(LENS_START, LENS_STOP, force),),
        "aperture_type": CircularAperture,
        "bore_type": Bore,
        "mass_kg": float(mass),
    }


def _sync(torch: Any, device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def _timed(call: Callable[[], Any], torch: Any, device: str, warmup: int, repeats: int):
    for _ in range(warmup):
        call()
    _sync(torch, device)
    seconds: list[float] = []
    for _ in range(repeats):
        _sync(torch, device)
        start = time.perf_counter()
        call()
        _sync(torch, device)
        seconds.append(time.perf_counter() - start)
    return {
        "median_seconds": float(np.median(seconds)),
        "min_seconds": float(np.min(seconds)),
        "max_seconds": float(np.max(seconds)),
        "raw_seconds": seconds,
        "warmup": warmup,
        "repeats": repeats,
    }


def _numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _tensor_bytes(result: Any) -> int:
    """Count unique storages retained anywhere in the public result object."""
    storages: dict[tuple[str, int, int], int] = {}

    def visit(value: Any) -> None:
        if hasattr(value, "untyped_storage"):
            storage = value.untyped_storage()
            size = int(storage.nbytes())
            key = (str(value.device), int(storage.data_ptr()), size)
            storages[key] = size
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit(item)
        elif hasattr(value, "__dict__"):
            for item in vars(value).values():
                visit(item)

    visit(result)
    return sum(storages.values())


def _id_digest(ids: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(ids).view(np.uint8)).hexdigest()


def _stage_counts(result: Any, aperture: Any, n: int) -> dict[str, int]:
    source_ids = _numpy(getattr(result, "source_particle_ids", np.arange(n))).astype(np.int64)
    hard = _numpy(result.hard_survival).astype(bool)
    rejected_aperture = 0
    rejection_kind = getattr(result, "rejection_kind", None)
    if rejection_kind is not None:
        kinds = _numpy(rejection_kind)
        rejected_aperture = int(np.count_nonzero(kinds == 1))
        rejected_volume = int(np.count_nonzero(kinds == 2))
    else:
        rejected_volume = 0

    sampled_z = _numpy(result.sampled_z)
    aperture_idx = int(np.argmin(np.abs(sampled_z - APERTURE_Z)))
    transport_idx = int(np.argmin(np.abs(sampled_z - TRANSPORT_BORE_STOP)))
    bore_exit_idx = int(np.argmin(np.abs(sampled_z - LENS_STOP)))
    samples = getattr(result, "sampled_states", None)
    if isinstance(samples, (tuple, list)):
        ids_samples = getattr(result, "sampled_particle_ids", None)
        if ids_samples is not None:
            sample_ids = _numpy(ids_samples[aperture_idx]).astype(np.int64)
            active_at_aperture = int(sample_ids.size)
            active_after_transport = int(_numpy(ids_samples[transport_idx]).size)
            active_after_bore = int(_numpy(ids_samples[bore_exit_idx]).size)
        else:
            active_at_aperture = int(n - rejected_aperture)
            active_after_transport = int(np.count_nonzero(hard))
            active_after_bore = int(np.count_nonzero(hard))
    else:
        sampled_survival = getattr(result, "sampled_hard_survival", None)
        if sampled_survival is not None:
            sampled_survival_np = _numpy(sampled_survival).astype(bool)
            active_at_aperture = int(np.count_nonzero(sampled_survival_np[aperture_idx]))
            active_after_transport = int(np.count_nonzero(sampled_survival_np[transport_idx]))
            active_after_bore = int(np.count_nonzero(sampled_survival_np[bore_exit_idx]))
        else:
            sample = _numpy(samples[aperture_idx])
            active_at_aperture = int(np.count_nonzero(_numpy(aperture.hard_acceptance(sample))))
            active_after_transport = int(np.count_nonzero(hard))
            active_after_bore = int(np.count_nonzero(hard))
    if rejection_kind is None:
        rejected_aperture = n - active_at_aperture
        rejected_volume = active_at_aperture - active_after_bore
    return {
        "input": n,
        "after_early_aperture": active_at_aperture,
        "rejected_at_aperture": rejected_aperture,
        "after_upstream_transport_bore": active_after_transport,
        "after_bore": active_after_bore,
        "rejected_by_bore": rejected_volume,
        "final_survivors": int(np.count_nonzero(hard)),
        "source_id_count": int(source_ids.size),
    }


def _case(
    torch: Any,
    backend: Any,
    state_np: np.ndarray,
    device: str,
    dtype: Any,
    severity: str,
    warmup: int,
    repeats: int,
    n_steps: int,
) -> dict[str, Any]:
    n = int(state_np.shape[0])
    physics = _make_physics()
    aperture = physics["aperture_type"](APERTURE_Z, APERTURE_RADII[severity])
    bore = physics["bore_type"](0.0, 0.0, LENS_START, LENS_STOP, BORE_RADIUS)
    transport_bore = physics["bore_type"](
        0.0, 0.0, TRANSPORT_BORE_START, TRANSPORT_BORE_STOP, TRANSPORT_BORE_RADIUS
    )
    state = torch.as_tensor(state_np, dtype=dtype, device=device)
    ids = torch.arange(n, dtype=torch.int64, device=device)

    def dense_call():
        with torch.no_grad():
            return backend.propagate_z(
                state,
                Z_STOP,
                particle_ids=ids,
                n_steps=n_steps,
                forces=physics["forces"],
                apertures=(aperture,),
                volumes=(transport_bore, bore),
                z_save=(APERTURE_Z, TRANSPORT_BORE_STOP, LENS_STOP),
            )

    hard_fn = getattr(backend, "propagate_z_hard", None)
    if hard_fn is None:
        hard_fn = getattr(backend, "propagate_z_pruned", None)
    if hard_fn is None:
        raise RuntimeError("differentiable backend has no hard-pruned propagation API")

    def hard_call():
        with torch.no_grad():
            return hard_fn(
                state,
                Z_STOP,
                particle_ids=ids,
                n_steps=n_steps,
                forces=physics["forces"],
                apertures=(aperture,),
                volumes=(transport_bore, bore),
                z_save=(APERTURE_Z, TRANSPORT_BORE_STOP, LENS_STOP),
            )

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    dense_timing = _timed(dense_call, torch, device, warmup, repeats)
    dense = dense_call()
    dense_peak = int(torch.cuda.max_memory_allocated(device)) if device.startswith("cuda") else None
    dense_reserved = int(torch.cuda.max_memory_reserved(device)) if device.startswith("cuda") else None
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    hard_timing = _timed(hard_call, torch, device, warmup, repeats)
    hard = hard_call()
    hard_peak = int(torch.cuda.max_memory_allocated(device)) if device.startswith("cuda") else None
    hard_reserved = int(torch.cuda.max_memory_reserved(device)) if device.startswith("cuda") else None

    dense_mask = _numpy(dense.hard_survival).astype(bool)
    hard_mask = _numpy(hard.hard_survival).astype(bool)
    dense_all_ids = _numpy(dense.particle_ids).astype(np.int64)
    dense_ids = dense_all_ids[dense_mask]
    hard_ids = _numpy(hard.particle_ids).astype(np.int64)
    ids_match = np.array_equal(dense_ids, hard_ids) and np.array_equal(dense_mask, hard_mask)
    dense_state = _numpy(dense.final_state)
    hard_state = _numpy(hard.final_state)
    dense_time = _numpy(dense.final_time)
    hard_time = _numpy(hard.final_time)
    dense_state = dense_state[dense_mask]
    dense_time = dense_time[dense_mask]
    dense_order = np.argsort(dense_ids)
    hard_order = np.argsort(hard_ids)
    if ids_match:
        position_error = np.abs(dense_state[dense_order, :3] - hard_state[hard_order, :3])
        velocity_error = np.abs(dense_state[dense_order, 3:] - hard_state[hard_order, 3:])
        time_error = np.abs(dense_time[dense_order] - hard_time[hard_order])
        endpoint = {
            "max_abs_position_m": float(position_error.max(initial=0.0)),
            "rms_position_m": float(np.sqrt(np.mean(position_error**2))) if position_error.size else 0.0,
            "max_abs_velocity_m_per_s": float(velocity_error.max(initial=0.0)),
            "rms_velocity_m_per_s": float(np.sqrt(np.mean(velocity_error**2))) if velocity_error.size else 0.0,
            "max_abs_time_s": float(time_error.max(initial=0.0)),
            "rms_time_s": float(np.sqrt(np.mean(time_error**2))) if time_error.size else 0.0,
        }
    else:
        endpoint = {"comparison": "not computed because survivor ids/masks differ"}

    dense_counts = _stage_counts(dense, aperture, n)
    hard_counts = _stage_counts(hard, aperture, n)
    return {
        "particles": n,
        "severity": severity,
        "early_aperture_radius_m": APERTURE_RADII[severity],
        "source_transverse_sigma_m": SOURCE_SIGMAS[severity],
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "n_steps": n_steps,
        "dense": {
            "backend": "differentiable.propagate_z",
            "timing": dense_timing,
            "stage_counts": dense_counts,
            "peak_cuda_allocated_bytes": dense_peak,
            "peak_cuda_reserved_bytes": dense_reserved,
            "retained_result_bytes": _tensor_bytes(dense),
            "survivor_ids_sha256": _id_digest(dense_ids),
        },
        "hard_pruned": {
            "backend": "differentiable.propagate_z_hard",
            "timing": hard_timing,
            "stage_counts": hard_counts,
            "peak_cuda_allocated_bytes": hard_peak,
            "peak_cuda_reserved_bytes": hard_reserved,
            "retained_result_bytes": _tensor_bytes(hard),
            "survivor_ids_sha256": _id_digest(hard_ids),
        },
        "parity": {
            "survivor_ids_and_masks_equal": bool(ids_match),
            "active_counts_match_at_sampled_stages": dense_counts == hard_counts,
            "dense_stage_counts": dense_counts,
            "hard_stage_counts": hard_counts,
            "dense_survivors": int(dense_ids.size),
            "hard_survivors": int(hard_ids.size),
            "endpoint_errors_on_survivors": endpoint,
            "speedup_dense_over_hard": (
                dense_timing["median_seconds"] / hard_timing["median_seconds"]
                if hard_timing["median_seconds"] > 0
                else None
            ),
        },
        "physics": {
            "model": "TlF COMSOL-fit PolynomialElectrostaticLens (legacy fast-force mapping)",
            "force_guard": "BoreLimitedForce: field evaluated at the axis and set to zero for RK states outside the 22.225 mm lens bore; matches Examples/differentiable/comsol_polynomial_lens.py",
            "voltage_V": VOLTAGE,
            "mass_kg": physics["mass_kg"],
            "lens_z_bounds_m": [LENS_START, LENS_STOP],
            "bore": {"center_m": [0.0, 0.0], "radius_m": BORE_RADIUS},
            "upstream_transport_bore": {
                "z_bounds_m": [TRANSPORT_BORE_START, TRANSPORT_BORE_STOP],
                "radius_m": TRANSPORT_BORE_RADIUS,
            },
            "aperture_z_m": APERTURE_Z,
            "endpoint_z_m": Z_STOP,
            "initial_distribution": f"x/y Gaussian sigma {SOURCE_SIGMAS[severity] * 1000:g} mm; vx/vy Gaussian sigma 0.50 m/s; vz uniform 120–180 m/s",
        },
    }


def _environment(torch: Any | None) -> dict[str, Any]:
    cuda = None
    if torch is not None and torch.cuda.is_available():
        cuda = {
            "available": True,
            "torch_cuda_version": torch.version.cuda,
            "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        }
    else:
        cuda = {"available": False}
    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "numpy": np.__version__,
        "torch": _package_version("torch"),
        "project_version": _project_version(),
        "cuda": cuda,
        "git": _git_metadata(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, nargs="+", default=[10_000, 100_000, 1_000_000])
    parser.add_argument("--devices", nargs="+", choices=("cpu", "cuda"), default=["cpu", "cuda"])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--n-steps", type=int, default=N_STEPS)
    parser.add_argument("--severities", nargs="+", choices=("severe", "mild"), default=["severe", "mild"])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/pruning-run.json"))
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1 or args.n_steps < 1 or any(n < 1 for n in args.particles):
        parser.error("particle counts, repeats, and n-steps must be positive; warmup must be nonnegative")

    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "benchmark": "dense versus hard-pruned finite-volume propagation",
        "seed": args.seed,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "n_steps": args.n_steps,
        "dtype": args.dtype,
        "input_sizes": args.particles,
        "severities": args.severities,
        "environment": None,
        "runs": [],
        "skipped": [],
    }
    try:
        import torch
        from centrex_trajectories import differentiable as backend
    except Exception as exc:
        result["environment"] = _environment(None)
        result["skipped"].append({"reason": f"PyTorch backend import failed: {type(exc).__name__}: {exc}"})
    else:
        result["environment"] = _environment(torch)
        dtype = torch.float64 if args.dtype == "float64" else torch.float32
        device_list = list(args.devices)
        if "cuda" in device_list and not torch.cuda.is_available():
            device_list.remove("cuda")
            result["skipped"].append({"device": "cuda", "reason": "CUDA requested but torch.cuda.is_available() is false"})
        for n in args.particles:
            for severity in args.severities:
                state = _initial_states(n, args.seed, severity)
                for device in device_list:
                    try:
                        result["runs"].append(
                            _case(
                                torch, backend, state, device, dtype, severity,
                                args.warmup, args.repeats, args.n_steps,
                            )
                        )
                    except Exception as exc:
                        if device.startswith("cuda") and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        result["skipped"].append({
                            "particles": n,
                            "severity": severity,
                            "device": device,
                            "reason": f"{type(exc).__name__}: {exc}",
                        })
    payload = json.dumps(result, indent=2, sort_keys=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload + os.linesep, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
