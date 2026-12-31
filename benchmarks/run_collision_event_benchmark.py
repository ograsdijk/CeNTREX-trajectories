"""Validate finite-wall crossing localization and measure event-mode cost.

Run from the repository root::

    python benchmarks/run_collision_event_benchmark.py \
      --output benchmarks/results/collision-events-local.json

The exact regression trajectory is x(z)=4z(1-z), with a bore radius of 0.5 m.
It exits the bore and re-enters before z=1, while both endpoints are clear.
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


SCHEMA_VERSION = 1
SEED = 20260926
Z_START = 0.0
Z_STOP = 1.0
BORE_RADIUS = 0.5
ACCELERATION_X = -8.0
INITIAL_X = 0.0
INITIAL_VX = 4.0
INITIAL_VZ = 1.0
ANALYTIC_FIRST_CROSSING_Z = (1.0 - np.sqrt(0.5)) / 2.0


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


def _environment() -> dict[str, Any]:
    try:
        with Path("pyproject.toml").open("rb") as file:
            project_version = tomllib.load(file)["project"]["version"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        project_version = None
    try:
        torch_version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        torch_version = None
    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "project_version": project_version,
        "installed_distribution_version": _distribution_version("centrex-trajectories"),
        "numpy": np.__version__,
        "torch": torch_version,
        "cuda_available": _cuda_available(),
        "cuda_device": _cuda_device_name(),
        "git": _git_metadata(),
    }


def _distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _cuda_device_name() -> str | None:
    if not _cuda_available():
        return None
    import torch
    return torch.cuda.get_device_name(0)


def _synchronize(torch: Any, device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def _timed(
    function: Callable[[], Any], torch: Any | None, device: str, warmups: int, repeats: int
) -> dict[str, Any]:
    for _ in range(warmups):
        function()
        if torch is not None:
            _synchronize(torch, device)
    samples = []
    for _ in range(repeats):
        if torch is not None:
            _synchronize(torch, device)
        started = time.perf_counter()
        function()
        if torch is not None:
            _synchronize(torch, device)
        samples.append(time.perf_counter() - started)
    return {
        "samples_seconds": samples,
        "median_seconds": float(np.median(samples)),
        "min_seconds": float(np.min(samples)),
        "max_seconds": float(np.max(samples)),
        "warmups": warmups,
        "repeats": repeats,
    }


def _scipy_run(state: np.ndarray, radius: float, acceleration_x: float = ACCELERATION_X) -> dict[str, Any]:
    """Return the independent SciPy result for one bore on the axis."""
    try:
        from .scipy_reference import ConstantAcceleration, propagate
    except ImportError:  # direct script execution
        from scipy_reference import ConstantAcceleration, propagate

    final, times, hit = propagate(
        np.zeros(state.shape[0]), state, Z_STOP, ConstantAcceleration(acceleration_x), bore_radius=radius
    )
    collided = bool(hit[0])
    return {
        "survivors": int(np.count_nonzero(~hit)),
        "collisions": int(np.count_nonzero(hit)),
        "first_collision_z_m": float(final[0, 2]) if collided else None,
        "first_collision_time_s": float(times[0]) if collided else None,
        "first_collision_state": final[0].tolist() if collided else None,
    }


def _tensor_run(
    state: Any,
    device: str,
    steps_per_m: float,
    substeps: int,
    mode: str,
    hard: bool,
    acceleration_x: float = ACCELERATION_X,
    bore_radius: float = BORE_RADIUS,
) -> Any:
    import torch
    from centrex_trajectories.differentiable import (
        Bore, ForceComponent, propagate_z, propagate_z_hard,
    )

    class ConstantAcceleration(ForceComponent):
        def acceleration(self, time: Any, current_state: Any) -> Any:
            del time
            acceleration = torch.zeros_like(current_state[:, 3:6])
            acceleration[:, 0] = acceleration_x
            return acceleration

    kwargs = {
        "steps_per_m": steps_per_m,
        "forces": (ConstantAcceleration(),),
        "volumes": (Bore(0.0, 0.0, Z_START, Z_STOP, bore_radius),),
        "collision_detection": mode,
        "collision_substeps": substeps,
    }
    return (propagate_z_hard if hard else propagate_z)(state, Z_STOP, **kwargs)


def _state_to_list(value: Any) -> list[float] | None:
    if value is None:
        return None
    return value.detach().cpu().tolist()


def _result_tensor_storage_bytes(result: Any) -> int:
    """Count unique tensor storages retained anywhere in a public result."""
    storages: dict[tuple[str, int, int], int] = {}

    def visit(value: Any) -> None:
        if hasattr(value, "untyped_storage"):
            storage = value.untyped_storage()
            size = int(storage.nbytes())
            storages[(str(value.device), int(storage.data_ptr()), size)] = size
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


def _run_exact(torch: Any, steps_per_m: float, substeps: int) -> dict[str, Any]:
    state_np = np.array([[INITIAL_X, 0.0, Z_START, INITIAL_VX, 0.0, INITIAL_VZ]], dtype=np.float64)
    scipy = _scipy_run(state_np, BORE_RADIUS)
    records: list[dict[str, Any]] = []
    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        state = torch.as_tensor(state_np, dtype=torch.float64, device=device)
        for mode in ("nodes", "events"):
            result = _tensor_run(state, device, steps_per_m, substeps, mode, hard=True)
            dense_result = _tensor_run(state, device, steps_per_m, substeps, mode, hard=False)
            rejected = bool((~result.hard_survival).detach().cpu()[0])
            dense_rejected = bool((~dense_result.hard_survival).detach().cpu()[0])
            rejection_z = float(result.rejection_z.detach().cpu()[0]) if rejected else None
            rejection_time = float(result.rejection_time.detach().cpu()[0]) if rejected else None
            rejection_state = _state_to_list(result.rejection_state[0]) if rejected else None
            records.append({
                "device": device,
                "mode": mode,
                "hard_integration_report": result.integration_report.to_dict(),
                "dense_integration_report": dense_result.integration_report.to_dict(),
                "survived": not rejected,
                "dense_survival_matches_hard": dense_rejected == rejected,
                "collision_z_m": rejection_z,
                "collision_time_s": rejection_time,
                "collision_state": rejection_state,
                "max_abs_z_error_vs_analytic_m": (
                    abs(rejection_z - ANALYTIC_FIRST_CROSSING_Z) if rejection_z is not None else None
                ),
            })
    return {
        "workload": {
            "description": "exact parabolic exit/re-entry trajectory; collision occurs between integration nodes",
            "equation": "x(z)=4z(1-z), y=0, z=t, ax=-8 m/s^2, vz=1 m/s",
            "initial_state": state_np[0].tolist(),
            "bore": {"center_m": [0.0, 0.0], "z_bounds_m": [0.0, 1.0], "radius_m": BORE_RADIUS},
            "steps_per_m": steps_per_m,
            "collision_substeps": substeps,
        },
        "analytic": {
            "first_collision_z_m": float(ANALYTIC_FIRST_CROSSING_Z),
            "first_collision_state": [0.5, 0.0, float(ANALYTIC_FIRST_CROSSING_Z),
                                      float(np.sqrt(8.0)), 0.0, 1.0],
            "reentry_z_m": float((1.0 + np.sqrt(0.5)) / 2.0),
            "endpoint_inside_bore": True,
        },
        "scipy": scipy,
        "tensor_hard": records,
    }


def _run_narrow_resolution(torch: Any) -> dict[str, Any]:
    """Show how event-probe resolution affects a brief excursion between nodes."""
    peak_z = 0.47
    curvature = 1.0 / peak_z**2
    acceleration_x = -2.0 * curvature
    initial_vx = 2.0 * curvature * peak_z
    radius = 0.999
    state_np = np.array([[0.0, 0.0, Z_START, initial_vx, 0.0, 1.0]], dtype=np.float64)
    scipy = _scipy_run(state_np, radius, acceleration_x)
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    records = []
    for device in devices:
        state = torch.as_tensor(state_np, dtype=torch.float64, device=device)
        for mode, substeps in (("nodes", 8), ("events", 8), ("events", 32)):
            result = _tensor_run(state, device, 1.0, substeps, mode, hard=True,
                                 acceleration_x=acceleration_x, bore_radius=radius)
            rejected = bool((~result.hard_survival).detach().cpu()[0])
            z = float(result.rejection_z.detach().cpu()[0]) if rejected else None
            records.append({
                "device": device,
                "mode": mode,
                "integration_report": result.integration_report.to_dict(),
                "collision_substeps": substeps,
                "survived": not rejected,
                "collision_z_m": z,
                "max_abs_z_error_vs_analytic_m": (
                    abs(z - peak_z * (1.0 - np.sqrt(1.0 - radius))) if z is not None else None
                ),
            })
    return {
        "workload": {
            "description": "brief exit/re-entry excursion with its maximum between the default event probes",
            "equation": "x(z)=1-(z-0.47)^2/(0.47^2), z=t; ax=-2/0.47^2 m/s^2",
            "initial_state": state_np[0].tolist(),
            "bore": {"center_m": [0.0, 0.0], "z_bounds_m": [0.0, 1.0], "radius_m": radius},
            "steps_per_m": 1.0,
            "analytic_first_collision_z_m": float(peak_z * (1.0 - np.sqrt(1.0 - radius))),
            "analytic_peak_z_m": peak_z,
        },
        "scipy": scipy,
        "tensor_hard": records,
    }


def _run_realistic_cases(
    torch: Any,
    n_particles: int,
    steps_per_m: float,
    substeps: int,
    warmups: int,
    repeats: int,
) -> dict[str, Any]:
    # Reuse the established seeded COMSOL lens and source distributions so
    # event overhead is measured under both mild and severe particle loss.
    from run_pruning_benchmark import (
        APERTURE_RADII,
        APERTURE_Z,
        BORE_RADIUS as LENS_BORE_RADIUS,
        LENS_START,
        LENS_STOP,
        STEPS_PER_M,
        SEED as SOURCE_SEED,
        TRANSPORT_BORE_RADIUS,
        TRANSPORT_BORE_START,
        TRANSPORT_BORE_STOP,
        Z_STOP as SOURCE_Z_STOP,
        _initial_states,
        _make_physics,
    )
    from centrex_trajectories.differentiable import propagate_z_hard

    physics = _make_physics()
    device_records = []
    for severity in ("severe", "mild"):
        state_np = _initial_states(n_particles, SOURCE_SEED, severity)
        state = None
        aperture = physics["aperture_type"](APERTURE_Z, APERTURE_RADII[severity])
        transport = physics["bore_type"](
            0.0, 0.0, TRANSPORT_BORE_START, TRANSPORT_BORE_STOP, TRANSPORT_BORE_RADIUS
        )
        lens_bore = physics["bore_type"](0.0, 0.0, LENS_START, LENS_STOP, LENS_BORE_RADIUS)
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            state = torch.as_tensor(state_np, dtype=torch.float64, device=device)
            mode_records = {}
            for mode in ("nodes", "events"):
                def run(mode: str = mode):
                    with torch.no_grad():
                        return propagate_z_hard(
                            state,
                            SOURCE_Z_STOP,
                            backend="torch",
                            steps_per_m=steps_per_m,
                            forces=physics["forces"],
                            apertures=(aperture,),
                            volumes=(transport, lens_bore),
                            collision_detection=mode,
                            collision_substeps=substeps,
                        )

                if device.startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats(device)
                timing = _timed(run, torch, device, warmups, repeats)
                result = run()
                survival = result.hard_survival.detach().cpu().numpy().astype(bool)
                rejection_kind = result.rejection_kind.detach().cpu().numpy()
                rejection_z = result.rejection_z.detach().cpu().numpy()
                mode_records[mode] = {
                    "integration_report": result.integration_report.to_dict(),
                    "timing": timing,
                    "survivors": int(survival.sum()),
                    "rejected": int((~survival).sum()),
                    "rejected_at_aperture": int(np.count_nonzero(rejection_kind == 1)),
                    "rejected_at_volume": int(np.count_nonzero(rejection_kind == 2)),
                    "survivor_id_sha256": hashlib.sha256(
                        np.ascontiguousarray(result.particle_ids.detach().cpu().numpy()).view(np.uint8)
                    ).hexdigest(),
                    "first_volume_collision_z_min_m": (
                        float(np.nanmin(rejection_z[rejection_kind == 2]))
                        if np.any(rejection_kind == 2) else None
                    ),
                    "retained_result_tensor_bytes": _result_tensor_storage_bytes(result),
                    "peak_cuda_memory_bytes": (
                        int(torch.cuda.max_memory_allocated(device)) if device.startswith("cuda") else None
                    ),
                }
            device_records.append({
                "device": device,
                "severity": severity,
                "modes": mode_records,
                "survivor_masks_match": (
                    mode_records["nodes"]["survivor_id_sha256"]
                    == mode_records["events"]["survivor_id_sha256"]
                ),
            })
    return {
        "workload": {
            "description": "existing seeded TlF-like source through the COMSOL-fit polynomial lens beamline",
            "source_seed": SOURCE_SEED,
            "particles": n_particles,
            "source_severities": ["severe", "mild"],
            "source_distribution": "x/y Gaussian, vx/vy Gaussian sigma 0.50 m/s, vz uniform 120-180 m/s",
            "aperture_z_m": APERTURE_Z,
            "aperture_radii_m": APERTURE_RADII,
            "transport_bore": {
                "z_bounds_m": [TRANSPORT_BORE_START, TRANSPORT_BORE_STOP],
                "radius_m": TRANSPORT_BORE_RADIUS,
            },
            "lens_bore": {"z_bounds_m": [LENS_START, LENS_STOP], "radius_m": LENS_BORE_RADIUS},
            "endpoint_z_m": SOURCE_Z_STOP,
            "steps_per_m": steps_per_m,
            "collision_substeps": substeps,
            "reference_steps_per_m_in_pruning_benchmark": STEPS_PER_M,
            "dtype": "float64",
        },
        "tensor_hard": device_records,
    }


def _run_inverse_benchmark(
    torch: Any,
    n_particles: int,
    steps_per_m: float,
    substeps: int,
    warmups: int,
    repeats: int,
) -> dict[str, Any]:
    """Time dense forward/backward with a differentiable transport-bore radius."""
    from run_pruning_benchmark import (
        APERTURE_RADII,
        APERTURE_Z,
        BORE_RADIUS as LENS_BORE_RADIUS,
        LENS_START,
        LENS_STOP,
        SEED as SOURCE_SEED,
        SOURCE_SIGMAS,
        TRANSPORT_BORE_RADIUS,
        TRANSPORT_BORE_START,
        TRANSPORT_BORE_STOP,
        Z_STOP as SOURCE_Z_STOP,
        _initial_states,
        _make_physics,
    )
    from centrex_trajectories.differentiable import propagate_z

    physics = _make_physics()
    state_np = _initial_states(n_particles, SOURCE_SEED, "severe")
    records = []
    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        state = torch.as_tensor(state_np, dtype=torch.float64, device=device)
        aperture = physics["aperture_type"](APERTURE_Z, APERTURE_RADII["severe"])
        lens_bore = physics["bore_type"](0.0, 0.0, LENS_START, LENS_STOP, LENS_BORE_RADIUS)

        def run(mode: str):
            radius = torch.tensor(
                TRANSPORT_BORE_RADIUS, dtype=state.dtype, device=device, requires_grad=True
            )
            transport = physics["bore_type"](
                0.0, 0.0, TRANSPORT_BORE_START, TRANSPORT_BORE_STOP, radius
            )
            result = propagate_z(
                state,
                SOURCE_Z_STOP,
                steps_per_m=steps_per_m,
                forces=physics["forces"],
                apertures=(aperture,),
                volumes=(transport, lens_bore),
                collision_detection=mode,
                collision_substeps=substeps,
                smooth_width=5.0e-4,
            )
            objective = result.smooth_survival.mean()
            objective.backward()
            return result, radius.grad

        mode_records = {}
        for mode in ("nodes", "events"):
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats(device)
            timing = _timed(lambda mode=mode: run(mode), torch, device, warmups, repeats)
            result, gradient = run(mode)
            gradient_value = float(gradient.detach().cpu())
            mode_records[mode] = {
                "integration_report": result.integration_report.to_dict(),
                "forward_backward_timing": timing,
                "smooth_survival_mean": float(result.smooth_survival.detach().mean().cpu()),
                "objective_gradient_wrt_transport_bore_radius_per_m": gradient_value,
                "gradient_finite": bool(np.isfinite(gradient_value)),
                "gradient_abs": abs(gradient_value),
                "peak_cuda_memory_bytes": (
                    int(torch.cuda.max_memory_allocated(device)) if device.startswith("cuda") else None
                ),
            }
            del result
        nodes_gradient = mode_records["nodes"]["objective_gradient_wrt_transport_bore_radius_per_m"]
        events_gradient = mode_records["events"]["objective_gradient_wrt_transport_bore_radius_per_m"]
        difference = abs(events_gradient - nodes_gradient)
        mode_records["event_vs_node_gradient"] = {
            "absolute_difference_per_m": difference,
            "relative_difference": difference / max(abs(nodes_gradient), 1e-30),
        }
        records.append({"device": device, "modes": mode_records})
    return {
        "workload": {
            "description": "dense differentiable COMSOL lens propagation with backward pass",
            "particles": n_particles,
            "source_seed": SOURCE_SEED,
            "source_severity": "severe",
            "source_sigma_xy_m": SOURCE_SIGMAS["severe"],
            "steps_per_m": steps_per_m,
            "collision_substeps": substeps,
            "differentiable_parameter": "upstream transport bore radius",
            "initial_parameter_value_m": TRANSPORT_BORE_RADIUS,
            "objective": "mean smooth_survival; smooth_width=5e-4 m",
            "dtype": "float64",
        },
        "tensor_dense": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/collision-events.json"))
    parser.add_argument("--particles", type=int, default=10000)
    parser.add_argument("--inverse-particles", type=int, default=1000)
    parser.add_argument("--steps-per-m", type=float, default=128)
    parser.add_argument("--collision-substeps", type=int, default=8)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--exact-steps-per-m", type=float, default=1)
    args = parser.parse_args()

    import torch

    document = {
        "benchmark": "finite-wall event localization versus integration-node checks",
        "schema_version": SCHEMA_VERSION,
        "environment": _environment(),
        "configuration": {
            "particles": args.particles,
            "steps_per_m": args.steps_per_m,
            "collision_substeps": args.collision_substeps,
            "exact_steps_per_m": args.exact_steps_per_m,
            "warmups": args.warmups,
            "repeats": args.repeats,
        },
        "exact_exit_reentry_validation": _run_exact(torch, args.exact_steps_per_m, args.collision_substeps),
        "narrow_excursion_resolution": _run_narrow_resolution(torch),
        "realistic_timing_and_attrition": _run_realistic_cases(
            torch, args.particles, args.steps_per_m, args.collision_substeps, args.warmups, args.repeats
        ),
        "inverse_forward_backward": _run_inverse_benchmark(
            torch, args.inverse_particles, args.steps_per_m, args.collision_substeps, args.warmups, args.repeats
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    print(json.dumps({
        "exact": document["exact_exit_reentry_validation"],
        "timing": document["realistic_timing_and_attrition"],
    }, indent=2))


if __name__ == "__main__":
    main()
