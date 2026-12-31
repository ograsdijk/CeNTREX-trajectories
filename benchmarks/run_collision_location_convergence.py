"""Measure hard collision location convergence for the differentiable API.

Uses the production TlF full-potential COMSOL lens, gravity, and tilted bore.
Each fixed-step RK4/DOP853 contact is compared by particle ID with fine RK4
references. Outputs raw run settings and the error/runtime tradeoff.

Example::

    python benchmarks/run_collision_location_convergence.py --output benchmarks/results/collision-location-convergence-cpu.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.run_integrator_accuracy_benchmark import (
    BORE_RADIUS_M,
    LENS_MID,
    SEED,
    _make_physics,
    _numpy,
    _source,
)
from Examples.inverse.laser_scan_adapter import laser_height_traces


DETECTOR_SCAN_HEIGHTS_MM = (-3.0, -1.5, 0.0, 1.5, 3.0)
DETECTOR_TIME_RANGE_MS = (5.0, 9.0)
DETECTOR_TIME_BINS = 16
DETECTOR_FOOTPRINT_MM = (4.0, 1.0)


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], text=True, encoding="utf-8", stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _hit_rich_source(n: int, seed: int, tilt: float) -> np.ndarray:
    """Deterministic outward-going near-wall rays for a useful contact sample."""
    rng = np.random.default_rng(seed ^ 0x48495452)
    angle = rng.uniform(-np.pi, np.pi, n)
    radius = BORE_RADIUS_M - rng.uniform(0.003, 0.005, n)
    radial_speed = rng.uniform(0.9, 2.2, n)
    state = np.zeros((n, 6), dtype=np.float64)
    state[:, 0] = radius * np.cos(angle)
    local_y = radius * np.sin(angle)
    state[:, 2] = 0.0
    state[:, 3] = radial_speed * np.cos(angle) + rng.normal(scale=0.03, size=n)
    local_vy = radial_speed * np.sin(angle) + rng.normal(scale=0.03, size=n)
    local_vz = rng.uniform(120.0, 180.0, n)
    if tilt:
        c, s = np.cos(tilt), np.sin(tilt)
        state[:, 1] = (local_y + s * (state[:, 2] - LENS_MID)) / c
        state[:, 4] = c * local_vy + s * local_vz
        state[:, 5] = -s * local_vy + c * local_vz
    else:
        state[:, 1] = local_y
        state[:, 4] = local_vy
        state[:, 5] = local_vz
    return state


def _run(backend: Any, torch: Any, source: Any, steps_per_m: float,
         integrator: str, tilt: float, repeats: int,
         device: str, warmups: int = 0,
         include_aperture: bool = False) -> tuple[Any, list[float]]:
    samples: list[float] = []
    result = None
    for run_index in range(warmups + repeats):
        physics = _make_physics(
            torch, backend, device, torch.float64, "full_potential", integrator,
            0.05, 0.95, tilt,
        )
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        start = time.perf_counter() if run_index >= warmups else None
        result = backend.propagate_z_hard(
            source,
            1.0,
            backend="torch",
            steps_per_m=steps_per_m,
            forces=physics["forces"],
            apertures=(physics["aperture"],) if include_aperture else (),
            volumes=(physics["bore"],),
            z_save=(0.25, 0.75, 1.0),
            integrator=integrator,
            collision_detection="events",
            collision_substeps=8,
        )
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        if run_index >= warmups:
            # Model construction is excluded; propagation includes event probes.
            samples.append(time.perf_counter() - start)
    return result, samples


def _hits(result: Any) -> dict[int, dict[str, Any]]:
    ids = _numpy(result.source_particle_ids).astype(np.int64)
    kinds = _numpy(result.rejection_kind).astype(np.int64)
    z = _numpy(result.rejection_z)
    times = _numpy(result.rejection_time)
    states = _numpy(result.rejection_state)
    return {
        int(ids[i]): {
            "kind": int(kinds[i]),
            "z": float(z[i]),
            "time": float(times[i]),
            "state": states[i].tolist(),
        }
        for i in np.flatnonzero(kinds != 0)
    }


def _ids_digest(ids: set[int]) -> str:
    values = np.asarray(sorted(ids), dtype=np.int64)
    return hashlib.sha256(values.tobytes()).hexdigest()


def _hardware(torch: Any) -> dict[str, Any]:
    cpu_model = platform.processor() or None
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                cpu_model = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except (ImportError, OSError):
            pass
    try:
        import psutil

        memory_bytes = int(psutil.virtual_memory().total)
    except ImportError:
        memory_bytes = None
    cuda_devices = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            cuda_devices.append({
                "index": index,
                "name": properties.name,
                "memory_bytes": int(properties.total_memory),
                "capability": [properties.major, properties.minor],
            })
    driver_version = None
    try:
        driver_version = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, encoding="utf-8", stderr=subprocess.DEVNULL,
        ).splitlines()[0].strip()
    except (OSError, subprocess.CalledProcessError, IndexError):
        pass
    return {
        "cpu_model": cpu_model,
        "logical_cpu_count": os.cpu_count(),
        "system_memory_bytes": memory_bytes,
        "cuda_devices": cuda_devices,
        "nvidia_driver_version": driver_version,
    }


def _contact_classification(hit: dict[str, Any], tilt: float) -> tuple[str, float, float]:
    state = np.asarray(hit["state"])
    c, s = np.cos(tilt), np.sin(tilt)
    y_lens = c * state[1] - s * (state[2] - LENS_MID)
    z_lens = s * state[1] + c * (state[2] - LENS_MID)
    radius = float(np.hypot(state[0], y_lens))
    start = c * (0.25 - LENS_MID)
    stop = c * (0.75 - LENS_MID)
    if abs(z_lens - start) <= 1e-6:
        region = "entrance"
    elif abs(z_lens - stop) <= 1e-6:
        region = "exit"
    elif start < z_lens < stop and abs(radius - BORE_RADIUS_M) <= 5e-6:
        region = "interior_side_wall"
    else:
        region = "other_or_nonradial_boundary"
    return region, float(z_lens), radius


def _detector_trace(result: Any) -> np.ndarray:
    """Hard survivor laser-height/time trace using the inverse-fit adapter settings."""
    states = result.final_state
    times = result.final_time
    torch = __import__("torch")
    heights = torch.as_tensor(
        DETECTOR_SCAN_HEIGHTS_MM, dtype=states.dtype, device=states.device
    ) * 1e-3
    edges = torch.linspace(
        DETECTOR_TIME_RANGE_MS[0] * 1e-3,
        DETECTOR_TIME_RANGE_MS[1] * 1e-3,
        DETECTOR_TIME_BINS + 1,
        dtype=states.dtype,
        device=states.device,
    )
    trace = laser_height_traces(
        states,
        times,
        heights,
        edges,
        footprint_width_x=DETECTOR_FOOTPRINT_MM[0] * 1e-3,
        footprint_width_y=DETECTOR_FOOTPRINT_MM[1] * 1e-3,
        smooth=False,
    )["traces"]
    return _numpy(trace).astype(np.float64)


def _comparison(coarse: Any, reference: Any,
                runtime_samples: list[float], reference_steps_per_m: float,
                tilt: float) -> dict[str, Any]:
    ch, rh = _hits(coarse), _hits(reference)
    common = sorted(set(ch) & set(rh))
    same_kind = [pid for pid in common if ch[pid]["kind"] == rh[pid]["kind"]]
    kind_differences = [pid for pid in common if ch[pid]["kind"] != rh[pid]["kind"]]
    id_differences = sorted(set(ch) ^ set(rh))
    ref_classes = {pid: _contact_classification(rh[pid], tilt) for pid in rh}
    interior_ids = [pid for pid in same_kind if ref_classes[pid][0] == "interior_side_wall"]
    position = np.asarray([
        np.linalg.norm(np.asarray(ch[pid]["state"][:3]) - np.asarray(rh[pid]["state"][:3]))
        for pid in same_kind
    ])
    z_error = np.asarray([abs(ch[pid]["z"] - rh[pid]["z"]) for pid in same_kind])
    time_error = np.asarray([abs(ch[pid]["time"] - rh[pid]["time"]) for pid in same_kind])
    interior_position = np.asarray([
        np.linalg.norm(np.asarray(ch[pid]["state"][:3]) - np.asarray(rh[pid]["state"][:3]))
        for pid in interior_ids
    ])
    region_counts = {
        region: sum(classification[0] == region for classification in ref_classes.values())
        for region in ("entrance", "interior_side_wall", "exit", "other_or_nonradial_boundary")
    }

    def summary(values: np.ndarray) -> dict[str, float | None]:
        return {
            "median": float(np.quantile(values, 0.5)) if values.size else None,
            "p95": float(np.quantile(values, 0.95)) if values.size else None,
            "p99": float(np.quantile(values, 0.99)) if values.size else None,
            "max": float(np.max(values)) if values.size else None,
        }

    survivor_count = int(_numpy(coarse.hard_survival).astype(bool).sum())
    reference_survivor_count = int(_numpy(reference.hard_survival).astype(bool).sum())
    coarse_ids = _numpy(coarse.particle_ids).astype(np.int64)
    reference_ids = _numpy(reference.particle_ids).astype(np.int64)
    coarse_states = _numpy(coarse.final_state)
    reference_states = _numpy(reference.final_state)
    coarse_state_by_id = {int(pid): coarse_states[i] for i, pid in enumerate(coarse_ids)}
    reference_state_by_id = {int(pid): reference_states[i] for i, pid in enumerate(reference_ids)}
    common_survivors = sorted(set(coarse_state_by_id) & set(reference_state_by_id))
    detector_position_error = np.asarray([
        np.linalg.norm(coarse_state_by_id[pid][:3] - reference_state_by_id[pid][:3])
        for pid in common_survivors
    ])
    detector_velocity_error = np.asarray([
        np.linalg.norm(coarse_state_by_id[pid][3:] - reference_state_by_id[pid][3:])
        for pid in common_survivors
    ])
    survivor_id_differences = sorted(set(coarse_state_by_id) ^ set(reference_state_by_id))
    coarse_trace = _detector_trace(coarse)
    reference_trace = _detector_trace(reference)
    trace_difference = coarse_trace - reference_trace
    reference_l1 = float(np.abs(reference_trace).sum())
    reference_l2 = float(np.linalg.norm(reference_trace.ravel()))

    return {
        "reference_steps_per_m": reference_steps_per_m,
        "coarse_hit_count": len(ch),
        "reference_hit_count": len(rh),
        "same_hit_ids_and_kinds": len(ch) == len(rh) and set(ch) == set(rh) and len(same_kind) == len(common),
        "common_hit_count": len(common),
        "compared_same_kind_hit_count": len(same_kind),
        "collision_id_symmetric_difference_count": len(set(ch) ^ set(rh)),
        "collision_id_difference_sample": id_differences[:20],
        "collision_kind_difference_count": len(kind_differences),
        "collision_kind_difference_sample": kind_differences[:20],
        "detected_particle_count": survivor_count,
        "reference_detected_particle_count": reference_survivor_count,
        "detected_particle_count_difference": survivor_count - reference_survivor_count,
        "detected_particle_id_symmetric_difference_count": len(survivor_id_differences),
        "detected_particle_id_difference_sample": survivor_id_differences[:20],
        "compared_same_detector_id_count": len(common_survivors),
        "detector_position_error_m": summary(detector_position_error),
        "detector_velocity_error_m_per_s": summary(detector_velocity_error),
        "detector_trace": {
            "coarse_total_counts": float(coarse_trace.sum()),
            "reference_total_counts": float(reference_trace.sum()),
            "signed_total_count_difference": float(coarse_trace.sum() - reference_trace.sum()),
            "reference_l1_counts": reference_l1,
            "reference_l2_counts": reference_l2,
            "absolute_l1_difference_counts": float(np.abs(trace_difference).sum()),
            "absolute_l2_difference_counts": float(np.linalg.norm(trace_difference.ravel())),
            "relative_l1_error": (
                float(np.abs(trace_difference).sum() / reference_l1)
                if reference_l1 > 0 else None
            ),
            "relative_l2_error": (
                float(np.linalg.norm(trace_difference.ravel()) / reference_l2)
                if reference_l2 > 0 else None
            ),
            "reference_trace_zero": reference_l1 == 0.0,
        },
        "reference_contact_regions": region_counts,
        "reference_contact_lens_z_m": {
            "min": min((value[1] for value in ref_classes.values()), default=None),
            "max": max((value[1] for value in ref_classes.values()), default=None),
        },
        "contact_position_error_m": summary(position),
        "interior_side_wall_contact_count": len(interior_ids),
        "interior_side_wall_position_error_m": summary(interior_position),
        "contact_z_error_m": summary(z_error),
        "contact_time_error_s": summary(time_error),
        "contacts_within_25_um": int(np.count_nonzero(position <= 25e-6)),
        "contacts_within_100_um": int(np.count_nonzero(position <= 100e-6)),
        "forward_median_seconds": statistics.median(runtime_samples),
        "forward_samples_seconds": runtime_samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=128)
    parser.add_argument("--throughput-particles", type=int, default=0,
                        help="optional larger batch for forward-only timing records")
    parser.add_argument("--throughput-cases-per-m", nargs="+", default=None,
                        help="explicit integrator:steps-per-m cases, e.g. rk4:128 dop853:64")
    parser.add_argument("--throughput-warmups", type=int, default=0)
    parser.add_argument("--steps-per-m", type=float, nargs="+", default=(16, 32, 64, 128, 256))
    parser.add_argument("--reference-steps-per-m", type=float, nargs="+", default=(2048, 4096))
    parser.add_argument("--integrators", nargs="+", choices=("rk4", "dop853"), default=("rk4", "dop853"))
    parser.add_argument("--cases-per-m", nargs="+", default=None,
                        help="method-specific rate cases such as rk4:32 rk4:64 dop853:16")
    parser.add_argument("--sources", nargs="+", choices=("typical", "interior_wall"),
                        default=("interior_wall",),
                        help="typical detector beam and/or contact-rich interior-wall beam")
    parser.add_argument("--reference-device", choices=("same", "cpu"), default="same",
                        help="compute references on the tested device or CPU (for shared CPU reference parity)")
    parser.add_argument("--tilt", type=float, default=0.005)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if (args.particles < 1 or args.throughput_particles < 0 or args.repeats < 1
            or args.throughput_warmups < 0
            or any(n <= 0 for n in (*args.steps_per_m, *args.reference_steps_per_m))):
        parser.error("particle counts and steps-per-m values must be positive")
    if min(args.reference_steps_per_m) <= max(args.steps_per_m):
        parser.error("reference steps-per-m values must exceed every tested value")
    throughput_cases = None
    if args.throughput_cases_per_m is not None:
        try:
            throughput_cases = []
            for item in args.throughput_cases_per_m:
                method, count = item.split(":", 1)
                parsed_count = float(count)
                if method not in ("rk4", "dop853") or parsed_count <= 0:
                    raise ValueError(item)
                throughput_cases.append((method, parsed_count))
        except ValueError:
            parser.error("throughput-cases-per-m must contain rk4:N or dop853:N values")
    cases = None
    if args.cases_per_m is not None:
        try:
            cases = []
            for item in args.cases_per_m:
                method, count = item.split(":", 1)
                parsed_count = float(count)
                if method not in ("rk4", "dop853") or method not in args.integrators or parsed_count <= 0:
                    raise ValueError(item)
                cases.append((method, parsed_count))
        except ValueError:
            parser.error("cases-per-m must contain selected integrator:positive-rate values")
    candidate_cases = cases or [
        (integrator, steps_per_m) for integrator in args.integrators for steps_per_m in args.steps_per_m
    ]

    import torch
    from centrex_trajectories import differentiable as backend

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")

    source_generators = {
        "typical": lambda: _source(args.particles, args.seed),
        "interior_wall": lambda: _hit_rich_source(args.particles, args.seed, args.tilt),
    }
    source_runs: dict[str, dict[str, Any]] = {}
    for source_name in args.sources:
        include_aperture = source_name == "typical"
        source_np = source_generators[source_name]()
        tested_source = torch.as_tensor(source_np, dtype=torch.float64, device=args.device)
        reference_device = "cpu" if args.reference_device == "cpu" else args.device
        reference_source = torch.as_tensor(source_np, dtype=torch.float64, device=reference_device)
        # Refine RK4 once beyond the primary reference and compare reference hit
        # locations to expose sensitivity. CPU references can be shared across
        # separate CPU and CUDA runs for an explicit device parity check.
        refs: dict[float, Any] = {}
        reference_timing: dict[float, list[float]] = {}
        with torch.no_grad():
            for reference_steps_per_m in args.reference_steps_per_m:
                refs[reference_steps_per_m], reference_timing[reference_steps_per_m] = _run(
                    backend, torch, reference_source, reference_steps_per_m,
                    "rk4", args.tilt, 1, reference_device,
                    include_aperture=include_aperture,
                )
            rows = []
            for integrator, steps_per_m in candidate_cases:
                result, samples = _run(
                    backend, torch, tested_source, steps_per_m, integrator,
                    args.tilt, args.repeats, args.device,
                    include_aperture=include_aperture,
                )
                for reference_steps_per_m in args.reference_steps_per_m:
                    rows.append({
                        "integrator": integrator,
                        "steps_per_m": steps_per_m,
                        "integration_report": result.integration_report.to_dict(),
                        "reference_integration_reports": {
                            str(rate): refs[rate].integration_report.to_dict()
                            for rate in args.reference_steps_per_m
                        },
                        "comparison": _comparison(
                            result, refs[reference_steps_per_m], samples,
                            reference_steps_per_m, args.tilt,
                        ),
                    })

        uncertainty = None
        if len(args.reference_steps_per_m) >= 2:
            low, high = args.reference_steps_per_m[-2:]
            uncertainty = _comparison(
                refs[low], refs[high], reference_timing[low], high, args.tilt
            )
        source_runs[source_name] = {
            "propagation_geometry": {
                "lens_bore": "TiltedBore, radius 0.022225 m, span 0.25 to 0.75 m",
                "entrance_aperture": (
                    {"radius_m": 0.018, "z_m": 0.10}
                    if include_aperture else None
                ),
            },
            "reference_refinement": {
                "comparison": uncertainty,
                "interpretation": "difference between the two finest references; estimate of reference sensitivity, not a rigorous error bound",
            },
            "runs": rows,
        }
    throughput_rows = []
    throughput_hit_ids: dict[tuple[str, float], set[int]] = {}
    if args.throughput_particles:
        large_source = torch.as_tensor(
            _hit_rich_source(args.throughput_particles, args.seed, args.tilt),
            dtype=torch.float64,
            device=args.device,
        )
        with torch.no_grad():
            selected_throughput_cases = throughput_cases or [
                (integrator, steps_per_m) for integrator, steps_per_m in candidate_cases
            ]
            for integrator, steps_per_m in selected_throughput_cases:
                large_result, timing_samples = _run(
                    backend, torch, large_source, steps_per_m, integrator,
                    args.tilt, args.repeats, args.device,
                    warmups=args.throughput_warmups,
                )
                large_hits = _hits(large_result)
                throughput_hit_ids[(integrator, steps_per_m)] = set(large_hits)
                throughput_rows.append({
                    "integrator": integrator,
                    "steps_per_m": steps_per_m,
                    "integration_report": large_result.integration_report.to_dict(),
                    "particles": args.throughput_particles,
                    "collision_count": len(large_hits),
                    "collision_ids_sha256": _ids_digest(set(large_hits)),
                    "forward_median_seconds": statistics.median(timing_samples),
                    "forward_samples_seconds": timing_samples,
                    "warmups": args.throughput_warmups,
                })
        baseline_key = ("rk4", 128)
        if baseline_key in throughput_hit_ids:
            baseline_ids = throughput_hit_ids[baseline_key]
            for row in throughput_rows:
                row_key = (row["integrator"], row["steps_per_m"])
                if row_key == baseline_key:
                    continue
                other_ids = throughput_hit_ids[row_key]
                row["comparison_to"] = {
                    "integrator": baseline_key[0],
                    "steps_per_m": baseline_key[1],
                    "collision_id_symmetric_difference_count": len(other_ids ^ baseline_ids),
                    "same_collision_ids": other_ids == baseline_ids,
                }
    output = {
        "schema_version": 1,
        "benchmark": "Differentiable near-wall collision-location convergence",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "revision": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")),
        "dirty_paths": [
            line[3:] for line in (_git("status", "--porcelain") or "").splitlines()
        ],
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "hardware": _hardware(torch),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": args.device,
            "reference_device": args.reference_device,
            "throughput_particles": args.throughput_particles,
            "throughput_cases_per_m": args.throughput_cases_per_m,
            "throughput_warmups": args.throughput_warmups,
        },
        "settings": {
            "seed": args.seed,
            "particles": args.particles,
            "sources": args.sources,
            "steps_per_m": args.steps_per_m,
            "integrators": args.integrators,
            "cases": candidate_cases,
            "reference_steps_per_m": args.reference_steps_per_m,
            "reference_integrator": "RK4",
            "repeats": args.repeats,
            "tilt_rad": args.tilt,
            "force_model": "full_potential packaged TlF COMSOL polynomial lens",
            "force_field_span_m": [0.05, 0.95],
            "mechanical_bore": "TiltedBore, radius 0.022225 m, span 0.25 to 0.75 m",
            "field_evaluation_guard_m": 0.001,
            "collision_detection": "events, 8 Hermite probe intervals per step",
            "detector_trace": {
                "implementation": "Examples.inverse.laser_scan_adapter.laser_height_traces",
                "survivors": "hard propagated final survivors",
                "scan_heights_mm": DETECTOR_SCAN_HEIGHTS_MM,
                "time_range_ms": DETECTOR_TIME_RANGE_MS,
                "time_bins": DETECTOR_TIME_BINS,
                "footprint_width_x_y_mm": DETECTOR_FOOTPRINT_MM,
                "edge_mode": "hard spatial and time binning",
            },
            "device": args.device,
            "source_definitions": {
                "typical": {
                    "generation": "seeded beam from the standard integrator accuracy benchmark source generator",
                    "initial_transverse_position_normal_sigma_m": 0.001,
                    "transverse_velocity_normal_sigma_m_per_s": 0.5,
                    "longitudinal_velocity_uniform_m_per_s": [120.0, 180.0],
                    "entrance_aperture": "CircularAperture at z=0.10 m, radius=0.018 m",
                },
                "interior_wall": {
                    "generation": "seeded outward-going near-wall rays generated by this runner",
                    "initial_radial_clearance_m": [0.003, 0.005],
                    "radial_speed_m_per_s": [0.9, 2.2],
                    "transverse_speed_jitter_m_per_s": 0.03,
                    "longitudinal_speed_m_per_s": [120.0, 180.0],
                    "entrance_aperture": "disabled to isolate interior lens-wall contacts",
                },
            },
        },
        "source_runs": source_runs,
        "throughput_runs": throughput_rows,
    }
    source_tag = "-".join(args.sources)
    output_path = args.output or Path(
        f"benchmarks/results/collision-location-accuracy-{source_tag}-{args.particles}-{args.device}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Wrote", output_path)
    for source_name, source_data in source_runs.items():
        for row in source_data["runs"]:
            cmp = row["comparison"]
            print(source_name, row["integrator"], row["steps_per_m"], "vs", cmp["reference_steps_per_m"],
                  "hits", cmp["coarse_hit_count"], "same", cmp["same_hit_ids_and_kinds"],
                  "max position error", cmp["contact_position_error_m"]["max"],
                  "median s", cmp["forward_median_seconds"])


if __name__ == "__main__":
    main()
