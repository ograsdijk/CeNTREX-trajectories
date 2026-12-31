"""Benchmark source generation and staging for hard full-potential lens runs.

The primary comparison is seeded NumPy generation on the CPU followed by
chunked host-to-device staging versus Torch-native generation directly on the
target device. Their distributions and parameters match, but their random
streams do not: these runs are throughput comparisons, never solver-parity
checks. No full device source is copied back to the host by the native path.

Production-sized runs are opt-in through this script; a small check can be
run with ``--particle-counts 8 --chunk-size 4 --warmups 0 --repeats 1``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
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

from Examples.inverse import production_scale_laser_fit as fit
from Examples.inverse import source_generation
from Examples.inverse.source_generation import make_torch_source
from centrex_trajectories.differentiable import Gravity, propagate_z_hard


SCHEMA_VERSION = 1
SOURCE_METHODS = ("numpy_cpu", "torch_cpu", "torch_native")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _dtype(name: str) -> torch.dtype:
    return torch.float32 if name == "float32" else torch.float64


def _make_source(count: int, seed: int, severity: str, dtype: torch.dtype,
                 method: str, target: torch.device) -> torch.Tensor:
    if method == "numpy_cpu":
        return fit.make_source(count, seed, severity, dtype)
    if method == "torch_cpu":
        return make_torch_source(count, seed, severity, dtype, device="cpu")
    if method == "torch_native":
        return make_torch_source(count, seed, severity, dtype, device=target)
    raise ValueError(f"unsupported source method {method!r}")


def _hardware() -> dict[str, Any]:
    result: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor() or None,
        "machine": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "python": sys.version,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_devices": [],
        "torch_cpu_threads": torch.get_num_threads(),
    }
    try:
        import psutil
        result["physical_cpu_count"] = psutil.cpu_count(logical=False)
        result["system_memory_total_bytes"] = int(psutil.virtual_memory().total)
    except ImportError:
        result["physical_cpu_count"] = None
        result["system_memory_total_bytes"] = None
    try:
        result["git_revision"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        result["git_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
        ).strip())
    except (OSError, subprocess.CalledProcessError):
        result["git_revision"] = None
        result["git_dirty"] = None
    if torch.cuda.is_available():
        try:
            driver = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True, stderr=subprocess.DEVNULL,
            ).strip().splitlines()
        except (OSError, subprocess.CalledProcessError):
            driver = []
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            result["cuda_devices"].append({
                "index": index,
                "name": props.name,
                "total_memory_bytes": int(props.total_memory),
                "compute_capability": [props.major, props.minor],
                "driver_version": driver[index] if index < len(driver) else None,
            })
    return result


def _code_hashes() -> dict[str, str]:
    paths = (
        Path(__file__),
        Path(fit.__file__),
        Path(source_generation.__file__),
        Path(propagate_z_hard.__code__.co_filename),
    )
    return {
        str(path.resolve().relative_to(Path(__file__).resolve().parents[1])): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in paths
    }


def _memory_start(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _cuda_peak(device: torch.device) -> dict[str, int] | None:
    if device.type != "cuda":
        return None
    return {
        "allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }


def _time_action(action, *, device: torch.device, warmups: int,
                 repeats: int) -> dict[str, Any]:
    for _ in range(warmups):
        action()
    _sync(device)
    samples: list[float] = []
    peaks: list[dict[str, int] | None] = []
    scalar_results: list[Any] = []
    for _ in range(repeats):
        _memory_start(device)
        _sync(device)
        start = time.perf_counter()
        scalar_results.append(action())
        _sync(device)
        samples.append(time.perf_counter() - start)
        peaks.append(_cuda_peak(device))
    return {
        "timing_samples_seconds": samples,
        "median_seconds": median(samples),
        "peak_cuda_memory_samples": peaks,
        "scalar_results": scalar_results,
        "timing_scope": "action call; CUDA synchronized immediately before and after each timed sample",
    }


def _physics(device: torch.device, dtype: torch.dtype, severity: str,
             steps_per_m: float, integrator: str, tilt_mrad: float):
    args = argparse.Namespace(
        lens_tilt_mrad=tilt_mrad,
        force_model="full_potential",
        field_start=fit.FIELD_START,
        field_stop=fit.FIELD_STOP,
        field_evaluation_buffer_mm=fit.FIELD_EVALUATION_BUFFER_M * 1e3,
        steps_per_m=steps_per_m,
        integrator=integrator,
        collision_detection="events",
        collision_substeps=8,
        severity=severity,
        scan_heights_mm=(-3.0, -1.5, 0.0, 1.5, 3.0),
        time_range_ms=(5.0, 9.0),
        time_bins=16,
    )
    voltage = torch.tensor(fit.TRUE_VOLTAGE_V, device=device, dtype=dtype)
    force = fit.make_physics(voltage, args)
    _heights, _edges, aperture, volumes = fit.build_context(args, device, dtype)
    return args, (Gravity((0.0, -9.81, 0.0)), force), (aperture,), volumes


def _propagate_chunks(source: torch.Tensor, *, method: str, target: torch.device,
                      chunk_size: int, physics: tuple[Any, ...],
                      collect_report: bool = False) -> dict[str, Any]:
    _args, forces, apertures, volumes = physics
    transfer_bytes = 0
    survivor_count = 0
    integration_report = None
    for start in range(0, source.shape[0], chunk_size):
        chunk = source[start:start + chunk_size]
        if method != "torch_native" and target.type != "cpu":
            chunk = chunk.to(device=target)
            transfer_bytes += int(chunk.numel() * chunk.element_size())
        elif chunk.device != target:
            chunk = chunk.to(device=target)
        with torch.no_grad():
            result = propagate_z_hard(
                chunk,
                fit.Z_STOP,
                backend="torch",
                steps_per_m=physics[0].steps_per_m,
                integrator=physics[0].integrator,
                forces=forces,
                apertures=apertures,
                volumes=volumes,
                collision_detection="events",
                collision_substeps=8,
            )
        survivor_count += int(result.final_state.shape[0])
        if collect_report and integration_report is None:
            integration_report = result.integration_report.to_dict()
        # Read only the scalar row count; do not copy state or collision records.
        del result, chunk
    return {"host_to_device_bytes": transfer_bytes,
            "hard_survivor_count": survivor_count,
            "integration_report": integration_report}


def _source_summary(source: torch.Tensor) -> dict[str, Any]:
    """Return distribution checks using only a small vector of scalar values."""
    summary = torch.stack((
        source.mean(dim=0),
        source.std(dim=0, unbiased=False),
        source.amin(dim=0),
        source.amax(dim=0),
    ), dim=0)
    values = summary.detach().cpu().tolist()
    return {
        "component_order": ["x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s"],
        "mean": values[0],
        "population_std": values[1],
        "minimum": values[2],
        "maximum": values[3],
        "device_to_host_payload": "24 aggregate scalars only; no particle rows",
    }


def _case(count: int, args: argparse.Namespace, device: torch.device,
          dtype: torch.dtype) -> dict[str, Any]:
    seed, severity = args.seed, args.severity
    methods: dict[str, Any] = {}
    cpu_target = torch.device("cpu")

    for method in SOURCE_METHODS:
        if method == "torch_native" and device.type == "cpu":
            # On CPU this is a source-generation comparison, not a distinct
            # staging/forward route.
            generation_device = cpu_target
        else:
            generation_device = device if method == "torch_native" else cpu_target

        audit_source = _make_source(count, seed, severity, dtype, method, generation_device)
        source_summary = _source_summary(audit_source)
        del audit_source

        def generate_discard(method=method, generation_device=generation_device):
            generated = _make_source(count, seed, severity, dtype, method, generation_device)
            del generated
            return None

        gen_timing = _time_action(
            generate_discard, device=generation_device,
            warmups=args.warmups, repeats=args.repeats,
        )
        methods[method] = {"source_summary": source_summary, "generation_only": gen_timing}

    transfer_methods: dict[str, Any] = {
        "status": "measured" if device.type == "cuda" else "not_applicable_target_device_cpu",
        "target_device": str(device),
    }
    if device.type == "cuda":
        for method in ("numpy_cpu", "torch_cpu"):
            fixed_source = _make_source(count, seed, severity, dtype, method, cpu_target)

            def transfer_discard(source=fixed_source):
                staged = source.to(device=device)
                del staged
                return int(source.numel() * source.element_size())

            transfer = _time_action(
                transfer_discard,
                device=device, warmups=args.warmups, repeats=args.repeats,
            )
            transfer_methods[method] = {
                **transfer,
                "bytes_per_transfer": int(fixed_source.numel() * fixed_source.element_size()),
            }
        del fixed_source

    physics = _physics(device, dtype, severity, args.steps_per_m, args.integrator, args.tilt_mrad)
    for method in ("numpy_cpu", "torch_native"):
        if method == "torch_native" and device.type == "cpu":
            source_method = "torch_native"
        else:
            source_method = method

        def full_action(source_method=source_method):
            source = _make_source(count, seed, severity, dtype, source_method, device)
            summary = _propagate_chunks(
                source, method=source_method, target=device,
                chunk_size=args.chunk_size, physics=physics,
            )
            del source
            return summary

        full = _time_action(
            full_action, device=device, warmups=args.warmups, repeats=args.repeats,
        )
        report_count = min(count, args.chunk_size)
        report_source = _make_source(report_count, seed, severity, dtype, source_method, device)
        report_run = _propagate_chunks(
            report_source, method=source_method, target=device,
            chunk_size=report_count, physics=physics, collect_report=True,
        )
        del report_source
        # An untimed deterministic count is used only for transfer accounting.
        expected_transfer_bytes = (
            count * 6 * torch.empty((), dtype=dtype).element_size()
            if source_method == "numpy_cpu" and device.type == "cuda" else 0
        )
        methods[source_method]["full_generation_plus_hard_forward"] = {
            **full,
            "particles_per_second": count / full["median_seconds"],
            "chunk_size": args.chunk_size,
            "chunk_count": (count + args.chunk_size - 1) // args.chunk_size,
            "host_to_device_bytes_per_run": expected_transfer_bytes,
            "hard_survivor_count_samples": [
                result["hard_survivor_count"] for result in full["scalar_results"]
            ],
            "observed_host_to_device_bytes_samples": [
                result["host_to_device_bytes"] for result in full["scalar_results"]
            ],
            "integration_report_source_rows": report_count,
            "integration_report": report_run["integration_report"],
            "physics": {
                "force_model": "full_potential COMSOL-fit TlF lens",
                "gravity_m_s2": [0.0, -9.81, 0.0],
                "hard_aperture_and_volume_collisions": True,
                "collision_detection": "events",
                "integrator": args.integrator,
                "steps_per_m": args.steps_per_m,
                "lens_tilt_mrad": args.tilt_mrad,
            },
        }

    return {
        "particles": count,
        "source": {"severity": severity, "seed": seed, "dtype": args.dtype},
        "methods": methods,
        "transfer_only": transfer_methods,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particle-counts", type=int, nargs="+", default=(500_000, 1_000_000))
    parser.add_argument("--chunk-size", type=int, default=16_384)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=fit.SEED)
    parser.add_argument("--severity", choices=("mild", "severe"), default="mild")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--integrator", choices=("rk4", "rk45", "dop853"), default="dop853")
    parser.add_argument("--steps-per-m", type=float, default=fit.STEPS)
    parser.add_argument("--tilt-mrad", type=float, default=0.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="continue a matching partial result at --output")
    args = parser.parse_args()
    if not args.particle_counts or min(args.particle_counts) < 1:
        parser.error("particle counts must be positive")
    if args.chunk_size < 1 or args.steps_per_m <= 0:
        parser.error("chunk size and steps-per-m must be positive")
    if args.warmups < 0 or args.repeats < 1:
        parser.error("warmups must be nonnegative and repeats must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    return args


def _atomic_write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dtype = _dtype(args.dtype)
    configuration = {
        "device": str(device),
        "particle_counts": args.particle_counts,
        "chunk_size": args.chunk_size,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "seed": args.seed,
        "severity": args.severity,
        "dtype": args.dtype,
        "integrator": args.integrator,
        "steps_per_m": args.steps_per_m,
        "tilt_mrad": args.tilt_mrad,
    }
    signature = {"configuration": configuration, "code_sha256": _code_hashes()}
    if args.output.exists() and not args.resume:
        raise SystemExit(f"output already exists: {args.output}; pass --resume only for a matching partial run")
    if args.resume and not args.output.exists():
        raise SystemExit(f"cannot resume; output does not exist: {args.output}")

    completed_runs: list[dict[str, Any]] = []
    if args.resume:
        prior = json.loads(args.output.read_text(encoding="utf-8"))
        if prior.get("run_signature") != signature:
            raise SystemExit("cannot resume: output run signature differs from requested settings or code")
        completed_runs = list(prior.get("runs", []))
    completed_counts = {int(run["particles"]) for run in completed_runs}
    result = {
        "schema_version": SCHEMA_VERSION,
        "benchmark": "initial_state_generation_and_transfer",
        "status": "running",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "comparison_semantics": {
            "numpy_vs_torch": "distribution-equivalent seeded source generation; RNG samples differ",
            "solver_parity_claimed": False,
            "paired_source_cpu_cuda_solver_comparison": "separate integration-only benchmark; not measured here",
            "torch_native_full_state_device_to_host_copy": False,
        },
        "configuration": configuration,
        "run_signature": signature,
        "hardware": _hardware(),
        "code_sha256": _code_hashes(),
        "runs": completed_runs,
    }
    _atomic_write(args.output, result)
    for count in args.particle_counts:
        if count in completed_counts:
            continue
        record = _case(count, args, device, dtype)
        result["runs"].append(record)
        _atomic_write(args.output, result)
        print(json.dumps({"particles": count, "complete": True}), flush=True)
    result["status"] = "complete"
    _atomic_write(args.output, result)


if __name__ == "__main__":
    main()
