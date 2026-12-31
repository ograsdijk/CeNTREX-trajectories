"""Time one-million-particle matched inverse loss and gradient evaluations.

This is a fixed-parameter performance benchmark, not an optimizer run and not
a convergence test. CPU and CUDA replay the same NumPy-seeded source rows,
saved DOP853/64 truth target, fit parameters, smooth observable, and two-pass
loss/gradient calculation. The default cases use the 100k DOP853/32 fit;
DOP853/16 fit parameters can be added with ``--parameter-labels dop853/32
dop853/16``.

The source is generated once on CPU. CUDA receives one full H2D transfer per
invocation; chunk sizes control propagation and the two-pass objective only.
No production run is launched by importing this module.

The saved target pins code hashes. A later source-generator CLI edit in the
fit example is accepted only when the saved Git version and current version
have identical ASTs for their model, source, and observable definitions.
"""

from __future__ import annotations

import argparse
import ast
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
from Examples.inverse import chunked_laser_fit as chunked
from benchmarks import run_laser_fit_convergence as convergence


REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_TARGET_RECORD = REPOSITORY / "benchmarks/results/inverse-transfer-1000000-cuda-20260929.json"
DEFAULT_FIT_RECORD = REPOSITORY / "benchmarks/results/laser-fit-convergence-100k-cuda-20260929.json"
DEFAULT_PARAMETERS = ("dop853/32",)
EXPECTED_SOURCE_ROWS = 1_000_000
TARGET_NAME = "shared_truth_target_dop853_64"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fingerprints() -> dict[str, str]:
    paths = (
        Path(__file__).resolve(),
        Path(fit.__file__).resolve(),
        Path(chunked.__file__).resolve(),
        Path(convergence.__file__).resolve(),
        REPOSITORY / "Examples/inverse/laser_scan_adapter.py",
        REPOSITORY / "centrex_trajectories/differentiable.py",
    )
    return {
        str(path.relative_to(REPOSITORY)): _sha256(path)
        for path in paths
    }


def _model_ast(source: bytes) -> tuple[str, ...]:
    """Compare physics, source, and observable definitions across CLI edits."""
    module = ast.parse(source.decode("utf-8"))
    definitions = []
    for node in module.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in {
            "parse_args", "main"
        }:
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.FunctionDef,
                             ast.AsyncFunctionDef, ast.ClassDef)):
            definitions.append(ast.dump(node, include_attributes=False))
    return tuple(definitions)


def _compatible_fit_cli_edit(target_run: dict[str, Any], expected_sha: str,
                             current: Path) -> bool:
    revision = target_run.get("environment", {}).get("git", {}).get("revision")
    if not revision:
        return False
    try:
        original = subprocess.check_output(
            ["git", "show", f"{revision}:Examples/inverse/production_scale_laser_fit.py"],
            cwd=REPOSITORY, stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return False
    return (hashlib.sha256(original).hexdigest() == expected_sha
            and _model_ast(original) == _model_ast(current.read_bytes()))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _target_and_fits(target_path: Path, fit_path: Path) -> tuple[torch.Tensor, dict[str, dict[str, Any]], dict[str, Any]]:
    target_run = json.loads(target_path.read_text(encoding="utf-8"))
    fit_run = json.loads(fit_path.read_text(encoding="utf-8"))
    expected_fit_sha = target_run.get("source_fit_record", {}).get("sha256")
    actual_fit_sha = _sha256(fit_path)
    if expected_fit_sha != actual_fit_sha:
        raise SystemExit("source fit JSON hash differs from the fit record pinned in the million-particle target")

    config = target_run.get("configuration", {})
    shared_target = config.get("shared_target", {})
    if (
        config.get("particles") != EXPECTED_SOURCE_ROWS
        or config.get("validation_seed") != 20261001
        or config.get("severity") != "mild"
        or config.get("dtype") != "float64"
        or config.get("source_generator") != "production_scale_laser_fit.make_source"
        or shared_target.get("integrator") != "dop853"
        or shared_target.get("steps_per_m", shared_target.get("steps")) != 64
        or shared_target.get("parameters") != "truth"
        or shared_target.get("scope") != "all one million validation particles"
    ):
        raise SystemExit("target record does not describe the required 1m NumPy seed 20261001 DOP853/64 truth target")
    if (
        fit_run.get("run_signature", {}).get("particles") != 100_000
        or fit_run.get("run_signature", {}).get("seed") != 20260926
        or fit_run.get("run_signature", {}).get("severity") != "mild"
        or fit_run.get("run_signature", {}).get("dtype") != "float64"
    ):
        raise SystemExit("fit record is not the expected 100k mild float64 convergence run")

    for source in (target_run, fit_run):
        saved_hashes = source.get("run_signature", {}).get("code_fingerprints_sha256", {})
        for relative in (
            "Examples\\inverse\\production_scale_laser_fit.py",
            "Examples\\inverse\\laser_scan_adapter.py",
            "centrex_trajectories\\differentiable.py",
        ):
            current = (REPOSITORY / Path(relative.replace("\\", "/"))).resolve()
            expected = saved_hashes.get(relative)
            if expected is not None and _sha256(current) != expected:
                if relative == "Examples\\inverse\\production_scale_laser_fit.py" and (
                    _compatible_fit_cli_edit(target_run, expected, current)
                ):
                    continue
                raise SystemExit(f"physics/source code hash differs from saved record: {relative}")

    trace = None
    for item in target_run.get("passes", []):
        if item.get("name") == TARGET_NAME:
            trace = item.get("trace_counts")
            if item.get("source_rows") != EXPECTED_SOURCE_ROWS or item.get("parameters") != {
                "source_y_offset_mm": 0.7, "voltage_ratio": 1.0
            }:
                raise SystemExit("saved shared target metadata does not match the truth source parameters")
            break
    if not isinstance(trace, list) or len(trace) != 5 or any(len(row) != 16 for row in trace):
        raise SystemExit(f"target record has no finite 5x16 {TARGET_NAME} trace")
    target = torch.tensor(trace, dtype=torch.float64)
    if not torch.isfinite(target).all():
        raise SystemExit("saved target contains non-finite values")

    params: dict[str, dict[str, Any]] = {}
    for item in fit_run.get("fits", []):
        steps_per_m = item.get("steps_per_m", item.get("steps"))
        label = f"{item.get('integrator')}/{steps_per_m}"
        if label in {"dop853/16", "dop853/32"}:
            fitted = item.get("fitted", {})
            params[label] = {
                "integrator": item["integrator"],
                "steps_per_m": float(steps_per_m),
                "source_y_offset_mm": float(fitted["source_y_offset_mm"]),
                "voltage_ratio": float(fitted["voltage_ratio"]),
            }
    if "dop853/32" not in params:
        raise SystemExit("100k fit record has no DOP853/32 fitted parameters")
    target_parameter_sets = {
        item.get("label"): item.get("fitted", {})
        for item in config.get("fixed_parameter_sets", [])
    }
    for label, values in params.items():
        saved = target_parameter_sets.get(label)
        if not isinstance(saved, dict):
            continue
        for key in ("source_y_offset_mm", "voltage_ratio"):
            if float(saved[key]) != values[key]:
                raise SystemExit(f"target record and pinned fit record disagree on {label} {key}")
    return target, params, target_run


def _prepare_context(device: torch.device, dtype: torch.dtype, severity: str):
    args = argparse.Namespace(
        scan_heights_mm=(-3.0, -1.5, 0.0, 1.5, 3.0),
        time_range_ms=(5.0, 9.0),
        time_bins=16,
        severity=severity,
        lens_tilt_mrad=0.0,
    )
    return fit.build_context(args, device, dtype)


def _run_objective(chunks, target: torch.Tensor, context, parameters: dict[str, Any]):
    integrator = parameters["integrator"]
    steps_per_m = parameters["steps_per_m"]
    args = convergence.make_fit_args(integrator, steps_per_m)
    heights, edges, aperture, volumes = context
    y_offset = torch.nn.Parameter(torch.tensor(
        parameters["source_y_offset_mm"], device=target.device, dtype=target.dtype
    ))
    voltage_ratio = torch.nn.Parameter(torch.tensor(
        parameters["voltage_ratio"], device=target.device, dtype=target.dtype
    ))
    variables = (y_offset, voltage_ratio)

    def predict(source_chunk: torch.Tensor) -> torch.Tensor:
        return fit.trace_chunk(
            source_chunk, y_offset, voltage_ratio,
            args=args, heights=heights, edges=edges,
            aperture=aperture, volumes=volumes,
        )

    scale = 10_000.0 / EXPECTED_SOURCE_ROWS

    def loss_from_total(trace: torch.Tensor) -> torch.Tensor:
        return ((trace - target) * scale).square().mean()

    return chunked.two_pass_additive_objective(chunks, predict, loss_from_total, variables)


def _timed_case(device_source: torch.Tensor, target: torch.Tensor, *, device: torch.device,
                chunk_size: int, parameters: dict[str, Any], warmups: int,
                repeats: int, peak_allocated_after_setup: int | None) -> dict[str, Any]:
    chunks = fit.chunks_of(device_source, chunk_size)
    context = _prepare_context(device, target.dtype, "mild")
    for _ in range(warmups):
        _run_objective(chunks, target, context, parameters)
    _sync(device)

    timings: list[float] = []
    losses: list[float] = []
    gradients: list[list[float]] = []
    allocated: list[int | None] = []
    reserved: list[int | None] = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        _sync(device)
        started = time.perf_counter()
        result = _run_objective(chunks, target, context, parameters)
        _sync(device)
        timings.append(time.perf_counter() - started)
        losses.append(float(result.loss.detach().cpu()))
        gradients.append([float(value.detach().cpu()) for value in result.gradients])
        if device.type == "cuda":
            allocated.append(int(torch.cuda.max_memory_allocated(device)))
            reserved.append(int(torch.cuda.max_memory_reserved(device)))
        else:
            allocated.append(None)
            reserved.append(None)
        del result
    return {
        "device": str(device),
        "integrator": parameters["integrator"],
        "steps_per_m": parameters["steps_per_m"],
        "fixed_fit_parameters": {
            "source_y_offset_mm": parameters["source_y_offset_mm"],
            "voltage_ratio": parameters["voltage_ratio"],
        },
        "chunk_size": chunk_size,
        "chunk_count": len(chunks),
        "warmups": warmups,
        "repeats": repeats,
        "timing_scope": "two_pass_additive_objective including trace prediction and parameter gradients; excludes one-time source/target generation and transfer",
        "timing_samples_seconds": timings,
        "median_seconds": median(timings),
        "loss_samples": losses,
        "gradient_samples": gradients,
        "cuda_peak_allocated_samples_bytes": allocated,
        "cuda_peak_reserved_samples_bytes": reserved,
        "cuda_allocated_after_source_target_setup_bytes": peak_allocated_after_setup,
    }


def _parity(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for item in results:
        groups.setdefault((item["integrator"], float(item["steps_per_m"])), []).append(item)
    for (integrator, steps_per_m), group in groups.items():
        reference = group[0]
        ref_loss = median(reference["loss_samples"])
        ref_gradient = [median(values) for values in zip(*reference["gradient_samples"])]
        for item in group:
            loss = median(item["loss_samples"])
            gradient = [median(values) for values in zip(*item["gradient_samples"])]
            output.append({
                "integrator": integrator,
                "steps_per_m": steps_per_m,
                "reference_case": {
                    "device": reference["device"],
                    "chunk_size": reference["chunk_size"],
                },
                "case": {"device": item["device"], "chunk_size": item["chunk_size"]},
                "loss_absolute_difference": abs(loss - ref_loss),
                "loss_relative_difference": abs(loss - ref_loss) / max(abs(ref_loss), 1e-30),
                "gradient_absolute_difference": [abs(a - b) for a, b in zip(gradient, ref_gradient)],
                "gradient_relative_difference": [
                    abs(a - b) / max(abs(b), 1e-30) for a, b in zip(gradient, ref_gradient)
                ],
                "claim": "same-source, same-integrator numerical parity audit only; no optimizer convergence claim",
            })
    return output


def _environment() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor() or None,
        "logical_cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_devices": [],
    }
    try:
        import psutil
        info["physical_cpu_count"] = psutil.cpu_count(logical=False)
        info["host_total_ram_bytes"] = int(psutil.virtual_memory().total)
    except ImportError:
        info["physical_cpu_count"] = None
        info["host_total_ram_bytes"] = None
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            info["cuda_devices"].append({
                "index": index,
                "name": props.name,
                "total_memory_bytes": int(props.total_memory),
                "compute_capability": [props.major, props.minor],
            })
    try:
        info["git_revision"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        info["git_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
        ).strip())
    except (OSError, subprocess.CalledProcessError):
        info["git_revision"] = None
        info["git_dirty"] = None
    return info


def _atomic_write(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-record", type=Path, default=DEFAULT_TARGET_RECORD)
    parser.add_argument("--fit-record", type=Path, default=DEFAULT_FIT_RECORD)
    parser.add_argument("--particles", type=int, default=EXPECTED_SOURCE_ROWS)
    parser.add_argument("--seed", type=int, default=20261001)
    parser.add_argument("--severity", choices=("mild",), default="mild")
    parser.add_argument("--dtype", choices=("float64",), default="float64")
    parser.add_argument("--devices", nargs="+", choices=("cpu", "cuda"), default=("cpu", "cuda"))
    parser.add_argument("--chunk-sizes-cpu", type=int, nargs="+", default=(24_576, 49_152))
    parser.add_argument("--chunk-sizes-cuda", type=int, nargs="+", default=(8_192, 16_384, 24_576))
    parser.add_argument("--parameter-labels", nargs="+", default=DEFAULT_PARAMETERS)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.particles != EXPECTED_SOURCE_ROWS or args.seed != 20261001:
        parser.error("this target comparison is fixed to 1,000,000 rows and source seed 20261001")
    if not args.devices or ("cuda" in args.devices and not torch.cuda.is_available()):
        parser.error("requested CUDA device is unavailable or no devices were selected")
    if min(args.chunk_sizes_cpu + args.chunk_sizes_cuda) < 1:
        parser.error("chunk sizes must be positive")
    if args.warmups < 0 or args.repeats < 1:
        parser.error("warmups must be nonnegative and repeats must be positive")
    if "dop853/32" not in args.parameter_labels:
        parser.error("--parameter-labels must include dop853/32")
    if any(label not in ("dop853/16", "dop853/32") for label in args.parameter_labels):
        parser.error("supported parameter labels are dop853/16 and dop853/32")
    if args.output.exists() and not args.resume:
        parser.error("output already exists; use --resume only for a matching checkpoint")
    if args.resume and not args.output.exists():
        parser.error("cannot resume because output does not exist")
    return args


def main() -> None:
    args = _parse_args()
    target_cpu, parameter_sets, target_record = _target_and_fits(args.target_record, args.fit_record)
    missing = [label for label in args.parameter_labels if label not in parameter_sets]
    if missing:
        raise SystemExit("requested parameter sets missing from saved fit record: " + ", ".join(missing))
    dtype = torch.float64

    generation_started = time.perf_counter()
    source_cpu = fit.make_source(args.particles, args.seed, args.severity, dtype)
    source_generation_seconds = time.perf_counter() - generation_started
    source_sha256 = hashlib.sha256(source_cpu.contiguous().numpy().view(np.uint8)).hexdigest()
    fingerprints = _fingerprints()
    signature = {
        "target_record_sha256": _sha256(args.target_record),
        "fit_record_sha256": _sha256(args.fit_record),
        "source_sha256": source_sha256,
        "code_sha256": fingerprints,
        "settings": {
            "particles": args.particles,
            "seed": args.seed,
            "severity": args.severity,
            "dtype": args.dtype,
            "devices": args.devices,
            "chunk_sizes_cpu": args.chunk_sizes_cpu,
            "chunk_sizes_cuda": args.chunk_sizes_cuda,
            "parameter_labels": args.parameter_labels,
            "warmups": args.warmups,
            "repeats": args.repeats,
        },
    }
    if args.resume:
        result = json.loads(args.output.read_text(encoding="utf-8"))
        if result.get("run_signature") != signature:
            raise SystemExit("cannot resume: output signature differs from requested run")
    else:
        result = {
            "schema_version": 1,
            "benchmark": "million_particle_matched_inverse_loss_gradient",
            "status": "running",
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "run_signature": signature,
            "comparison_semantics": {
                "same_numpy_seeded_source_on_cpu_and_cuda": True,
                "source_random_stream": "legacy fit.make_source NumPy generator; default source path unchanged",
                "target": "saved one-million-particle truth trace at DOP853/64",
                "objective": "two-pass additive smooth laser trace loss and gradients at fixed parameters",
                "optimizer_run": False,
                "full_fit_convergence_claimed": False,
                "fit_source_validation": (
                    "Exact saved SHA-256, or equal AST for all top-level model/source "
                    "definitions against the saved Git revision after CLI-only edits"
                ),
            },
            "source": {
                "generation_seconds": source_generation_seconds,
                "generation_scope": "one NumPy source generation on CPU; included neither in forward timings nor CUDA transfer timings",
                "sha256": source_sha256,
                "rows": args.particles,
                "seed": args.seed,
                "generator": "Examples.inverse.production_scale_laser_fit.make_source",
            },
            "target": {
                "record": str(args.target_record),
                "record_sha256": signature["target_record_sha256"],
                "source_fit_record": str(args.fit_record),
                "shared_target_name": TARGET_NAME,
                "target_sha256": hashlib.sha256(target_cpu.contiguous().numpy().view(np.uint8)).hexdigest(),
                "shape": list(target_cpu.shape),
                "integrator": "dop853",
                "steps_per_m": 64,
                "parameters": {"source_y_offset_mm": 0.7, "voltage_ratio": 1.0},
            },
            "physics_and_observable": {
                "force_model": "full_potential COMSOL-fit TlF lens",
                "gravity_m_s2": [0.0, -9.81, 0.0],
                "field_start_m": fit.FIELD_START,
                "field_stop_m": fit.FIELD_STOP,
                "field_evaluation_buffer_m": fit.FIELD_EVALUATION_BUFFER_M,
                "collision_detection": "events",
                "collision_substeps": 8,
                "smooth_width_m": 2.5e-4,
                "laser_edge_width_m": 2.5e-4,
                "time_edge_width_s": 2.0e-5,
                "scan_heights_mm": [-3.0, -1.5, 0.0, 1.5, 3.0],
                "time_range_ms": [5.0, 9.0],
                "time_bins": 16,
                "footprint_width_mm": [4.0, 1.0],
                "loss_multiplier": 10_000.0 / args.particles,
            },
            "hardware": _environment(),
            "code_sha256": fingerprints,
            "target_record_code_hashes": target_record.get("run_signature", {}).get("code_fingerprints_sha256", {}),
            "results": [],
            "failures": [],
            "device_setup": {},
            "loss_gradient_parity": [],
        }
    result.setdefault("failures", [])
    result.setdefault("device_setup", {})
    result.setdefault("loss_gradient_parity", [])
    completed = {
        (case.get("device"), case.get("parameter_label"), case.get("chunk_size"))
        for case in result.get("results", [])
    }
    completed.update(
        (case.get("device"), case.get("parameter_label"), case.get("chunk_size"))
        for case in result.get("failures", [])
    )
    _atomic_write(args.output, result)

    for device_name in args.devices:
        device = torch.device(device_name)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            device_target = target_cpu.to(device=device)
            transfer_started = time.perf_counter()
            device_source = source_cpu.to(device=device)
            _sync(device)
            source_transfer_seconds = time.perf_counter() - transfer_started
            source_transfer_bytes = int(source_cpu.numel() * source_cpu.element_size())
            peak_allocated_after_setup = int(torch.cuda.memory_allocated(device))
        else:
            device_target = target_cpu
            device_source = source_cpu
            source_transfer_seconds = 0.0
            source_transfer_bytes = 0
            peak_allocated_after_setup = None
        setup_key = device_name
        result.setdefault("device_setup", {})[setup_key] = {
            "source_transfer_scope": "one-time full NumPy source tensor H2D; target trace staging excluded",
            "source_h2d_seconds": source_transfer_seconds,
            "source_h2d_bytes": source_transfer_bytes,
            "cuda_allocated_after_source_target_setup_bytes": peak_allocated_after_setup,
        }
        _atomic_write(args.output, result)
        chunk_sizes = args.chunk_sizes_cuda if device.type == "cuda" else args.chunk_sizes_cpu
        for label in args.parameter_labels:
            parameters = parameter_sets[label]
            for chunk_size in chunk_sizes:
                key = (device_name, label, chunk_size)
                if key in completed:
                    continue
                try:
                    case = _timed_case(
                        device_source, device_target, device=device, chunk_size=chunk_size,
                        parameters=parameters, warmups=args.warmups, repeats=args.repeats,
                        peak_allocated_after_setup=peak_allocated_after_setup,
                    )
                except torch.cuda.OutOfMemoryError as exc:
                    if device.type != "cuda":
                        raise
                    result["failures"].append({
                        "device": device_name,
                        "parameter_label": label,
                        "integrator": parameters["integrator"],
                        "steps_per_m": parameters["steps_per_m"],
                        "chunk_size": chunk_size,
                        "status": "failed",
                        "reason": "CUDA out of memory",
                        "error": str(exc),
                    })
                    completed.add(key)
                    torch.cuda.empty_cache()
                    _atomic_write(args.output, result)
                    print(json.dumps({"device": device_name, "parameter_label": label,
                                      "chunk_size": chunk_size, "status": "failed",
                                      "reason": "CUDA out of memory"}), flush=True)
                    continue
                except RuntimeError as exc:
                    if device.type != "cuda" or "out of memory" not in str(exc).lower():
                        raise
                    result["failures"].append({
                        "device": device_name,
                        "parameter_label": label,
                        "integrator": parameters["integrator"],
                        "steps_per_m": parameters["steps_per_m"],
                        "chunk_size": chunk_size,
                        "status": "failed",
                        "reason": "CUDA out of memory",
                        "error": str(exc),
                    })
                    completed.add(key)
                    torch.cuda.empty_cache()
                    _atomic_write(args.output, result)
                    print(json.dumps({"device": device_name, "parameter_label": label,
                                      "chunk_size": chunk_size, "status": "failed",
                                      "reason": "CUDA out of memory"}), flush=True)
                    continue
                case["parameter_label"] = label
                result["results"].append(case)
                completed.add(key)
                result["loss_gradient_parity"] = _parity(result["results"])
                _atomic_write(args.output, result)
                print(json.dumps({"device": device_name, "parameter_label": label,
                                  "chunk_size": chunk_size, "complete": True}), flush=True)

    result["loss_gradient_parity"] = _parity(result["results"])
    result["status"] = "complete"
    _atomic_write(args.output, result)


if __name__ == "__main__":
    main()
