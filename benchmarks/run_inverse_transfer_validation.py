"""Score frozen 100k inverse fits on one independent million-particle sample.

This runner performs forward smooth-trace evaluation only; it does not run an
optimizer. It requires a completed ``run_laser_fit_convergence.py`` record and
scores its RK4/64, DOP853/16, DOP853/32, and fine-baseline parameter pairs on
one independently seeded mild source ensemble. Each candidate is scored both
at its fit integrator and again at the shared DOP853/64 evaluation resolution.
The latter isolates parameter transfer from candidate-integrator error.

Example::

    python benchmarks/run_inverse_transfer_validation.py \
      --source-run benchmarks/results/laser-fit-convergence-100k-cuda-20260929.json \
      --output benchmarks/results/inverse-transfer-1000000-cuda-20260929.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import platform
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from Examples.inverse import production_scale_laser_fit as fit


REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_RUN = Path("benchmarks/results/laser-fit-convergence-100k-cuda-20260929.json")
REFERENCE_INTEGRATOR = "dop853"
REFERENCE_STEPS = 64
REFINEMENT_STEPS = 128
CASES = (("rk4", 64), ("dop853", 16), ("dop853", 32))
TRUTH_Y_MM = 0.7
TRUTH_VOLTAGE_RATIO = 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=DEFAULT_SOURCE_RUN,
                        help="completed 100k laser-fit-convergence JSON")
    parser.add_argument("--particles", type=int, default=1_000_000)
    parser.add_argument("--chunk-size", type=int, default=8_192,
                        help="source rows staged to the device per pass; default 8192")
    parser.add_argument("--seed", type=int, default=20261001,
                        help="independent 1m validation source seed")
    parser.add_argument("--refinement-particles", type=int, default=10_000,
                        help="prefix scored at DOP853/128 against DOP853/64; 0 disables")
    parser.add_argument("--hard-validation-particles", type=int, default=10_000,
                        help="prefix hard-scored at candidate and shared reference settings; 0 disables")
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="resume a matching atomic output checkpoint")
    args = parser.parse_args()
    if args.particles != 1_000_000:
        parser.error("this transfer validation is defined for exactly 1,000,000 particles")
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    if args.refinement_particles < 0 or args.hard_validation_particles < 0:
        parser.error("validation subset sizes must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    return args


def fit_args(integrator: str, steps_per_m: int) -> argparse.Namespace:
    """Match the 100k convergence runner's production physics and observables."""
    return argparse.Namespace(
        lens_tilt_mrad=0.0,
        force_model="full_potential",
        field_start=fit.FIELD_START,
        field_stop=fit.FIELD_STOP,
        field_evaluation_buffer_mm=fit.FIELD_EVALUATION_BUFFER_M * 1e3,
        steps_per_m=steps_per_m,
        integrator=integrator,
        collision_detection="events",
        collision_substeps=8,
        smooth_width=2.5e-4,
        footprint_x_mm=4.0,
        footprint_y_mm=1.0,
        laser_edge_width=2.5e-4,
        time_edge_width=2.0e-5,
    )


def build_context(device: torch.device, dtype: torch.dtype):
    return fit.build_context(argparse.Namespace(
        scan_heights_mm=(-3.0, -1.5, 0.0, 1.5, 3.0),
        time_range_ms=(5.0, 9.0),
        time_bins=16,
        severity="mild",
        lens_tilt_mrad=0.0,
    ), device, dtype)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def trace_metrics(prediction: torch.Tensor, target: torch.Tensor, count: int) -> dict[str, float]:
    return fit.rmse_metrics(prediction, target, count)


class MemorySampler:
    """Sample RSS and available host RAM while a single pass is running."""

    def __init__(self, interval_seconds: float = 0.2) -> None:
        self.interval_seconds = interval_seconds
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.peak_rss_bytes: int | None = None
        self.minimum_available_bytes: int | None = None
        self.total_bytes: int | None = None
        try:
            import psutil
            self.process = psutil.Process()
            self.psutil = psutil
        except ImportError:
            self.process = None
            self.psutil = None

    def _sample(self) -> None:
        if self.psutil is None or self.process is None:
            return
        try:
            rss = int(self.process.memory_info().rss)
            available = int(self.psutil.virtual_memory().available)
            total = int(self.psutil.virtual_memory().total)
        except (OSError, self.psutil.Error):
            return
        self.peak_rss_bytes = max(self.peak_rss_bytes or 0, rss)
        self.minimum_available_bytes = min(self.minimum_available_bytes or available, available)
        self.total_bytes = total

    def _run(self) -> None:
        while not self.stop_event.wait(self.interval_seconds):
            self._sample()

    def start(self) -> None:
        self._sample()
        self.thread.start()

    def stop(self) -> dict[str, int | None]:
        self._sample()
        self.stop_event.set()
        self.thread.join()
        return {
            "sampled_process_peak_rss_bytes": self.peak_rss_bytes,
            "sampled_minimum_available_ram_bytes": self.minimum_available_bytes,
            "sampled_total_ram_bytes": self.total_bytes,
            "memory_sampling_available": self.psutil is not None,
        }


def pass_memory_start(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def pass_memory_end(device: torch.device) -> dict[str, int | None]:
    return {
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device))
        if device.type == "cuda" else None,
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device))
        if device.type == "cuda" else None,
    }


def evaluate_trace(
    source_cpu: torch.Tensor,
    *,
    count: int,
    chunk_size: int,
    device: torch.device,
    dtype: torch.dtype,
    context: tuple[Any, ...],
    integrator: str,
    steps_per_m: int,
    y_mm: float,
    voltage_ratio: float,
    smooth: bool = True,
) -> tuple[torch.Tensor, int | None]:
    args = fit_args(integrator, steps_per_m)
    y_tensor = torch.tensor(y_mm, device=device, dtype=dtype)
    voltage_tensor = torch.tensor(voltage_ratio, device=device, dtype=dtype)
    total = None
    survivors = 0
    with torch.no_grad():
        for start in range(0, count, chunk_size):
            # The full reproducible source remains in host RAM. Only one chunk
            # is copied to the accelerator at a time, bounding device memory.
            chunk = source_cpu[start:min(start + chunk_size, count)].to(device=device, dtype=dtype)
            if smooth:
                part = fit.trace_chunk(
                    chunk, y_tensor, voltage_tensor, args=args,
                    heights=context[0], edges=context[1], aperture=context[2],
                    volumes=context[3], smooth=True,
                )
            else:
                part, chunk_survivors = fit.trace_chunk(
                    chunk, y_tensor, voltage_tensor, args=args,
                    heights=context[0], edges=context[1], aperture=context[2],
                    volumes=context[3], smooth=False, return_survivors=True,
                )
                survivors += chunk_survivors
            total = part.clone() if total is None else total + part
            del chunk, part
    if total is None:
        raise ValueError("cannot evaluate an empty source")
    return total, (survivors if not smooth else None)


def timed_pass(
    *,
    source_cpu: torch.Tensor,
    count: int,
    chunk_size: int,
    device: torch.device,
    dtype: torch.dtype,
    context: tuple[Any, ...],
    integrator: str,
    steps_per_m: int,
    y_mm: float,
    voltage_ratio: float,
    smooth: bool = True,
) -> tuple[torch.Tensor, int | None, dict[str, Any]]:
    sampler = MemorySampler()
    sampler.start()
    pass_memory_start(device)
    sync(device)
    started = time.perf_counter()
    try:
        trace, survivors = evaluate_trace(
            source_cpu,
            count=count,
            chunk_size=chunk_size,
            device=device,
            dtype=dtype,
            context=context,
            integrator=integrator,
            steps_per_m=steps_per_m,
            y_mm=y_mm,
            voltage_ratio=voltage_ratio,
            smooth=smooth,
        )
        sync(device)
        elapsed = time.perf_counter() - started
    finally:
        host_memory = sampler.stop()
    memory = {**host_memory, **pass_memory_end(device)}
    return trace, survivors, {"elapsed_seconds": elapsed, "memory": memory}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_write(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def get_completed_parameters(source_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    source_run = json.loads(source_path.read_text(encoding="utf-8"))
    if source_run.get("status") != "complete":
        raise SystemExit(
            f"source run status is {source_run.get('status')!r}; wait for a complete fit record"
        )
    configuration = source_run.get("configuration", {})
    run_signature = source_run.get("run_signature", {})
    if not isinstance(run_signature, dict):
        raise SystemExit("source run has no detailed run_signature")
    if configuration.get("particles") != 100_000 or configuration.get("severity") != "mild":
        raise SystemExit("source run must be the completed 100,000-particle mild screen")
    if configuration.get("seed") != 20260926:
        raise SystemExit("source run must use training seed 20260926")
    if source_run.get("environment", {}).get("device") != "cuda":
        raise SystemExit("source run must be the completed CUDA screen")
    if configuration.get("dtype") != "float64":
        raise SystemExit("source run must use float64")
    saved_reference_rate = configuration.get("reference_steps_per_m", configuration.get("reference_steps"))
    saved_refinement_rate = configuration.get(
        "reference_sensitivity_steps_per_m", configuration.get("reference_sensitivity_steps")
    )
    if (configuration.get("reference_integrator") != REFERENCE_INTEGRATOR
            or saved_reference_rate != REFERENCE_STEPS
            or saved_refinement_rate != REFINEMENT_STEPS):
        raise SystemExit("source run must use the shared DOP853/64 fine target")
    expected_cases = [{"integrator": method, "steps_per_m": steps_per_m} for method, steps_per_m in CASES]
    saved_cases = configuration.get("cases", [])
    normalized_cases = [
        {"integrator": row.get("integrator"),
         "steps_per_m": row.get("steps_per_m", row.get("steps"))}
        for row in saved_cases
    ]
    if normalized_cases != expected_cases:
        raise SystemExit(f"source run cases must be exactly {expected_cases!r}")
    expected_start = {"source_y_offset_mm": 0.78, "voltage_ratio": 1.03475}
    starts = configuration.get("starts", [])
    if len(starts) != 1 or starts[0] != expected_start:
        raise SystemExit(f"source run must use exactly the displaced start {expected_start!r}")
    if configuration.get("max_iterations") != 16:
        raise SystemExit("source run must use the 16-iteration L-BFGS screen")
    expected_optimizer = {
        "name": "L-BFGS",
        "line_search": "strong_wolfe",
        "lr": 1.0,
        "max_iterations": 16,
        "max_function_evaluations": 32,
        "tolerance_grad": 1e-9,
        "tolerance_change": 1e-12,
    }
    if run_signature.get("optimizer") != expected_optimizer:
        raise SystemExit("source run optimizer settings differ from the expected L-BFGS screen")
    if (configuration.get("hard_validation_particles") != 10_000
            or configuration.get("held_out_particles") != 10_000):
        raise SystemExit("source run must include 10,000-row hard and held-out checks")
    target_source = run_signature.get("target_and_source", {})
    expected_target = {
        "source_generator": "fit.make_source",
        "source_seed": configuration.get("seed"),
        "truth_source_y_offset_mm": TRUTH_Y_MM,
        "truth_voltage_ratio": TRUTH_VOLTAGE_RATIO,
        "truth_voltage_V": fit.TRUE_VOLTAGE_V,
    }
    if target_source != expected_target:
        raise SystemExit("source run target/source definition does not match the expected planted mild fit")
    expected_physics = {
        "force_model": "full_potential",
        "lens_tilt_mrad": 0.0,
        "field_start": fit.FIELD_START,
        "field_stop": fit.FIELD_STOP,
        "field_evaluation_buffer_m": fit.FIELD_EVALUATION_BUFFER_M,
        "collision_detection": "events",
        "collision_substeps": 8,
        "smooth_width": 2.5e-4,
        "footprint_x_mm": 4.0,
        "footprint_y_mm": 1.0,
        "laser_edge_width": 2.5e-4,
        "time_edge_width": 2.0e-5,
        "scan_heights_mm": [-3.0, -1.5, 0.0, 1.5, 3.0],
        "time_range_ms": [5.0, 9.0],
        "time_bins": 16,
    }
    if run_signature.get("physics") != expected_physics:
        raise SystemExit("source run physics/observable settings differ from this transfer-validation setup")
    if (configuration.get("target_source_y_offset_mm") != TRUTH_Y_MM
            or configuration.get("target_voltage_V") != fit.TRUE_VOLTAGE_V
            or configuration.get("target_definition")
            != "shared fine-integrator trace at truth parameters on the same seeded source rows"
            or configuration.get("observable")
            != "5 laser heights (-3..3 mm) by 16 time bins (5..9 ms); smooth survival and footprint weights"
            or configuration.get("physics")
            != "production synthetic fit full-potential force, gravity, apertures and bores; 1 mm field-evaluation buffer"):
        raise SystemExit("source run summary does not match the expected synthetic trace target")
    fit_parameters: list[dict[str, Any]] = []
    for integrator, steps_per_m in CASES:
        matches = [row for row in source_run.get("fits", [])
                   if row.get("integrator") == integrator
                   and row.get("steps_per_m", row.get("steps")) == steps_per_m]
        if len(matches) != 1 or not isinstance(matches[0].get("fitted"), dict):
            raise SystemExit(f"completed source run must contain exactly one fitted {integrator}/{steps_per_m} row")
        if matches[0].get("start") != expected_start:
            raise SystemExit(f"source fit {integrator}/{steps_per_m} did not use the expected shared start")
        validate_fitted_parameters(matches[0]["fitted"], f"{integrator}/{steps_per_m}")
        fit_parameters.append({
            "label": f"{integrator}/{steps_per_m}",
            "integrator": integrator,
            "steps_per_m": steps_per_m,
            "fitted": matches[0]["fitted"],
            "source_optimizer_diagnostics": {
                key: matches[0].get(key) for key in (
                    "optimizer_iterations", "optimizer_function_evaluations",
                    "optimizer_converged_by_gradient_tolerance", "optimizer_stop_reason",
                    "final_gradient_norm", "final_loss_vs_fine_target",
                )
            },
        })
    reference_rows = [row for row in source_run.get("fine_optimizer_baseline", [])
                      if row.get("integrator") == REFERENCE_INTEGRATOR
                      and row.get("steps_per_m", row.get("steps")) == REFERENCE_STEPS]
    if len(reference_rows) != 1 or not isinstance(reference_rows[0].get("fitted"), dict):
        raise SystemExit("completed source run must contain exactly one DOP853/64 fine fit baseline")
    if reference_rows[0].get("start") != expected_start:
        raise SystemExit("fine-fit baseline did not use the expected shared start")
    validate_fitted_parameters(reference_rows[0]["fitted"], "fine DOP853/64")
    fit_parameters.append({
        "label": "fine-fit DOP853/64",
        "integrator": REFERENCE_INTEGRATOR,
        "steps_per_m": REFERENCE_STEPS,
        "fitted": reference_rows[0]["fitted"],
        "source_optimizer_diagnostics": {
            key: reference_rows[0].get(key) for key in (
                "optimizer_iterations", "optimizer_function_evaluations",
                "optimizer_converged_by_gradient_tolerance", "optimizer_stop_reason",
                "final_gradient_norm", "final_loss_vs_fine_target",
            )
        },
    })
    return source_run, fit_parameters


def validate_fitted_parameters(parameters: dict[str, Any], label: str) -> None:
    required = ("source_y_offset_mm", "voltage_ratio", "voltage_V")
    if any(not isinstance(parameters.get(key), (int, float))
           or not math.isfinite(float(parameters[key])) for key in required):
        raise SystemExit(f"source fit {label} has missing or non-finite fitted parameters")
    y_mm = float(parameters["source_y_offset_mm"])
    ratio = float(parameters["voltage_ratio"])
    voltage = float(parameters["voltage_V"])
    if not -5.0 <= y_mm <= 5.0 or not 0.2 <= ratio <= 1.8:
        raise SystemExit(f"source fit {label} has parameters outside configured bounds")
    if not math.isclose(voltage, ratio * fit.TRUE_VOLTAGE_V, rel_tol=1e-12, abs_tol=1e-8):
        raise SystemExit(f"source fit {label} voltage and voltage ratio disagree")


def normalized_relative_paths(hashes: dict[str, str]) -> dict[str, str]:
    return {str(path).replace("\\", "/"): value for path, value in hashes.items()}


def environment(device: torch.device) -> dict[str, Any]:
    try:
        import psutil
        total_ram = int(psutil.virtual_memory().total)
    except ImportError:
        total_ram = None
    properties = torch.cuda.get_device_properties(device) if device.type == "cuda" else None
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "numpy": np.__version__,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "device_memory_bytes": int(properties.total_memory) if properties else None,
        "host_total_ram_bytes": total_ram,
        "cpu_count_logical": os.cpu_count(),
        "git": fit.git_metadata(),
    }


def main() -> None:
    cli = parse_args()
    source_path = cli.source_run.resolve()
    output_path = cli.output.resolve()
    if not source_path.is_file():
        raise SystemExit(f"source run not found: {source_path}")
    if output_path == source_path:
        raise SystemExit("output path must not overwrite the completed source fit record")
    if output_path.exists() and not cli.resume:
        raise SystemExit(f"output already exists; choose a new path or use --resume: {output_path}")
    if cli.resume and not output_path.is_file():
        raise SystemExit(f"cannot resume: output checkpoint does not exist: {output_path}")
    source_run, parameter_sets = get_completed_parameters(source_path)
    source_configuration = source_run["configuration"]
    source_seed = int(source_configuration["seed"])
    if cli.seed == source_seed:
        raise SystemExit("validation seed must differ from source-run training seed")
    old_held_seed = source_run.get("held_out_validation", {}).get("seed")
    if old_held_seed is not None and cli.seed == old_held_seed:
        raise SystemExit("validation seed must differ from source-run held-out seed")

    device = torch.device(
        "cuda" if cli.device == "cuda" or (cli.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    dtype = torch.float64
    code_paths = (
        Path(__file__).resolve(),
        Path(fit.__file__).resolve(),
        REPOSITORY / "Examples" / "inverse" / "laser_scan_adapter.py",
        REPOSITORY / "centrex_trajectories" / "differentiable.py",
    )
    code_hashes = {
        str(path.relative_to(REPOSITORY)): sha256_file(path)
        for path in code_paths
    }
    source_hashes = normalized_relative_paths(
        source_run["run_signature"].get("code_fingerprints_sha256", {})
    )
    current_hashes = normalized_relative_paths(code_hashes)
    model_paths = (
        "Examples/inverse/production_scale_laser_fit.py",
        "Examples/inverse/laser_scan_adapter.py",
        "centrex_trajectories/differentiable.py",
    )
    mismatched_models = [
        path for path in model_paths
        if source_hashes.get(path) != current_hashes.get(path)
    ]
    if mismatched_models:
        raise SystemExit(
            "source-fit model fingerprint mismatch; refusing to reuse parameters with changed code: "
            + ", ".join(mismatched_models)
        )
    source_sha256 = sha256_file(source_path)
    environment_record = environment(device)
    run_signature = {
        "source_fit_sha256": source_sha256,
        "validation_particles": cli.particles,
        "chunk_size": cli.chunk_size,
        "validation_seed": cli.seed,
        "refinement_particles": cli.refinement_particles,
        "hard_validation_particles": cli.hard_validation_particles,
        "device": str(device),
        "device_name": environment_record["device_name"],
        "code_fingerprints_sha256": code_hashes,
    }
    result: dict[str, Any] = {
        "schema_version": 1,
        "benchmark": "million-particle out-of-sample inverse-fit transfer validation",
        "status": "running",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "run_signature": run_signature,
        "source_fit_record": {
            "path": str(source_path),
            "sha256": source_sha256,
            "timestamp_utc": source_run.get("timestamp_utc"),
            "training_seed": source_seed,
            "held_out_seed": old_held_seed,
        },
        "configuration": {
            "particles": cli.particles,
            "chunk_size": cli.chunk_size,
            "severity": "mild",
            "dtype": "float64",
            "device": str(device),
            "validation_seed": cli.seed,
            "source_generator": "production_scale_laser_fit.make_source",
            "evaluation_mode": "fixed-parameter smooth trace; no optimizer or gradients",
            "truth_parameters": {
                "source_y_offset_mm": TRUTH_Y_MM,
                "voltage_ratio": TRUTH_VOLTAGE_RATIO,
                "voltage_V": fit.TRUE_VOLTAGE_V,
            },
            "shared_target": {
                "integrator": REFERENCE_INTEGRATOR,
                "steps_per_m": REFERENCE_STEPS,
                "parameters": "truth",
                "scope": "all one million validation particles",
            },
            "reference_grid_refinement": {
                "integrator": REFERENCE_INTEGRATOR,
                "steps_per_m": REFINEMENT_STEPS,
                "particles": min(cli.refinement_particles, cli.particles),
            },
            "hard_validation_particles": min(cli.hard_validation_particles, cli.particles),
            "physics": {
                "force_model": "full_potential",
                "gravity_m_s2": [0.0, -9.81, 0.0],
                "field_start_m": fit.FIELD_START,
                "field_stop_m": fit.FIELD_STOP,
                "field_evaluation_buffer_m": fit.FIELD_EVALUATION_BUFFER_M,
                "lens_tilt_mrad": 0.0,
                "collision_detection": "events",
                "collision_substeps": 8,
                "smooth_width_m": 2.5e-4,
                "laser_edge_width_m": 2.5e-4,
                "time_edge_width_s": 2.0e-5,
                "scan_heights_mm": [-3.0, -1.5, 0.0, 1.5, 3.0],
                "time_range_ms": [5.0, 9.0],
                "time_bins": 16,
                "footprint_width_mm": [4.0, 1.0],
            },
            "fixed_parameter_sets": parameter_sets,
            "code_fingerprints_sha256": code_hashes,
        },
        "environment": environment_record,
        "passes": [],
        "interpretation_limits": [
            "Scores validate frozen fits on one independent seeded mild synthetic ensemble; they do not measure optimizer convergence.",
            "Candidate-resolution errors combine fitted-parameter transfer and integration discretization.",
            "DOP853/64 re-scoring uses one common resolution and isolates parameter transfer relative to the shared target.",
            "The DOP853/128 comparison is restricted to the recorded refinement subset and is a sensitivity check, not a rigorous error bound.",
            "Optional hard checks cover only the configured validation prefix and do not establish experimental fit quality.",
        ],
    }
    if cli.resume:
        previous = json.loads(output_path.read_text(encoding="utf-8"))
        if previous.get("run_signature") != run_signature:
            raise SystemExit("cannot resume: output checkpoint signature differs from this configuration")
        if previous.get("status") == "complete":
            print(json.dumps({
                "output": str(output_path),
                "status": "complete",
                "passes": len(previous.get("passes", [])),
                "fit_scores": len(previous.get("fixed_fit_scores", [])),
            }, indent=2))
            return
        if previous.get("status") != "running":
            raise SystemExit("cannot resume: existing output is not a running checkpoint")
        result = previous
    atomic_write(output_path, result)

    # Keep the 1m source in host memory; each pass stages at most chunk_size rows.
    source_cpu = fit.make_source(cli.particles, cli.seed, "mild", dtype)
    context = build_context(device, dtype)
    def save_pass(name: str, source: torch.Tensor, **kwargs: Any):
        pass_parameters = {
            "source_y_offset_mm": kwargs["y_mm"],
            "voltage_ratio": kwargs["voltage_ratio"],
        }
        existing = next((row for row in result.get("passes", []) if row.get("name") == name), None)
        if existing is not None:
            expected = {
                "integrator": kwargs["integrator"],
                "steps_per_m": kwargs["steps_per_m"],
                "smooth": kwargs.get("smooth", True),
                "source_rows": int(source.shape[0]),
                "parameters": pass_parameters,
            }
            if any(existing.get(key) != value for key, value in expected.items()):
                raise SystemExit(f"checkpoint pass {name!r} does not match its requested setup")
            if not isinstance(existing.get("trace_counts"), list):
                raise SystemExit(f"checkpoint pass {name!r} has no saved trace")
            trace = torch.as_tensor(existing["trace_counts"], device=device, dtype=dtype)
            return trace, existing.get("survivors"), existing
        trace, survivors, timing = timed_pass(
            source_cpu=source,
            count=int(source.shape[0]),
            chunk_size=cli.chunk_size,
            device=device,
            dtype=dtype,
            context=context,
            **kwargs,
        )
        pass_record = {
            "name": name,
            "integrator": kwargs["integrator"],
            "steps_per_m": kwargs["steps_per_m"],
            "smooth": kwargs.get("smooth", True),
            "source_rows": int(source.shape[0]),
            "parameters": pass_parameters,
            "trace_counts": trace.detach().cpu().tolist(),
            "survivors": survivors,
            **timing,
        }
        result["passes"].append(pass_record)
        atomic_write(output_path, result)
        return trace, survivors, pass_record

    # One target defines all scores, so every fit comparison uses identical
    # particles, truth parameters, force physics, and detector observable.
    target64, _, target_pass = save_pass(
        "shared_truth_target_dop853_64", source_cpu,
        integrator=REFERENCE_INTEGRATOR, steps_per_m=REFERENCE_STEPS,
        y_mm=TRUTH_Y_MM, voltage_ratio=TRUTH_VOLTAGE_RATIO,
    )
    result["shared_target_metrics"] = {
        "trace_counts": target64.detach().cpu().tolist(),
        "generation_pass": target_pass["name"],
    }
    atomic_write(output_path, result)

    if cli.refinement_particles:
        refine_count = min(cli.refinement_particles, cli.particles)
        subset = source_cpu[:refine_count]
        target64_subset, _, pass64 = save_pass(
            "refinement_subset_truth_dop853_64", subset,
            integrator=REFERENCE_INTEGRATOR, steps_per_m=REFERENCE_STEPS,
            y_mm=TRUTH_Y_MM, voltage_ratio=TRUTH_VOLTAGE_RATIO,
        )
        target128_subset, _, pass128 = save_pass(
            "refinement_subset_truth_dop853_128", subset,
            integrator=REFERENCE_INTEGRATOR, steps_per_m=REFINEMENT_STEPS,
            y_mm=TRUTH_Y_MM, voltage_ratio=TRUTH_VOLTAGE_RATIO,
        )
        result["reference_grid_refinement"] = {
            "particles": refine_count,
            "seed": cli.seed,
            "coarse_integrator": REFERENCE_INTEGRATOR,
            "coarse_steps_per_m": REFERENCE_STEPS,
            "fine_integrator": REFERENCE_INTEGRATOR,
            "fine_steps_per_m": REFINEMENT_STEPS,
            "coarse_pass": pass64["name"],
            "fine_pass": pass128["name"],
            "fine_vs_coarse_trace_metrics": trace_metrics(target128_subset, target64_subset, refine_count),
            "coarse_trace_counts": target64_subset.detach().cpu().tolist(),
            "fine_trace_counts": target128_subset.detach().cpu().tolist(),
        }
        atomic_write(output_path, result)

    scored_parameters: list[dict[str, Any]] = []
    for item in parameter_sets:
        fitted = item["fitted"]
        y_mm = float(fitted["source_y_offset_mm"])
        voltage_ratio = float(fitted["voltage_ratio"])
        common_trace, _, common_pass = save_pass(
            f"{item['label']}_common_dop853_64",
            source_cpu,
            integrator=REFERENCE_INTEGRATOR,
            steps_per_m=REFERENCE_STEPS,
            y_mm=y_mm,
            voltage_ratio=voltage_ratio,
        )
        row: dict[str, Any] = {
            "label": item["label"],
            "fit_integrator": item["integrator"],
            "fit_steps_per_m": item["steps_per_m"],
            "fitted_parameters": fitted,
            "source_optimizer_diagnostics": item["source_optimizer_diagnostics"],
            "common_reference_score": {
                "integrator": REFERENCE_INTEGRATOR,
                "steps_per_m": REFERENCE_STEPS,
                "metrics_vs_shared_truth_target": trace_metrics(common_trace, target64, cli.particles),
                "prediction_pass": common_pass["name"],
                "interpretation": "parameter transfer error at common evaluation resolution, on this independent sample",
            },
        }
        if (item["integrator"], item["steps_per_m"]) != (REFERENCE_INTEGRATOR, REFERENCE_STEPS):
            native_trace, _, native_pass = save_pass(
                f"{item['label']}_native_solver",
                source_cpu,
                integrator=item["integrator"],
                steps_per_m=item["steps_per_m"],
                y_mm=y_mm,
                voltage_ratio=voltage_ratio,
            )
            row["native_solver_score"] = {
                "integrator": item["integrator"],
                "steps_per_m": item["steps_per_m"],
                "metrics_vs_shared_truth_target": trace_metrics(native_trace, target64, cli.particles),
                "prediction_pass": native_pass["name"],
                "interpretation": "end-to-end fixed-fit and integration error at the candidate fit resolution",
            }
        scored_parameters.append(row)
        result["fixed_fit_scores"] = scored_parameters
        atomic_write(output_path, result)

    result["fixed_fit_scores"] = scored_parameters
    if cli.hard_validation_particles:
        hard_count = min(cli.hard_validation_particles, cli.particles)
        hard_source = source_cpu[:hard_count]
        hard_results = []
        for item in parameter_sets:
            fitted = item["fitted"]
            y_mm = float(fitted["source_y_offset_mm"])
            voltage_ratio = float(fitted["voltage_ratio"])
            reference_hard, reference_survivors, reference_pass = save_pass(
                f"{item['label']}_hard_dop853_64",
                hard_source,
                integrator=REFERENCE_INTEGRATOR,
                steps_per_m=REFERENCE_STEPS,
                y_mm=y_mm,
                voltage_ratio=voltage_ratio,
                smooth=False,
            )
            if (item["integrator"], item["steps_per_m"]) == (REFERENCE_INTEGRATOR, REFERENCE_STEPS):
                candidate_hard, candidate_survivors, candidate_pass = reference_hard, reference_survivors, reference_pass
            else:
                candidate_hard, candidate_survivors, candidate_pass = save_pass(
                    f"{item['label']}_hard_native_solver",
                    hard_source,
                    integrator=item["integrator"],
                    steps_per_m=item["steps_per_m"],
                    y_mm=y_mm,
                    voltage_ratio=voltage_ratio,
                    smooth=False,
                )
            hard_results.append({
                "label": item["label"],
                "particles": hard_count,
                "parameters": fitted,
                "candidate_integrator": item["integrator"],
                "candidate_steps_per_m": item["steps_per_m"],
                "candidate_survivors": candidate_survivors,
                "fine_solver_survivors_at_same_parameters": reference_survivors,
                "survivor_delta_vs_fine_solver": candidate_survivors - reference_survivors,
                "trace_metrics_vs_fine_solver_at_same_parameters": trace_metrics(
                    candidate_hard, reference_hard, hard_count
                ),
                "candidate_pass": candidate_pass["name"],
                "fine_reference_pass": reference_pass["name"],
            })
        result["hard_validation_at_fitted_parameters"] = {
            "particles": hard_count,
            "seed": cli.seed,
            "comparison": "candidate solver versus DOP853/64 at the same fixed fitted parameters",
            "results": hard_results,
        }
        atomic_write(output_path, result)

    result["status"] = "complete"
    result["completed_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    atomic_write(output_path, result)
    print(json.dumps({
        "output": str(output_path),
        "status": result["status"],
        "passes": len(result["passes"]),
        "fit_scores": len(result["fixed_fit_scores"]),
    }, indent=2))


if __name__ == "__main__":
    main()
