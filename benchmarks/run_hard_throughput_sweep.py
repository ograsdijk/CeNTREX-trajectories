"""Measure chunked hard-propagation throughput for the full TlF lens model.

The runner times complete particle batches while calling the production hard
propagator in fixed-size chunks. Total particle count and chunk size are
independent inputs. Timing excludes source generation and force construction,
but includes all propagation and collision-event work for every chunk.

Example 100k pilot::

    python benchmarks/run_hard_throughput_sweep.py --particles 100000 \
        --chunk-sizes 8192 16384 --integrator-steps-per-m rk4:64 rk4:128 rk4:256 \
        dop853:16 dop853:32 dop853:64 dop853:128 --devices cpu cuda \
        --sources typical near_wall --warmups 1 --repeats 1 \
        --output benchmarks/results/hard-throughput-100k-pilot.json

This script intentionally does not launch a multi-million-particle run by
default. Run the stages separately after selecting settings from prior
accuracy and throughput results.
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
import threading
import time
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from benchmarks.run_collision_location_convergence import _hit_rich_source
from benchmarks.run_integrator_accuracy_benchmark import (
    DETECTOR_Z,
    LENS_START,
    LENS_STOP,
    SEED,
    _make_physics,
    _numpy,
    _source,
)


class _PeakRssSampler:
    """Sample process RSS while one propagation pass is running."""

    def __init__(self, interval_s: float = 0.01):
        self.interval_s = interval_s
        self.peak_bytes: int | None = None
        self.min_system_available_bytes: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self):
        try:
            import psutil
        except ImportError:
            return self
        process = psutil.Process()
        self.peak_bytes = int(process.memory_info().rss)
        self.min_system_available_bytes = int(psutil.virtual_memory().available)

        def sample() -> None:
            while not self._stop.wait(self.interval_s):
                try:
                    value = int(process.memory_info().rss)
                    self.peak_bytes = max(self.peak_bytes or value, value)
                    available = int(psutil.virtual_memory().available)
                    self.min_system_available_bytes = min(
                        self.min_system_available_bytes or available, available
                    )
                except (OSError, psutil.Error):
                    return

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            try:
                import psutil

                self.peak_bytes = max(
                    self.peak_bytes or 0,
                    int(psutil.Process().memory_info().rss),
                )
            except (ImportError, OSError):
                pass


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], text=True, encoding="utf-8", stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _digest_pairs(ids: list[int], kinds: list[int]) -> str:
    if not ids:
        values = np.empty((0, 2), dtype=np.int64)
    else:
        values = np.column_stack((ids, kinds)).astype(np.int64, copy=False)
        values = values[np.lexsort((values[:, 1], values[:, 0]))]
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def _source_for(mode: str, count: int, seed: int, tilt: float) -> np.ndarray:
    if mode == "typical":
        return _source(count, seed)
    if mode == "near_wall":
        return _hit_rich_source(count, seed, tilt)
    raise ValueError(f"unsupported source mode: {mode}")


def _sync(torch: Any, device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def _run_pass(torch: Any, backend: Any, source: np.ndarray, *, device: str,
              source_mode: str, physics: dict[str, Any], integrator: str,
              steps_per_m: int, chunk_size: int, collect_ids: bool) -> dict[str, Any]:
    collision_ids: list[int] = []
    collision_kinds: list[int] = []
    survivor_count = 0
    collision_count = 0
    integration_report = None
    for start in range(0, len(source), chunk_size):
        stop = min(start + chunk_size, len(source))
        state = torch.as_tensor(source[start:stop], dtype=torch.float64, device=device)
        ids = torch.arange(start, stop, dtype=torch.int64, device=device)
        with torch.no_grad():
            result = backend.propagate_z_hard(
                state,
                DETECTOR_Z,
                backend="torch",
                particle_ids=ids,
                steps_per_m=steps_per_m,
                forces=physics["forces"],
                apertures=(physics["aperture"],) if source_mode == "typical" else (),
                volumes=(physics["bore"],),
                z_save=(LENS_START, LENS_STOP, DETECTOR_Z),
                integrator=integrator,
                collision_detection="events",
                collision_substeps=8,
            )
        if collect_ids:
            if integration_report is None:
                integration_report = result.integration_report.to_dict()
            kinds = _numpy(result.rejection_kind).astype(np.int64)
            chunk_ids = _numpy(result.source_particle_ids).astype(np.int64)
            rejected = kinds != 0
            collision_count += int(np.count_nonzero(rejected))
            collision_ids.extend(int(value) for value in chunk_ids[rejected])
            collision_kinds.extend(int(value) for value in kinds[rejected])
            survivor_count += int(np.count_nonzero(~rejected))
        del result, state, ids
    return {
        "collision_count": collision_count if collect_ids else None,
        "survivor_count": survivor_count if collect_ids else None,
        "collision_ids_and_kinds_sha256": _digest_pairs(collision_ids, collision_kinds)
        if collect_ids else None,
        "integration_report": integration_report,
    }


def _hardware(torch: Any) -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "python": sys.version,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_devices": [],
        "torch_cpu_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "torch_thread_policy": "PyTorch defaults; no benchmark-specific thread changes",
    }
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            info["cpu_model"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        info["cpu_model"] = platform.processor() or None
    try:
        import psutil

        info["physical_cpu_count"] = psutil.cpu_count(logical=False)
        info["system_memory_total_bytes"] = int(psutil.virtual_memory().total)
    except ImportError:
        info["physical_cpu_count"] = None
        info["system_memory_total_bytes"] = None
    if torch.cuda.is_available():
        try:
            driver = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True, encoding="utf-8", stderr=subprocess.DEVNULL,
            ).strip().splitlines()
        except (OSError, subprocess.CalledProcessError):
            driver = []
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            info["cuda_devices"].append({
                "index": index,
                "name": props.name,
                "total_memory_bytes": int(props.total_memory),
                "compute_capability": [props.major, props.minor],
                "driver_version": driver[index] if index < len(driver) else None,
            })
    return info


def _run_case(torch: Any, backend: Any, source: np.ndarray, *, device: str,
              source_mode: str, integrator: str, steps_per_m: float, chunk_size: int,
              warmups: int, repeats: int, tilt: float) -> dict[str, Any]:
    physics = _make_physics(
        torch, backend, device, torch.float64, "full_potential", integrator,
        0.05, 0.95, tilt,
    )
    for _ in range(warmups):
        _run_pass(torch, backend, source, device=device, source_mode=source_mode,
                  physics=physics, integrator=integrator, steps_per_m=steps_per_m,
                  chunk_size=chunk_size, collect_ids=False)
    _sync(torch, device)

    samples: list[float] = []
    peak_rss_samples: list[int | None] = []
    min_system_available_samples: list[int | None] = []
    peak_cuda_samples: list[int | None] = []
    swap_io_samples: list[dict[str, int] | None] = []
    for _ in range(repeats):
        try:
            import psutil

            swap_before = psutil.swap_memory()
        except ImportError:
            swap_before = None
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        _sync(torch, device)
        with _PeakRssSampler() as memory:
            start = time.perf_counter()
            _run_pass(torch, backend, source, device=device, source_mode=source_mode,
                      physics=physics, integrator=integrator, steps_per_m=steps_per_m,
                      chunk_size=chunk_size, collect_ids=False)
            _sync(torch, device)
            samples.append(time.perf_counter() - start)
        peak_rss_samples.append(memory.peak_bytes)
        min_system_available_samples.append(memory.min_system_available_bytes)
        if swap_before is not None:
            swap_after = psutil.swap_memory()
            swap_io_samples.append({
                "swap_in_bytes": int(swap_after.sin - swap_before.sin),
                "swap_out_bytes": int(swap_after.sout - swap_before.sout),
            })
        else:
            swap_io_samples.append(None)
        peak_cuda_samples.append(
            int(torch.cuda.max_memory_allocated(device)) if device.startswith("cuda") else None
        )

    validation: dict[str, Any] | None = None
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    validation = _run_pass(
        torch, backend, source, device=device, source_mode=source_mode,
        physics=physics, integrator=integrator, steps_per_m=steps_per_m,
        chunk_size=chunk_size, collect_ids=True,
    )
    validation_peak_cuda = (
        int(torch.cuda.max_memory_allocated(device)) if device.startswith("cuda") else None
    )
    return {
        "source_mode": source_mode,
        "device": device,
        "integrator": integrator,
        "steps_per_m": steps_per_m,
        "total_particles": int(len(source)),
        "chunk_size": int(chunk_size),
        "chunk_count": int((len(source) + chunk_size - 1) // chunk_size),
        "warmups": warmups,
        "timing_samples_seconds": samples,
        "median_seconds": median(samples),
        "particles_per_second": len(source) / median(samples),
        "peak_process_rss_samples_bytes": peak_rss_samples,
        "min_system_available_samples_bytes": min_system_available_samples,
        "system_swap_io_samples_bytes": swap_io_samples,
        "peak_cuda_allocated_samples_bytes": peak_cuda_samples,
        "validation_peak_cuda_allocated_bytes": validation_peak_cuda,
        "integration_report": validation["integration_report"] if validation else None,
        "validation": validation,
    }


def _parse_cases(values: list[str]) -> list[tuple[str, float]]:
    cases: list[tuple[str, float]] = []
    for value in values:
        try:
            method, raw_steps = value.split(":", 1)
            steps_per_m = float(raw_steps)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid case {value!r}; expected rk4:N or dop853:N") from exc
        if method not in {"rk4", "dop853"} or steps_per_m <= 0:
            raise argparse.ArgumentTypeError(f"invalid case {value!r}; expected rk4:N or dop853:N")
        cases.append((method, steps_per_m))
    return cases


def _checkpoint_signature(args: argparse.Namespace, cases: list[tuple[str, int]]) -> dict[str, Any]:
    """Keep only settings and code that can change a timed case or its source."""
    code_paths = (
        Path(__file__),
        Path("benchmarks/run_collision_location_convergence.py"),
        Path("benchmarks/run_integrator_accuracy_benchmark.py"),
        Path("centrex_trajectories/differentiable.py"),
    )
    return {
        "settings": {
            "particles": args.particles,
            "chunk_sizes": args.chunk_sizes,
            "cases": cases,
            "devices": args.devices,
            "sources": args.sources,
            "warmups": args.warmups,
            "repeats": args.repeats,
            "seed": args.seed,
            "tilt": args.tilt,
        },
        "code_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in code_paths
        },
    }


def _save_checkpoint(path: Path, signature: dict[str, Any], runs: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps({"signature": signature, "runs": runs}, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, required=True,
                        help="total rays per source, independent of chunk size")
    parser.add_argument("--chunk-sizes", type=int, nargs="+", required=True)
    parser.add_argument("--integrator-steps-per-m", nargs="+", required=True,
                        metavar="METHOD:STEPS_PER_M", help="e.g. rk4:128 dop853:64")
    parser.add_argument("--devices", nargs="+", choices=("cpu", "cuda"), default=("cpu", "cuda"))
    parser.add_argument("--sources", nargs="+", choices=("typical", "near_wall"), default=("typical", "near_wall"))
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--tilt", type=float, default=0.005)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="resume completed cases from the atomic checkpoint beside --output")
    args = parser.parse_args()
    if args.particles < 1 or any(size < 1 for size in args.chunk_sizes):
        parser.error("particle and chunk sizes must be positive")
    if args.warmups < 0 or args.repeats < 1:
        parser.error("warmups must be nonnegative and repeats must be positive")
    try:
        cases = _parse_cases(args.integrator_steps_per_m)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))

    import torch
    from centrex_trajectories import differentiable as backend

    if "cuda" in args.devices and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")

    signature = _checkpoint_signature(args, cases)
    checkpoint = args.output.with_name(args.output.name + ".checkpoint.json")
    if args.resume:
        if not checkpoint.exists():
            parser.error(f"no checkpoint to resume: {checkpoint}")
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved.get("signature") != signature:
            parser.error("checkpoint settings or code fingerprints differ; choose a new output path")
        runs = saved["runs"]
    else:
        if checkpoint.exists():
            parser.error(f"checkpoint already exists: {checkpoint}; use --resume or a new output path")
        runs = []
        _save_checkpoint(checkpoint, signature, runs)
    completed = {
        (row["source_mode"], row["device"], row["integrator"],
         row["steps_per_m"], row["chunk_size"])
        for row in runs
    }

    source_data = {
        mode: _source_for(mode, args.particles, args.seed, args.tilt)
        for mode in args.sources
    }
    for mode in args.sources:
        for device in args.devices:
            for integrator, steps_per_m in cases:
                for chunk_size in args.chunk_sizes:
                    key = (mode, device, integrator, steps_per_m, chunk_size)
                    if key in completed:
                        print("Resumed", mode, device, integrator, steps_per_m,
                              f"chunk={chunk_size}", flush=True)
                        continue
                    row = _run_case(
                        torch, backend, source_data[mode], device=device,
                        source_mode=mode, integrator=integrator, steps_per_m=steps_per_m,
                        chunk_size=chunk_size, warmups=args.warmups,
                        repeats=args.repeats, tilt=args.tilt,
                    )
                    runs.append(row)
                    _save_checkpoint(checkpoint, signature, runs)
                    print(mode, device, integrator, steps_per_m,
                          f"chunk={chunk_size}", f"median={row['median_seconds']:.3f}s",
                          f"rays/s={row['particles_per_second']:.0f}", flush=True)

    # Compare complete rejected-ID and rejection-kind sets at matched source,
    # device, chunk size, and batch size. RK4/128 is the campaign's anchor.
    anchors = {
        (row["source_mode"], row["device"], row["chunk_size"]): row["validation"]
        for row in runs
        if row["integrator"] == "rk4" and row["steps_per_m"] == 128
    }
    for row in runs:
        anchor = anchors.get((row["source_mode"], row["device"], row["chunk_size"]))
        if anchor is None:
            row["collision_id_parity_to_rk4_128"] = None
        else:
            row["collision_id_parity_to_rk4_128"] = {
                "same_collision_ids_and_kinds": (
                    row["validation"]["collision_ids_and_kinds_sha256"]
                    == anchor["collision_ids_and_kinds_sha256"]
                ),
                "collision_count_delta": (
                    row["validation"]["collision_count"] - anchor["collision_count"]
                ),
                "survivor_count_delta": (
                    row["validation"]["survivor_count"] - anchor["survivor_count"]
                ),
            }

    output = {
        "schema_version": 1,
        "benchmark": "Chunked production hard-propagation throughput",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "run_signature": signature,
        "revision": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")),
        "dirty_paths": [line[3:] for line in (_git("status", "--porcelain") or "").splitlines()],
        "hardware_and_software": _hardware(torch),
        "settings": {
            "seed": args.seed,
            "total_particles_per_source": args.particles,
            "chunk_sizes": args.chunk_sizes,
            "integrator_steps": [{"integrator": method, "steps_per_m": steps_per_m} for method, steps_per_m in cases],
            "devices": args.devices,
            "sources": args.sources,
            "warmups": args.warmups,
            "repeats": args.repeats,
            "dtype": "float64",
            "force_model": "packaged TlF full-potential COMSOL polynomial lens",
            "force_field_span_m": [0.05, 0.95],
            "gravity_m_per_s2": [0.0, -9.81, 0.0],
            "lens_and_bore_tilt_rad": args.tilt,
            "bore": "TiltedBore, radius 0.022225 m, span 0.25–0.75 m",
            "field_evaluation_guard_m": 0.001,
            "collision_detection": "events with 8 Hermite probe intervals per fixed step",
            "timing_scope": "full hard propagation across all chunks; excludes source generation, model construction, and ID validation pass",
            "source_definitions": {
                "typical": "seeded centered Gaussian position (1 mm sigma), transverse velocity (0.5 m/s sigma), longitudinal velocity uniform 120–180 m/s; aperture at z=0.10 m radius 18 mm enabled",
                "near_wall": "seeded outward-going rays 3–5 mm inside the bore wall, radial speed 0.9–2.2 m/s, longitudinal speed 120–180 m/s; entrance aperture disabled to retain the diagnostic beamlet",
            },
            "host_inventory_supplied_by_campaign_coordinator": {
                "cpu_model": "AMD Ryzen 7 9800X3D 8-Core Processor",
                "system_memory_total_bytes": 66186956800,
                "gpu": "NVIDIA GeForce RTX 5070 Ti",
                "gpu_memory_mib": 16303,
                "nvidia_driver": "591.86",
                "note": "Live runtime hardware_and_software fields are recorded separately; this inventory provides the exact PC labels requested for plot captions.",
            },
        },
        "runs": runs,
        "notes": [
            "Process RSS is sampled at 10 ms intervals when psutil is installed; it is a sampled process peak, not an OS-wide memory peak.",
            "CUDA peak memory is torch max_memory_allocated for the active device; it excludes context and driver reservations.",
            "Collision digest includes sorted (global input particle ID, rejection kind) pairs; survivor and rejection counts are recorded by the untimed validation pass.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, args.output)
    checkpoint.unlink()
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
