"""Measure gravity-inclusive propagation before and after analytic dispatch.

Run from the repository root. The baseline is loaded from a pinned Git revision
in memory, so a later implementation change cannot alter its measurements.
Each invocation measures one implementation in a fresh Python process.
"""

from __future__ import annotations

import argparse
import inspect
import datetime as dt
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch

from centrex_trajectories import differentiable as current_backend


SEED = 20260926
BASELINE_REF = "95e1c0b"


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True, encoding="utf-8",
                                   stderr=subprocess.DEVNULL).strip()


def _backend(implementation: str, baseline_ref: str):
    if implementation == "current":
        return current_backend
    source = _git("show", f"{baseline_ref}:centrex_trajectories/differentiable.py")
    name = "centrex_trajectories._benchmark_baseline_differentiable"
    spec = importlib.util.spec_from_loader(name, loader=None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(source, f"{baseline_ref}:differentiable.py", "exec"), module.__dict__)
    return module


def _source(n: int, device: str) -> torch.Tensor:
    rng = np.random.default_rng(SEED)
    state = np.empty((n, 6), dtype=np.float64)
    state[:, :2] = rng.normal(scale=0.001, size=(n, 2))
    state[:, 2] = 0.0
    state[:, 3:5] = rng.normal(scale=0.5, size=(n, 2))
    state[:, 5] = rng.uniform(120.0, 180.0, size=n)
    return torch.from_numpy(state).to(device)


def _setup(backend, scenario: str, gravity_y: torch.Tensor):
    forces = [backend.Gravity((0.0, gravity_y, 0.0))]
    apertures = []
    volumes = []
    if scenario == "bore":
        volumes.append(backend.Bore(0.0, 0.0, 0.2, 0.8, 0.0042))
    elif scenario == "plates":
        volumes.append(backend.PlateElectrodes(0.0, 0.0, 0.2, 0.8, 0.010, 0.004))
    elif scenario == "lens":
        import run_pruning_benchmark as pruning

        physics = pruning._make_physics()
        forces.append(backend.Segment(pruning.LENS_START, pruning.LENS_STOP, physics["force"]))
        apertures.append(backend.CircularAperture(pruning.APERTURE_Z, 0.018))
        volumes.extend(
            (
                backend.Bore(0.0, 0.0, pruning.TRANSPORT_BORE_START,
                             pruning.TRANSPORT_BORE_STOP, pruning.TRANSPORT_BORE_RADIUS),
                backend.Bore(0.0, 0.0, pruning.LENS_START,
                             pruning.LENS_STOP, pruning.BORE_RADIUS),
            )
        )
    return dict(forces=tuple(forces), apertures=tuple(apertures), volumes=tuple(volumes))


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def _measure(backend, n: int, device: str, scenario: str, api: str,
             warmups: int, repeats: int, steps_per_m: float, collision_substeps: int,
             forward_only: bool, objective_kind: str):
    state = _source(n, device)
    propagator = backend.propagate_z if api == "dense" else backend.propagate_z_hard
    kwargs = dict(steps_per_m=steps_per_m, collision_detection="events",
                  collision_substeps=collision_substeps, z_save=(0.5,))
    # Time PyTorch, not the compiled code. Revisions before 0.6.0 have no choice.
    if "backend" in inspect.signature(propagator).parameters:
        kwargs["backend"] = "torch"
    gravity_y = torch.tensor(-9.80665, dtype=torch.float64, device=device,
                             requires_grad=True)
    physics = _setup(backend, scenario, gravity_y)

    def forward():
        return propagator(state, 1.0, **kwargs, **physics)

    for _ in range(warmups):
        with torch.no_grad():
            forward()
    _sync(device)
    forward_samples = []
    survivor_counts = []
    peak_cuda_bytes = []
    integration_report = None
    for _ in range(repeats):
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        _sync(device)
        start = time.perf_counter()
        with torch.no_grad():
            result = forward()
        _sync(device)
        forward_samples.append(time.perf_counter() - start)
        survivor_counts.append(int(result.hard_survival.sum().item()))
        integration_report = result.integration_report.to_dict()
        if device == "cuda":
            peak_cuda_bytes.append(torch.cuda.max_memory_allocated())
        del result

    backward_samples = []
    peak_backward_cuda_bytes = []
    for _ in range(0 if forward_only else repeats):
        gravity_y.grad = None
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        _sync(device)
        start = time.perf_counter()
        result = forward()
        # This objective tests the differentiable trajectory, including the
        # effect of gravity; hard survivor selection remains discrete.
        if objective_kind == "smooth_survival":
            objective = result.smooth_survival.mean()
        elif result.final_state.numel():
            objective = result.final_state[:, 1].mean()
        else:
            objective = gravity_y * 0.0
        objective.backward()
        _sync(device)
        backward_samples.append(time.perf_counter() - start)
        if device == "cuda":
            peak_backward_cuda_bytes.append(torch.cuda.max_memory_allocated())
        del result, objective
    return {
        "particles": n, "device": device, "scenario": scenario, "api": api,
        "objective": objective_kind,
        "forward_seconds": forward_samples,
        "forward_median_seconds": median(forward_samples),
        "forward_backward_seconds": backward_samples,
        "forward_backward_median_seconds": median(backward_samples) if backward_samples else None,
        "survivors": survivor_counts,
        "integration_report": integration_report,
        "peak_cuda_allocated_bytes": peak_cuda_bytes or None,
        "peak_forward_backward_cuda_allocated_bytes": peak_backward_cuda_bytes or None,
        "gravity_gradient_last": (float(gravity_y.grad.detach().cpu())
                                  if gravity_y.grad is not None else None),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--implementation", choices=("baseline", "current"), required=True)
    parser.add_argument("--baseline-ref", default=BASELINE_REF)
    parser.add_argument("--particles", type=int, nargs="+", default=(10000, 100000, 1000000))
    parser.add_argument("--devices", nargs="+", choices=("cpu", "cuda"), default=("cpu", "cuda"))
    parser.add_argument("--scenarios", nargs="+", choices=("drift", "bore", "plates", "lens"),
                        default=("drift", "bore", "plates", "lens"))
    parser.add_argument("--apis", nargs="+", choices=("dense", "hard"), default=("dense", "hard"))
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--steps-per-m", type=float, default=128)
    parser.add_argument("--collision-substeps", type=int, default=8)
    parser.add_argument("--forward-only", action="store_true",
                        help="Skip the gradient pass, for single-batch million-particle lens runs")
    parser.add_argument("--objective", choices=("final_y", "smooth_survival"),
                        default="final_y", help="Scalar objective for backward timing")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.warmups < 0 or args.repeats < 1 or args.steps_per_m <= 0 or args.collision_substeps < 1:
        parser.error("warmups must be nonnegative; repeats, steps-per-m, and substeps must be positive")
    if any(n < 1 for n in args.particles):
        parser.error("particle counts must be positive")
    if args.objective == "smooth_survival" and "hard" in args.apis and not args.forward_only:
        parser.error("smooth_survival objective requires --apis dense")
    backend = _backend(args.implementation, args.baseline_ref)
    records = []
    skipped = []
    for scenario in args.scenarios:
        for n in args.particles:
            for device in args.devices:
                if device == "cuda" and not torch.cuda.is_available():
                    skipped.extend(
                        {"scenario": scenario, "particles": n, "device": device,
                         "api": api, "reason": "CUDA unavailable"}
                        for api in args.apis
                    )
                    continue
                for api in args.apis:
                    record = _measure(backend, n, device, scenario, api,
                                      args.warmups, args.repeats, args.steps_per_m,
                                      args.collision_substeps, args.forward_only,
                                      args.objective)
                    records.append(record)
                    print(scenario, n, device, api,
                          f"forward={record['forward_median_seconds']:.3f}s",
                          f"forward+backward={record['forward_backward_median_seconds']}",
                          flush=True)
    payload = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "implementation": args.implementation,
        "baseline_ref": args.baseline_ref,
        "worktree_revision": _git("rev-parse", "HEAD"),
        "worktree_dirty": bool(_git("status", "--porcelain")),
        "environment": {
            "python": sys.version, "platform": platform.platform(),
            "logical_cpu_count": os.cpu_count(), "numpy": np.__version__,
            "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "settings": {"seed": SEED, "dtype": "float64", "warmups": args.warmups,
                     "repeats": args.repeats, "steps_per_m": args.steps_per_m,
                     "collision_substeps": args.collision_substeps,
                     "forward_only": args.forward_only,
                     "objective": args.objective,
                     "scenarios": args.scenarios, "particles": args.particles,
                     "devices": args.devices, "apis": args.apis},
        "workload": {
            "source": "x,y normal sigma=1 mm; vx,vy normal sigma=0.5 m/s; "
                      "vz uniform 120..180 m/s; common z=0",
            "z_stop_m": 1.0, "z_save_m": [0.5],
            "gravity_m_s2": [0.0, -9.80665, 0.0],
            "bore": {"start_m": 0.2, "stop_m": 0.8, "radius_m": 0.0042},
            "plates": {"start_m": 0.2, "stop_m": 0.8,
                       "width_y_m": 0.010, "separation_x_m": 0.004},
            "lens": {"type": "packaged TlF COMSOL-fit polynomial",
                     "start_m": 0.25, "stop_m": 0.75,
                     "voltage_v": 30000.0, "bore_radius_m": 0.022225,
                     "transport_bore_start_m": 0.12,
                     "transport_bore_stop_m": 0.22,
                     "transport_bore_radius_m": 0.0042,
                     "aperture_z_m": 0.10, "aperture_radius_m": 0.018},
        },
        "records": records,
        "skipped": skipped,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
