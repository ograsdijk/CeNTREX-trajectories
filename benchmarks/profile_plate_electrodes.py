"""Compare PlateElectrodes point-margin autograd storage and runtime.

Run from the repository root with ``.venv/Scripts/python benchmarks/profile_plate_electrodes.py``.
The candidate is isolated in ``plate_electrodes_profile`` and is not installed
into the production geometry. Records include ordinary pointwise margins and
the sampled ballistic minimum-margin path used by smooth collision propagation.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from centrex_trajectories.analytic_collisions import minimum_margin_constant_acceleration
from centrex_trajectories.differentiable import Gravity, propagate_z
from centrex_trajectories.plate_electrodes_profile import MemoryLightPlateElectrodes
from centrex_trajectories.volume_geometry import PlateElectrodes


SEED = 440927


def source(n: int, device: str) -> torch.Tensor:
    rng = np.random.default_rng(SEED)
    state = np.empty((n, 6), dtype=np.float64)
    state[:, :2] = rng.normal(scale=0.001, size=(n, 2))
    state[:, 2] = 0.15
    state[:, 3:5] = rng.normal(scale=0.5, size=(n, 2))
    state[:, 5] = rng.uniform(120.0, 180.0, size=n)
    return torch.from_numpy(state).to(device)


def make_plate(device: str, candidate: bool) -> PlateElectrodes:
    geometry = [
        torch.tensor(value, dtype=torch.float64, device=device, requires_grad=True)
        for value in (0.0, 0.0, 0.2, 0.8, 0.010, 0.004)
    ]
    plate_type = MemoryLightPlateElectrodes if candidate else PlateElectrodes
    return plate_type(*geometry)


def synchronize(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def measure_case(n: int, device: str, case: str, candidate: bool, warmups: int, repeats: int):
    state_base = source(n, device)
    acceleration_y = torch.tensor(-9.80665, dtype=torch.float64, device=device, requires_grad=True)
    duration = torch.full((n,), 0.004, dtype=torch.float64, device=device)
    plate = make_plate(device, candidate)
    label = "recompute_backward" if candidate else "pytorch_reference"

    def evaluate(track_grad: bool):
        state = state_base.detach().requires_grad_(track_grad)
        if case == "signed_margin":
            margin = plate.signed_margin(state)
        elif case == "minimum_margin":
            acceleration = torch.zeros((n, 3), dtype=torch.float64, device=device)
            acceleration = torch.cat(
                (acceleration[:, :1], acceleration_y.expand(n, 1), acceleration[:, 2:]), dim=1
            )
            margin = minimum_margin_constant_acceleration(
                plate, state, duration, acceleration, plate_samples=17
            )
        else:
            propagated = propagate_z(
                state,
                1.0,
                n_steps=128,
                forces=(Gravity((0.0, acceleration_y, 0.0)),),
                volumes=(plate,),
                z_save=(0.5,),
                smooth_width=2.5e-4,
                collision_detection="events",
                collision_substeps=8,
            )
            margin = propagated.smooth_survival
        return margin

    for _ in range(warmups):
        with torch.no_grad():
            evaluate(False)
        if case != "signed_margin":
            acceleration_y.grad = None
            loss = evaluate(True).mean()
            loss.backward()
    synchronize(device)

    forward_samples = []
    for _ in range(repeats):
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        synchronize(device)
        start_time = time.perf_counter()
        with torch.no_grad():
            output = evaluate(False)
        synchronize(device)
        forward_samples.append(time.perf_counter() - start_time)
        del output

    forward_backward_samples = []
    saved_tensor_samples = []
    peak_forward_backward = []
    for _ in range(repeats):
        plate_grads = [p for p in (plate.x, plate.y, plate.start, plate.stop, plate.width, plate.separation)
                       if isinstance(p, torch.Tensor)]
        for parameter in plate_grads:
            parameter.grad = None
        acceleration_y.grad = None
        saved = {"bytes": 0, "tensors": 0}

        def pack(tensor):
            saved["bytes"] += tensor.numel() * tensor.element_size()
            saved["tensors"] += 1
            return tensor

        def unpack(tensor):
            return tensor

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        synchronize(device)
        start_time = time.perf_counter()
        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            objective = evaluate(True).square().mean()
            objective.backward()
        synchronize(device)
        forward_backward_samples.append(time.perf_counter() - start_time)
        saved_tensor_samples.append(dict(saved))
        if device == "cuda":
            peak_forward_backward.append(torch.cuda.max_memory_allocated())
        del objective

    return {
        "particles": n,
        "device": device,
        "case": case,
        "implementation": label,
        "forward_seconds": forward_samples,
        "forward_median_seconds": statistics.median(forward_samples),
        "forward_backward_seconds": forward_backward_samples,
        "forward_backward_median_seconds": statistics.median(forward_backward_samples),
        "saved_tensor_bytes": [row["bytes"] for row in saved_tensor_samples],
        "saved_tensor_count": [row["tensors"] for row in saved_tensor_samples],
        "peak_cuda_forward_backward_bytes": peak_forward_backward or None,
        "gravity_gradient": (
            float(acceleration_y.grad.detach().cpu()) if acceleration_y.grad is not None else None
        ),
    }


def git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, nargs="+", default=(10_000, 100_000))
    parser.add_argument("--devices", nargs="+", choices=("cpu", "cuda"), default=("cpu", "cuda"))
    parser.add_argument("--cases", nargs="+",
                        choices=("signed_margin", "minimum_margin", "propagation"),
                        default=("signed_margin", "minimum_margin", "propagation"))
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path,
                        default=Path("benchmarks/results/plate-electrodes-profile-20260927.json"))
    args = parser.parse_args()
    records = []
    for case in args.cases:
        for n in args.particles:
            for device in args.devices:
                if device == "cuda" and not torch.cuda.is_available():
                    continue
                for candidate in (False, True):
                    record = measure_case(n, device, case, candidate, args.warmups, args.repeats)
                    records.append(record)
                    print(case, n, device, record["implementation"],
                          f"fwd={record['forward_median_seconds']:.4f}s",
                          f"fwd+bwd={record['forward_backward_median_seconds']:.4f}s",
                          f"saved={statistics.median(record['saved_tensor_bytes']) / 1e6:.1f}MB",
                          flush=True)

    result = {
        "schema_version": 1,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "revision": git_revision(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "numpy": np.__version__,
        },
        "settings": {
            "seed": SEED,
            "dtype": "float64",
            "warmups": args.warmups,
            "repeats": args.repeats,
            "particles": args.particles,
            "devices": args.devices,
            "cases": args.cases,
        },
        "plate_geometry": {
            "y_width_m": 0.010,
            "x_gap_m": 0.004,
            "z_bounds_m": [0.2, 0.8],
            "acceleration_m_s2": [0.0, -9.80665, 0.0],
            "minimum_margin_samples": 17,
            "custom_backward_note": "MemoryLightPlateElectrodes uses a custom recomputing first-order backward; default PlateElectrodes is unchanged",
        },
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
