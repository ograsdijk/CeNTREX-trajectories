"""Compare current dense event checks with parallel legacy SciPy on one lens.

Run from the repository root::

    python benchmarks/run_current_collision_vs_scipy.py \
      --output benchmarks/results/current-collision-vs-scipy-local.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import torch

import run_benchmarks as base
from centrex_trajectories import differentiable as backend


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--scipy-cores", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.warmups < 0 or args.repeats < 1 or args.scipy_cores < 1:
        parser.error("warmups must be nonnegative; repeats and scipy-cores must be positive")

    cases = []
    for name, n in (("near_wall", 1000), ("common_source", 10000)):
        initial = base._initial_states(n, base.SEED)
        if name == "near_wall":
            near = n // 2
            initial[:near, 0] = 0.018
            initial[:near, 1] = 0.0
            initial[:near, 3] = 1.5
            initial[:near, 4] = 0.0
            distribution = (
                "half source particles at x=18 mm with vx=1.5 m/s outward; "
                f"remainder common source distribution (n_near_wall={near})"
            )
        else:
            distribution = (
                "common source distribution: x/y normal sigma=1 mm; "
                "vx/vy normal sigma=0.01 m/s"
            )
        records = base._polynomial_lens_case(
            torch, backend, n, initial,
            "both" if torch.cuda.is_available() else "cpu", torch.float64,
            args.warmups, args.repeats, args.scipy_cores, distribution,
            include_hard_events=True,
        )
        cases.append({"name": name, "particles": n, "records": records})

    payload = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git": base._git_metadata(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "scipy": base._version("scipy"),
            "joblib": base._version("joblib"),
            "torch": torch.__version__,
            "cuda_device_name": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            ),
        },
        "settings": {
            "seed": base.SEED,
            "warmups": args.warmups,
            "repeats": args.repeats,
            "scipy_cores": args.scipy_cores,
            "tensor_collision_detection": "events",
            "tensor_collision_substeps": 8,
            "tensor_solvers": ["dense propagate_z", "hard propagate_z_hard"],
            "dtype": "float64",
        },
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for case in cases:
        print(case["name"], case["particles"])
        for record in case["records"]:
            print(record["backend"], record["device"],
                  record["forward"]["median_seconds"], record["survivors"])
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
