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
)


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


def _run(backend: Any, torch: Any, source: Any, n_steps: int,
         integrator: str, tilt: float, repeats: int,
         device: str, warmups: int = 0) -> tuple[Any, list[float]]:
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
            n_steps=n_steps,
            forces=physics["forces"],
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


def _comparison(coarse: Any, reference: Any,
                runtime_samples: list[float], reference_steps: int,
                tilt: float) -> dict[str, Any]:
    ch, rh = _hits(coarse), _hits(reference)
    common = sorted(set(ch) & set(rh))
    same_kind = [pid for pid in common if ch[pid]["kind"] == rh[pid]["kind"]]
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
            "max": float(np.max(values)) if values.size else None,
        }

    return {
        "reference_steps": reference_steps,
        "coarse_hit_count": len(ch),
        "reference_hit_count": len(rh),
        "same_hit_ids_and_kinds": len(ch) == len(rh) and set(ch) == set(rh) and len(same_kind) == len(common),
        "common_hit_count": len(common),
        "compared_same_kind_hit_count": len(same_kind),
        "collision_id_symmetric_difference_count": len(set(ch) ^ set(rh)),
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
    parser.add_argument("--throughput-cases", nargs="+", default=None,
                        help="explicit integrator:steps throughput cases, e.g. rk4:128 dop853:64")
    parser.add_argument("--throughput-warmups", type=int, default=0)
    parser.add_argument("--steps", type=int, nargs="+", default=(16, 32, 64, 128, 256))
    parser.add_argument("--reference-steps", type=int, nargs="+", default=(2048, 4096))
    parser.add_argument("--integrators", nargs="+", choices=("rk4", "dop853"), default=("rk4", "dop853"))
    parser.add_argument("--tilt", type=float, default=0.005)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.particles < 1 or args.throughput_particles < 0 or args.repeats < 1 or args.throughput_warmups < 0 or any(n < 1 for n in args.steps + args.reference_steps):
        parser.error("particle, repeat, and step counts must be positive")
    if min(args.reference_steps) <= max(args.steps):
        parser.error("reference step counts must exceed every tested step count")
    throughput_cases = None
    if args.throughput_cases is not None:
        try:
            throughput_cases = []
            for item in args.throughput_cases:
                method, count = item.split(":", 1)
                parsed_count = int(count)
                if method not in ("rk4", "dop853") or parsed_count < 1:
                    raise ValueError(item)
                throughput_cases.append((method, parsed_count))
        except ValueError:
            parser.error("throughput-cases must contain rk4:N or dop853:N values")

    import torch
    from centrex_trajectories import differentiable as backend

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")

    source_np = _hit_rich_source(args.particles, args.seed, args.tilt)
    source = torch.as_tensor(source_np, dtype=torch.float64, device=args.device)
    # Refine RK4 once beyond the primary reference and compare reference hit
    # locations to expose uncertainty in the nominally fine reference.
    refs: dict[int, Any] = {}
    reference_timing: dict[int, list[float]] = {}
    with torch.no_grad():
        for steps in args.reference_steps:
            refs[steps], reference_timing[steps] = _run(
                backend, torch, source, steps, "rk4", args.tilt, 1, args.device
            )
        rows = []
        for integrator in args.integrators:
            for steps in args.steps:
                result, samples = _run(
                    backend, torch, source, steps, integrator, args.tilt,
                    args.repeats, args.device,
                )
                for reference_steps in args.reference_steps:
                    rows.append({
                        "integrator": integrator,
                        "steps": steps,
                        "comparison": _comparison(
                            result, refs[reference_steps], samples,
                            reference_steps, args.tilt,
                        ),
                    })

    uncertainty = None
    if len(args.reference_steps) >= 2:
        low, high = args.reference_steps[-2:]
        uncertainty = _comparison(
            refs[low], refs[high], reference_timing[low], high, args.tilt
        )
    throughput_rows = []
    throughput_hit_ids: dict[tuple[str, int], set[int]] = {}
    if args.throughput_particles:
        large_source = torch.as_tensor(
            _hit_rich_source(args.throughput_particles, args.seed, args.tilt),
            dtype=torch.float64,
            device=args.device,
        )
        with torch.no_grad():
            selected_throughput_cases = throughput_cases or [
                (integrator, steps)
                for integrator in args.integrators for steps in args.steps
            ]
            for integrator, steps in selected_throughput_cases:
                large_result, timing_samples = _run(
                    backend, torch, large_source, steps, integrator,
                    args.tilt, args.repeats, args.device,
                    warmups=args.throughput_warmups,
                )
                large_hits = _hits(large_result)
                throughput_hit_ids[(integrator, steps)] = set(large_hits)
                throughput_rows.append({
                    "integrator": integrator,
                    "steps": steps,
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
                row_key = (row["integrator"], row["steps"])
                if row_key == baseline_key:
                    continue
                other_ids = throughput_hit_ids[row_key]
                row["comparison_to"] = {
                    "integrator": baseline_key[0],
                    "steps": baseline_key[1],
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
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": args.device,
            "throughput_particles": args.throughput_particles,
            "throughput_cases": args.throughput_cases,
            "throughput_warmups": args.throughput_warmups,
        },
        "settings": {
            "seed": args.seed,
            "particles": args.particles,
            "steps": args.steps,
            "integrators": args.integrators,
            "reference_steps": args.reference_steps,
            "reference_integrator": "RK4",
            "repeats": args.repeats,
            "tilt_rad": args.tilt,
            "force_model": "full_potential packaged TlF COMSOL polynomial lens",
            "force_field_span_m": [0.05, 0.95],
            "mechanical_bore": "TiltedBore, radius 0.022225 m, span 0.25–0.75 m",
            "field_evaluation_guard_m": 0.001,
            "collision_detection": "events, 8 Hermite probe intervals per step",
            "device": args.device,
            "source": {
                "generation": "seeded outward-going near-wall rays generated by this runner",
                "initial_radial_clearance_m": [0.003, 0.005],
                "radial_speed_m_per_s": [0.9, 2.2],
                "transverse_speed_jitter_m_per_s": 0.03,
                "longitudinal_speed_m_per_s": [120.0, 180.0],
            },
        },
        "reference_refinement": {
            "comparison": uncertainty,
            "interpretation": "difference between the two finest references; estimate of reference sensitivity, not a rigorous error bound",
        },
        "runs": rows,
        "throughput_runs": throughput_rows,
    }
    output_path = args.output or Path(f"benchmarks/results/collision-location-convergence-{args.device}.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Wrote", output_path)
    for row in rows:
        cmp = row["comparison"]
        print(row["integrator"], row["steps"], "vs", cmp["reference_steps"],
              "hits", cmp["coarse_hit_count"], "same", cmp["same_hit_ids_and_kinds"],
              "max position error", cmp["contact_position_error_m"]["max"],
              "median s", cmp["forward_median_seconds"])


if __name__ == "__main__":
    main()
