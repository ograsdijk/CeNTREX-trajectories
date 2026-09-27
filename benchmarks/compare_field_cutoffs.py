"""Compare laser traces from four axial cutoffs of the corrected lens field.

Run from the repository root. Each span replays the same seeded source and
mechanical geometry. The COMSOL-fit force uses ``full_potential`` and a field
evaluation guard 1 mm beyond the mechanical lens bore. No optimizer is run.
"""

from __future__ import annotations

import argparse
import datetime as dt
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

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from centrex_trajectories.beamline_objects import ElectrostaticLensPolynomial, lens_coeffs_default
from centrex_trajectories.differentiable import (
    Bore,
    CircularAperture,
    DoubleRichardsProfile,
    Gravity,
    LensFrameSegment,
    PolynomialElectrostaticLens,
    TiltedBore,
    propagate_z,
    propagate_z_hard,
)
from centrex_trajectories.particles import TlF
from centrex_trajectories.polynomials import Polynomial2D
from centrex_trajectories.utils import double_richards_symmetric

from Examples.inverse import production_scale_laser_fit as fit
from Examples.inverse.laser_scan_adapter import laser_height_traces


FIELD_SPANS = ((0.0, 1.0), (0.05, 0.95), (0.1, 0.9), (0.25, 0.75))
LENS_MIDDLE = (fit.LENS_START + fit.LENS_STOP) / 2
FIELD_EVALUATION_GUARD_M = 0.001
SCAN_HEIGHTS_MM = (-3.0, -1.5, 0.0, 1.5, 3.0)
TIME_RANGE_MS = (5.0, 9.0)
TIME_BINS = 16
TRUE_Y_OFFSET_MM = 0.7


def git_info() -> dict[str, Any]:
    def git(*args: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", *args], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return {
        "revision": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain=v1")),
    }


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cutoff_to_lens_z(global_z: float, tilt: float) -> float:
    return float(np.cos(tilt) * (global_z - LENS_MIDDLE))


def make_force_region(
    field_start: float,
    field_stop: float,
    voltage: float,
    tilt: float,
) -> LensFrameSegment:
    """Build the corrected polynomial force and its lens-frame active span."""
    profile = DoubleRichardsProfile(**fit.PROFILE_PARAMETERS)
    legacy_lens = ElectrostaticLensPolynomial(
        "COMSOL-fit polynomial lens for field-cutoff comparison",
        [],
        fit.LENS_START,
        fit.LENS_STOP,
        voltage,
        fit.LENS_BORE_RADIUS_M,
        x=0.0,
        y=0.0,
        tilt=tilt,
        stark_potential=None,
        potential_xy=Polynomial2D(kx=6, ky=6, coeffs=lens_coeffs_default),
        potential_z=lambda z: double_richards_symmetric(
            z - LENS_MIDDLE, **fit.PROFILE_PARAMETERS
        ),
    )
    force = PolynomialElectrostaticLens.from_legacy(
        legacy_lens,
        mass=float(TlF().mass),
        potential_z=profile,
        potential_z_derivative=profile.derivative,
        potential_z_second_derivative=profile.second_derivative,
        pivot_z=LENS_MIDDLE,
        force_model="full_potential",
    )
    force.voltage = voltage
    field_region = TiltedBore(
        0.0,
        0.0,
        _cutoff_to_lens_z(field_start, tilt),
        _cutoff_to_lens_z(field_stop, tilt),
        fit.LENS_BORE_RADIUS_M + FIELD_EVALUATION_GUARD_M,
        tilt=tilt,
        pivot_z=LENS_MIDDLE,
    )
    return LensFrameSegment(force, field_region)


def make_mechanical_volumes(tilt: float):
    """Use identical transport and mechanical bores for every field span."""
    return (
        Bore(
            0.0,
            0.0,
            fit.TRANSPORT_BORE_START,
            fit.TRANSPORT_BORE_STOP,
            fit.TRANSPORT_BORE_RADIUS_M,
        ),
        TiltedBore(
            0.0,
            0.0,
            _cutoff_to_lens_z(fit.LENS_START, tilt),
            _cutoff_to_lens_z(fit.LENS_STOP, tilt),
            fit.LENS_BORE_RADIUS_M,
            tilt=tilt,
            pivot_z=LENS_MIDDLE,
        ),
    )


def profile_cutoff_values(field_start: float, field_stop: float, tilt: float):
    profile = DoubleRichardsProfile(**fit.PROFILE_PARAMETERS)
    values = {}
    for label, global_z in (("start", field_start), ("stop", field_stop)):
        local_z = _cutoff_to_lens_z(global_z, tilt)
        z = torch.tensor(local_z, dtype=torch.float64)
        values[label] = {
            "global_z_m": float(global_z),
            "lens_frame_z_m": local_z,
            "Z": float(profile(z)),
            "dZ_dz_per_m": float(profile.derivative(z)),
            "d2Z_dz2_per_m2": float(profile.second_derivative(z)),
        }
    return values


def propagate_traces(
    chunks: tuple[torch.Tensor, ...],
    *,
    args: argparse.Namespace,
    lens_region: LensFrameSegment,
    heights: torch.Tensor,
    edges: torch.Tensor,
    aperture: Any,
    volumes: tuple[Any, ...],
):
    propagate = propagate_z_hard if args.hard else propagate_z
    trace_total = None
    survivor_count = 0
    for source in chunks:
        result = propagate(
            source,
            fit.Z_STOP,
            n_steps=args.steps,
            integrator=args.integrator,
            forces=(Gravity((0.0, -9.81, 0.0)), lens_region),
            apertures=(aperture,),
            volumes=volumes,
            collision_detection=args.collision_detection,
            collision_substeps=args.collision_substeps,
            **({} if args.hard else {"smooth_width": args.smooth_width}),
        )
        survival = None if args.hard else result.smooth_survival
        contribution = laser_height_traces(
            result.final_state,
            result.final_time,
            heights,
            edges,
            footprint_width_x=args.footprint_x_mm * 1e-3,
            footprint_width_y=args.footprint_y_mm * 1e-3,
            survival_weight=survival,
            smooth=not args.hard,
            spatial_edge_width=args.laser_edge_width,
            time_edge_width=args.time_edge_width,
        )["traces"]
        trace_total = contribution.clone() if trace_total is None else trace_total + contribution
        survivor_count += int(result.final_state.shape[0]) if args.hard else int(result.hard_survival.sum())
    if trace_total is None:
        raise ValueError("empty source chunk list")
    return trace_total.detach(), survivor_count


def run_span(
    chunks: tuple[torch.Tensor, ...],
    *,
    args: argparse.Namespace,
    span: tuple[float, float],
    heights: torch.Tensor,
    edges: torch.Tensor,
    aperture: Any,
    volumes: tuple[Any, ...],
):
    timings = []
    peaks = []
    traces = survivors = None
    lens_region = make_force_region(*span, fit.TRUE_VOLTAGE_V, args.lens_tilt_mrad * 1e-3)
    for _ in range(args.repeats):
        if args.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(args.device)
        _sync(args.device)
        started = time.perf_counter()
        with torch.no_grad():
            traces, survivors = propagate_traces(
                chunks,
                args=args,
                lens_region=lens_region,
                heights=heights,
                edges=edges,
                aperture=aperture,
                volumes=volumes,
            )
        _sync(args.device)
        timings.append(time.perf_counter() - started)
        if args.device.type == "cuda":
            peaks.append(int(torch.cuda.max_memory_allocated(args.device)))
    return traces, survivors, timings, peaks or None


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=10_000)
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--integrator", choices=("rk4", "rk45", "dop853"), default="dop853")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--seed", type=int, default=fit.SEED)
    parser.add_argument("--severity", choices=("mild", "severe"), default="mild")
    parser.add_argument("--hard", action="store_true", help="compare hard-pruned traces and survivor counts")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--warmups", type=int, default=0)
    parser.add_argument("--lens-tilt-mrad", type=float, default=0.0)
    parser.add_argument("--smooth-width", type=float, default=2.5e-4)
    parser.add_argument("--laser-edge-width", type=float, default=2.5e-4)
    parser.add_argument("--time-edge-width", type=float, default=2.0e-5)
    parser.add_argument("--footprint-x-mm", type=float, default=4.0)
    parser.add_argument("--footprint-y-mm", type=float, default=1.0)
    parser.add_argument("--collision-detection", choices=("events", "nodes"), default="events")
    parser.add_argument("--collision-substeps", type=int, default=8)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/field-cutoffs-20260927.json"),
    )
    args = parser.parse_args()
    for name in ("particles", "chunk_size", "steps", "repeats", "collision_substeps"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.warmups < 0:
        parser.error("--warmups must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    return args


def main():
    args = parse_args()
    device_name = "cuda" if args.device == "cuda" or (
        args.device == "auto" and torch.cuda.is_available()
    ) else "cpu"
    args.device = torch.device(device_name)
    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    source = fit.make_source(args.particles, args.seed, args.severity, dtype).to(args.device)
    source[:, 1] += TRUE_Y_OFFSET_MM * 1e-3
    chunks = tuple(source.split(args.chunk_size))
    heights = torch.tensor(SCAN_HEIGHTS_MM, device=args.device, dtype=dtype) * 1e-3
    t0, t1 = TIME_RANGE_MS
    edges = torch.linspace(
        t0 * 1e-3, t1 * 1e-3, TIME_BINS + 1, device=args.device, dtype=dtype
    )
    aperture = CircularAperture(fit.APERTURE_Z, fit.APERTURE_RADII_M[args.severity])
    volumes = make_mechanical_volumes(args.lens_tilt_mrad * 1e-3)

    records = []
    reference = None
    for index, span in enumerate(FIELD_SPANS):
        for _ in range(args.warmups):
            with torch.no_grad():
                propagate_traces(
                    chunks,
                    args=args,
                    lens_region=make_force_region(
                        *span, fit.TRUE_VOLTAGE_V, args.lens_tilt_mrad * 1e-3
                    ),
                    heights=heights,
                    edges=edges,
                    aperture=aperture, volumes=volumes,
                )
        traces, survivors, timings, peaks = run_span(
            chunks,
            args=args,
            span=span,
            heights=heights,
            edges=edges,
            aperture=aperture,
            volumes=volumes,
        )
        if index == 0:
            reference = traces
        delta = traces - reference
        records.append(
            {
                "field_span_global_z_m": list(span),
                "field_span_lens_frame_z_m": [
                    _cutoff_to_lens_z(span[0], args.lens_tilt_mrad * 1e-3),
                    _cutoff_to_lens_z(span[1], args.lens_tilt_mrad * 1e-3),
                ],
                "profile_at_cutoffs": profile_cutoff_values(
                    span[0], span[1], args.lens_tilt_mrad * 1e-3
                ),
                "timing_seconds_raw": timings,
                "timing_seconds_median": median(timings),
                "peak_cuda_allocated_bytes_raw": peaks,
                "survivor_count": survivors,
                "trace_rmse_counts_vs_full_span": float(torch.sqrt(delta.square().mean()).cpu()),
                "trace_rmse_per_10000_source_particles_vs_full_span": float(
                    (torch.sqrt(delta.square().mean()) * (10_000 / args.particles)).cpu()
                ),
                "trace_relative_l2_vs_full_span": float(
                    (torch.linalg.vector_norm(delta)
                     / torch.linalg.vector_norm(reference).clamp_min(1e-12)).cpu()
                ),
                "trace_by_height_time_bin": traces.cpu().tolist(),
            }
        )
        print(
            f"field {span[0]:.2f}:{span[1]:.2f} m",
            f"median={median(timings):.4f}s",
            f"relative_trace_error={records[-1]['trace_relative_l2_vs_full_span']:.6g}",
            f"survivors={survivors}",
            flush=True,
        )

    result = {
        "schema_version": 1,
        "benchmark": "full-potential lens field cutoff comparison for synthetic laser traces",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "revision": git_info(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cuda_version": torch.version.cuda,
            "device": str(args.device),
            "device_name": (
                torch.cuda.get_device_name(args.device)
                if args.device.type == "cuda"
                else platform.processor()
            ),
        },
        "configuration": {
            "particles": args.particles,
            "chunk_size": args.chunk_size,
            "chunks": len(chunks),
            "seed": args.seed,
            "severity": args.severity,
            "dtype": args.dtype,
            "hard": args.hard,
            "integrator": args.integrator,
            "steps": args.steps,
            "warmups": args.warmups,
            "repeats": args.repeats,
            "lens_tilt_mrad": args.lens_tilt_mrad,
            "force_model": "full_potential",
            "field_evaluation_guard_m": FIELD_EVALUATION_GUARD_M,
            "field_evaluation_radius_m": fit.LENS_BORE_RADIUS_M + FIELD_EVALUATION_GUARD_M,
            "mechanical_bore": {
                "global_axis_z_bounds_m": [fit.LENS_START, fit.LENS_STOP],
                "radius_m": fit.LENS_BORE_RADIUS_M,
            },
            "transport_bore": {
                "z_bounds_m": [fit.TRANSPORT_BORE_START, fit.TRANSPORT_BORE_STOP],
                "radius_m": fit.TRANSPORT_BORE_RADIUS_M,
            },
            "profile_parameters": fit.PROFILE_PARAMETERS,
            "scan_heights_mm": list(SCAN_HEIGHTS_MM),
            "time_range_ms": list(TIME_RANGE_MS),
            "time_bins": TIME_BINS,
            "source_y_offset_mm": TRUE_Y_OFFSET_MM,
            "voltage_v": fit.TRUE_VOLTAGE_V,
            "collision_detection": args.collision_detection,
            "collision_substeps": args.collision_substeps,
        },
        "source_definition": "same seeded make_source from production_scale_laser_fit.py; same particles and offset for all cutoffs",
        "reference_span": [0.0, 1.0],
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
