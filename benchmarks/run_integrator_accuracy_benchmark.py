"""Benchmark differentiable COMSOL lens propagation and compare to fine RK4.

This runner records CPU/CUDA forward and forward+backward timings for the
current force dispatch, corrected fixed-step solvers, and historical forced-RK4 gravity baseline. A small seeded
subsample is also propagated at fine RK4 resolution to compare detector
states, flight times, hard survivors, collision records, detector histograms,
and voltage/gravity gradients.

Example (small smoke run)::

    python benchmarks/run_integrator_accuracy_benchmark.py --particles 128 \
        --reference-particles 32 --steps-per-m 16 --reference-steps-per-m 128 \
        --devices cpu --warmups 0 --repeats 1 --output /tmp/integrator-smoke.json

The million-particle option is intentionally opt-in. The runner uses the
production ``LensFrameSegment`` and ``TiltedBore`` geometry at every tilt.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import inspect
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


SEED = 20260927
Z_STOP = 1.0
APERTURE_Z = 0.10
LENS_START = 0.25
LENS_STOP = 0.75
LENS_MID = (LENS_START + LENS_STOP) / 2
DETECTOR_Z = 1.0
VOLTAGE_V = 30_000.0
BORE_RADIUS_M = 0.022225
FIELD_EVALUATION_BUFFER_M = 0.001
PROFILE_PARAMETERS = {
    "c1": -0.2772285477882198,
    "c2": 0.2772285477882198,
    "y0": 0.0,
    "dy": 1.0,
    "Q": 0.17549989486349324,
    "B": 199.16917527732758,
    "nu": 3.3589614392622846,
}


class _WrappedForce:
    """Delegate a force while deliberately disabling exact Gravity dispatch."""

    def __init__(self, inner: Any):
        self.inner = inner

    def acceleration(self, time: Any, state: Any):
        return self.inner.acceleration(time, state)


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], text=True, encoding="utf-8", stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _source(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    state = np.empty((n, 6), dtype=np.float64)
    state[:, :2] = rng.normal(scale=0.001, size=(n, 2))
    state[:, 2] = 0.0
    state[:, 3:5] = rng.normal(scale=0.5, size=(n, 2))
    state[:, 5] = rng.uniform(120.0, 180.0, size=n)
    return state


def _near_wall_source(n: int, seed: int, tilt: float) -> np.ndarray:
    """Seed rays that enter the bore and may reach its wall inside the lens."""
    rng = np.random.default_rng(seed ^ 0x4E415257)
    state = np.empty((n, 6), dtype=np.float64)
    # Start 1--4 mm inside the wall and mix inward/outward speeds. At the
    # mechanical entrance some rays are clear; others cross the wall later in
    # the lens. The early aperture is disabled for this diagnostic beamlet.
    radial_offset = -rng.uniform(0.001, 0.004, n)
    angle = rng.uniform(-np.pi, np.pi, n)
    radius = BORE_RADIUS_M + radial_offset
    state[:, 0] = radius * np.cos(angle)
    state[:, 1] = radius * np.sin(angle)
    state[:, 2] = 0.0
    radial_speed = rng.uniform(-0.2, 1.0, n)
    local_vx = radial_speed * np.cos(angle) + rng.normal(scale=0.05, size=n)
    local_vy = radial_speed * np.sin(angle) + rng.normal(scale=0.05, size=n)
    local_vz = rng.uniform(120.0, 180.0, size=n)
    state[:, 3] = local_vx
    state[:, 4] = local_vy
    state[:, 5] = local_vz
    if tilt:
        # Construct positions and velocities in the tilted lens frame, then
        # rotate them into the lab frame so the particles reach the bore wall.
        c, s = np.cos(tilt), np.sin(tilt)
        state[:, 1] = (radius * np.sin(angle) + s * (state[:, 2] - LENS_MID)) / c
        state[:, 4] = c * local_vy + s * local_vz
        state[:, 5] = -s * local_vy + c * local_vz
    return state


def _make_physics(torch: Any, backend: Any, device: str, dtype: Any,
                  force_model: str, integrator: str,
                  field_start: float, field_stop: float, tilt: float):
    """Build the packaged TlF COMSOL polynomial with explicit gravity."""
    from centrex_trajectories.lens_data import lens_coeffs_default
    from centrex_trajectories.particles import TlF

    selected_force_model = force_model
    middle = (LENS_START + LENS_STOP) / 2
    pivot_z = middle
    profile = backend.DoubleRichardsProfile(**PROFILE_PARAMETERS)
    cosine = float(np.cos(tilt))
    local_field_start = cosine * (field_start - middle)
    local_field_stop = cosine * (field_stop - middle)
    voltage = torch.tensor(VOLTAGE_V, dtype=dtype, device=device, requires_grad=True)
    force = backend.PolynomialElectrostaticLens(
        voltage,
        lens_coeffs_default,
        TlF().mass,
        tilt=tilt,
        pivot_z=pivot_z,
        potential_z=profile,
        potential_z_derivative=profile.derivative,
        potential_z_second_derivative=profile.second_derivative,
        force_model=selected_force_model,
    )
    gravity_y = torch.tensor(-9.81, dtype=dtype, device=device, requires_grad=True)
    gravity = backend.Gravity((0.0, gravity_y, 0.0))
    if not hasattr(backend, "TiltedBore") or not hasattr(backend, "LensFrameSegment"):
        raise RuntimeError("integrator benchmark requires TiltedBore and LensFrameSegment support")
    bore = backend.TiltedBore(
        0.0, 0.0, cosine * (LENS_START - middle), cosine * (LENS_STOP - middle),
        BORE_RADIUS_M, tilt=tilt, pivot_z=middle,
    )
    field_region = backend.TiltedBore(
        0.0, 0.0, local_field_start, local_field_stop,
        BORE_RADIUS_M + FIELD_EVALUATION_BUFFER_M, tilt=tilt, pivot_z=middle,
    )
    lens_component = backend.LensFrameSegment(force, field_region)

    if integrator == "forced_rk4":
        # Historical timing baseline: deliberately integrate gravity-only
        # intervals with the fixed RK4 tableau instead of exact propagation.
        gravity = _WrappedForce(gravity)
    # Keep Gravity bare for corrected runs. The propagator handles its
    # constant acceleration exactly outside active field intervals, matching
    # production; the selected tableau applies to the changing field force.
    forces = (gravity, lens_component)
    return {
        "forces": forces,
        "voltage": voltage,
        "gravity_y": gravity_y,
        "aperture": backend.CircularAperture(APERTURE_Z, 0.018),
        "bore": bore,
        "field_start": field_start,
        "field_stop": field_stop,
        "gravity_y_m_per_s2": -9.81,
        "profile_at_lens_center": float(profile(torch.zeros((), dtype=dtype, device=device)).detach().cpu()),
        "profile_at_cutoffs": {
            "start": {
                "value": float(profile(torch.tensor(local_field_start, dtype=dtype)).detach().cpu()),
                "first_derivative_per_m": float(profile.derivative(torch.tensor(local_field_start, dtype=dtype)).detach().cpu()),
                "second_derivative_per_m2": float(profile.second_derivative(torch.tensor(local_field_start, dtype=dtype)).detach().cpu()),
            },
            "stop": {
                "value": float(profile(torch.tensor(local_field_stop, dtype=dtype)).detach().cpu()),
                "first_derivative_per_m": float(profile.derivative(torch.tensor(local_field_stop, dtype=dtype)).detach().cpu()),
                "second_derivative_per_m2": float(profile.second_derivative(torch.tensor(local_field_stop, dtype=dtype)).detach().cpu()),
            },
        },
        "tilt_rad": tilt,
        "pivot_z_m": pivot_z,
        "field_evaluation_buffer_m": FIELD_EVALUATION_BUFFER_M,
    }


def _sync(torch: Any, device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def _solver_kwargs(propagator: Any, integrator: str) -> dict[str, Any]:
    """Pass fixed-step tableau selection when supported by the public API."""
    if integrator == "dispatch":
        return {}
    selected = "rk4" if integrator == "forced_rk4" else integrator
    parameters = inspect.signature(propagator).parameters
    if "integrator" not in parameters:
        raise RuntimeError(
            f"{selected} requested, but {propagator.__name__} has no integrator keyword"
        )
    return {"integrator": selected}


def _timing(torch: Any, device: str, call: Any, warmups: int, repeats: int) -> list[float]:
    for _ in range(warmups):
        call()
    _sync(torch, device)
    samples = []
    for _ in range(repeats):
        _sync(torch, device)
        start = time.perf_counter()
        result = call()
        _sync(torch, device)
        samples.append(time.perf_counter() - start)
        del result
    return samples


def _numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _digest(ids: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(ids).view(np.uint8)).hexdigest()


def _detector_data(result: Any, api: str) -> tuple[np.ndarray, np.ndarray]:
    if api == "hard":
        ids = _numpy(result.sampled_particle_ids[-1]).astype(np.int64)
        states = _numpy(result.sampled_states[-1])
    else:
        ids = _numpy(result.particle_ids).astype(np.int64)
        mask = _numpy(result.sampled_hard_survival[-1]).astype(bool)
        states = _numpy(result.sampled_states[-1])[mask]
        ids = ids[mask]
    return ids, states


def _histogram(states: np.ndarray, bins: int) -> np.ndarray:
    if not states.size:
        return np.zeros((bins, bins), dtype=np.int64)
    bounds = (-0.03, 0.03)
    return np.histogram2d(
        states[:, 0], states[:, 1], bins=bins, range=(bounds, bounds)
    )[0].astype(np.int64)


def _work_estimate(backend: Any, physics: dict[str, Any], integrator: str,
                   steps_per_m: float, api: str) -> dict[str, Any]:
    """Estimate force evaluations from scheduled intervals and tableau stages."""
    edges = {0.0, Z_STOP, APERTURE_Z, LENS_START, LENS_STOP, DETECTOR_Z}
    segment_bounds = []
    for component in physics["forces"]:
        if isinstance(component, backend.Segment):
            bounds = (float(component.start), float(component.stop))
        elif isinstance(component, backend.LensFrameSegment):
            low, high = component.lab_z_bounds()
            bounds = (float(low.detach().cpu()), float(high.detach().cpu()))
        else:
            continue
        segment_bounds.append(bounds)
        edges.update(value for value in bounds if 0.0 < value < Z_STOP)
    for volume in (physics["bore"],):
        if isinstance(volume, backend.TiltedBore):
            low, high = volume.lab_z_bounds()
            bounds = (float(low.detach().cpu()), float(high.detach().cpu()))
        else:
            bounds = (float(volume.start), float(volume.stop))
        edges.update(value for value in bounds if 0.0 < value < Z_STOP)
    edges.update((APERTURE_Z, LENS_START, LENS_STOP))
    knots = sorted(edges)
    target_step = 1.0 / steps_per_m
    scheduled_steps = 0
    estimated_nfev = 0
    stage_counts = {"rk4": 4, "forced_rk4": 4, "rk45": 7, "dop853": 13}
    solver_method = "rk4" if integrator in ("dispatch", "forced_rk4") else integrator
    for left, right in zip(knots[:-1], knots[1:]):
        if right <= left:
            continue
        count = max(1, int(np.ceil((right - left) / target_step - 1e-12)))
        scheduled_steps += count
        midpoint = (left + right) / 2
        lens_active = any(start <= midpoint < stop for start, stop in segment_bounds)
        volume_active = (
            float(physics["bore"].lab_z_bounds()[0].detach().cpu()) <= midpoint
            < float(physics["bore"].lab_z_bounds()[1].detach().cpu())
            if isinstance(physics["bore"], backend.TiltedBore)
            else float(physics["bore"].start) <= midpoint < float(physics["bore"].stop)
        )
        if integrator != "forced_rk4" and not lens_active:
            continue
        per_step = stage_counts[solver_method]
        if solver_method == "rk4" and volume_active and api in ("dense", "hard"):
            # RK4 event mode asks for an endpoint derivative for Hermite probes.
            per_step += 1
        estimated_nfev += count * per_step
    return {
        "nominal_scheduled_steps_upper_estimate": scheduled_steps,
        "solver_force_evaluations_per_step": stage_counts[solver_method],
        "estimated_force_evaluations": estimated_nfev,
        "notes": "estimate from z schedule and tableau stages; excludes early hard-pruning savings and endpoint event derivatives except RK4",
    }


def _accuracy(backend: Any, torch: Any, source_np: np.ndarray, device: str,
              dtype: Any, force_model: str, integrator: str,
              steps_per_m: float, reference_steps_per_m: float, bins: int,
              field_start: float, field_stop: float, tilt: float,
              source_mode: str) -> dict[str, Any]:
    """Compare a seeded subsample with a fine-step corrected fixed-step RK4 reference."""
    source = torch.as_tensor(source_np, dtype=dtype, device=device)
    z_save = (APERTURE_Z, LENS_START, LENS_STOP, DETECTOR_Z)

    def hard_run(steps_per_m: float, selected_integrator: str, collision_detection: str = "events"):
        model = _make_physics(torch, backend, device, dtype, force_model, selected_integrator,
                              field_start, field_stop, tilt)
        configured_apertures = () if source_mode == "near_wall" else (model["aperture"],)
        kwargs = _solver_kwargs(backend.propagate_z_hard, selected_integrator)
        return backend.propagate_z_hard(
            source, Z_STOP, steps_per_m=steps_per_m, forces=model["forces"],
            backend="torch",
            apertures=configured_apertures, volumes=(model["bore"],), z_save=z_save,
            collision_detection=collision_detection,
            **kwargs,
        )

    with torch.no_grad():
        coarse = hard_run(steps_per_m, integrator)
        reference = hard_run(reference_steps_per_m, "rk4")

    coarse_ids = _numpy(coarse.particle_ids).astype(np.int64)
    reference_ids = _numpy(reference.particle_ids).astype(np.int64)
    coarse_state = _numpy(coarse.final_state)
    reference_state = _numpy(reference.final_state)
    coarse_time = _numpy(coarse.final_time)
    reference_time = _numpy(reference.final_time)
    common_ids = np.intersect1d(coarse_ids, reference_ids, assume_unique=False)
    coarse_order = np.argsort(coarse_ids)
    reference_order = np.argsort(reference_ids)
    coarse_lookup = {int(value): idx for idx, value in enumerate(coarse_ids[coarse_order])}
    reference_lookup = {int(value): idx for idx, value in enumerate(reference_ids[reference_order])}
    ci = np.asarray([coarse_order[coarse_lookup[int(v)]] for v in common_ids], dtype=int)
    ri = np.asarray([reference_order[reference_lookup[int(v)]] for v in common_ids], dtype=int)

    coarse_hit = _numpy(coarse.rejection_state)
    reference_hit = _numpy(reference.rejection_state)
    coarse_kind = _numpy(coarse.rejection_kind)
    reference_kind = _numpy(reference.rejection_kind)
    coarse_hit_mask = _numpy(coarse.rejection_kind) != 0
    reference_hit_mask = _numpy(reference.rejection_kind) != 0
    same_hit = coarse_hit_mask & reference_hit_mask & (coarse_kind == reference_kind)
    coarse_source_ids = _numpy(coarse.source_particle_ids).astype(np.int64)
    reference_source_ids = _numpy(reference.source_particle_ids).astype(np.int64)
    coarse_hit_ids = coarse_source_ids[coarse_hit_mask]
    reference_hit_ids = reference_source_ids[reference_hit_mask]
    coarse_hit_kind_by_id = dict(zip(coarse_source_ids[coarse_hit_mask], coarse_kind[coarse_hit_mask]))
    reference_hit_kind_by_id = dict(zip(reference_source_ids[reference_hit_mask], reference_kind[reference_hit_mask]))
    common_hit_ids = sorted(set(coarse_hit_kind_by_id) & set(reference_hit_kind_by_id))
    same_kind_hit_ids = [
        int(pid) for pid in common_hit_ids
        if coarse_hit_kind_by_id[pid] == reference_hit_kind_by_id[pid]
    ]
    coarse_hit_time = _numpy(coarse.rejection_time)[same_hit]
    reference_hit_time = _numpy(reference.rejection_time)[same_hit]
    coarse_hit_state = coarse_hit[same_hit]
    reference_hit_state = reference_hit[same_hit]

    coarse_trace_ids, coarse_trace = _detector_data(coarse, "hard")
    reference_trace_ids, reference_trace = _detector_data(reference, "hard")
    coarse_hist, reference_hist = _histogram(coarse_trace, bins), _histogram(reference_trace, bins)
    trace_denominator = max(1, int(reference_hist.sum()))

    # Compare autograd against a much finer corrected RK4 graph on the same source.
    def gradient_run(steps_per_m: float, selected_integrator: str):
        model = _make_physics(torch, backend, device, dtype, force_model, selected_integrator,
                              field_start, field_stop, tilt)
        kwargs = _solver_kwargs(backend.propagate_z, selected_integrator)
        dense = backend.propagate_z(
            source, Z_STOP, steps_per_m=steps_per_m, forces=model["forces"],
            apertures=() if source_mode == "near_wall" else (model["aperture"],),
            volumes=(model["bore"],), z_save=z_save,
            **kwargs,
        )
        # Smooth throughput at the detector includes differentiable aperture
        # and finite-bore margins while the detector y moment tracks focusing.
        objective = (dense.smooth_survival * dense.final_state[:, 1]).mean()
        grad_voltage, grad_gravity = torch.autograd.grad(
            objective, (model["voltage"], model["gravity_y"]), allow_unused=False
        )
        return float(objective.detach().cpu()), float(grad_voltage.detach().cpu()), float(grad_gravity.detach().cpu())

    coarse_objective, coarse_dv, coarse_dg = gradient_run(steps_per_m, integrator)
    ref_objective, ref_dv, ref_dg = gradient_run(reference_steps_per_m, "rk4")
    nodes_result = hard_run(steps_per_m, integrator, "nodes") if source_mode == "near_wall" else None
    nodes_ids = _numpy(nodes_result.particle_ids).astype(np.int64) if nodes_result is not None else None
    return {
        "particles": int(source_np.shape[0]),
        "source_mode": source_mode,
        "aperture_enabled": source_mode != "near_wall",
        "coarse_steps_per_m": steps_per_m,
        "reference_steps_per_m": reference_steps_per_m,
        "reference_integrator": "fixed-step RK4 for lens force; exact gravity outside fields",
        "coarse_integration_report": coarse.integration_report.to_dict(),
        "reference_integration_report": reference.integration_report.to_dict(),
        "nodes_integration_report": (
            nodes_result.integration_report.to_dict() if nodes_result is not None else None
        ),
        "gravity_y_m_per_s2": -9.81,
        "field_span_m": [field_start, field_stop],
        "tilt_rad": tilt,
        "survival": {
            "coarse_count": int(coarse_ids.size),
            "reference_count": int(reference_ids.size),
            "same_survivor_ids": bool(np.array_equal(np.sort(coarse_ids), np.sort(reference_ids))),
            "coarse_ids_sha256": _digest(coarse_ids),
            "reference_ids_sha256": _digest(reference_ids),
            "nodes_count": int(nodes_ids.size) if nodes_ids is not None else None,
            "events_vs_nodes_same_ids": (
                bool(np.array_equal(np.sort(coarse_ids), np.sort(nodes_ids)))
                if nodes_ids is not None else None
            ),
            "node_mode_semantics": (
                "checks integration nodes and configured z boundaries; may miss between-node bore excursions"
                if nodes_ids is not None else None
            ),
        },
        "survivor_state_error": {
            "compared_common_ids": int(common_ids.size),
            "max_position_abs_m": float(np.max(np.abs(coarse_state[ci, :3] - reference_state[ri, :3]), initial=0.0)),
            "max_velocity_abs_m_per_s": float(np.max(np.abs(coarse_state[ci, 3:] - reference_state[ri, 3:]), initial=0.0)),
            "max_flight_time_abs_s": float(np.max(np.abs(coarse_time[ci] - reference_time[ri]), initial=0.0)),
        },
    "collision_records": {
            "coarse_hit_count": int(coarse_hit_ids.size),
            "reference_hit_count": int(reference_hit_ids.size),
            "same_hit_ids_and_kinds": len(same_kind_hit_ids) == len(common_hit_ids) and np.array_equal(
                np.sort(coarse_hit_ids), np.sort(reference_hit_ids)
            ),
            "common_hit_ids": len(common_hit_ids),
            "compared_same_kind_hits": int(same_hit.sum()),
            "max_hit_state_position_abs_m": float(np.max(np.abs(coarse_hit_state[:, :3] - reference_hit_state[:, :3]), initial=0.0)),
            "max_hit_state_velocity_abs_m_per_s": float(np.max(np.abs(coarse_hit_state[:, 3:] - reference_hit_state[:, 3:]), initial=0.0)),
            "max_hit_time_abs_s": float(np.max(np.abs(coarse_hit_time - reference_hit_time), initial=0.0)),
        },
        "detector_trace": {
            "coarse_ids_sha256": _digest(coarse_trace_ids),
            "reference_ids_sha256": _digest(reference_trace_ids),
            "same_ids": bool(np.array_equal(np.sort(coarse_trace_ids), np.sort(reference_trace_ids))),
            "histogram_bins_xy": bins,
            "normalized_l1_histogram_error": float(np.abs(coarse_hist - reference_hist).sum() / trace_denominator),
            "coarse_histogram": coarse_hist.tolist(),
            "reference_histogram": reference_hist.tolist(),
        },
        "gradient": {
            "objective": "mean(smooth_survival * detector_y)",
            "coarse_objective": coarse_objective,
            "reference_objective": ref_objective,
            "coarse_voltage_gradient_per_V": coarse_dv,
            "reference_voltage_gradient_per_V": ref_dv,
            "coarse_gravity_y_gradient": coarse_dg,
            "reference_gravity_y_gradient": ref_dg,
            "voltage_gradient_abs_error": abs(coarse_dv - ref_dv),
            "gravity_gradient_abs_error": abs(coarse_dg - ref_dg),
        },
    }


def _case(backend: Any, torch: Any, n: int, device: str, force_model: str,
          integrator: str, api: str, steps_per_m: float, warmups: int, repeats: int,
          source_np: np.ndarray, field_start: float, field_stop: float,
          tilt: float, chunk_size: int) -> dict[str, Any]:
    dtype = torch.float64
    state = torch.as_tensor(source_np, dtype=dtype, device=device)
    particle_ids = torch.arange(n, dtype=torch.int64, device=device)
    physics = _make_physics(torch, backend, device, dtype, force_model, integrator,
                            field_start, field_stop, tilt)
    work_estimate = _work_estimate(backend, physics, integrator, steps_per_m, api)
    fn = backend.propagate_z if api == "dense" else backend.propagate_z_hard
    kwargs = dict(
        steps_per_m=steps_per_m,
        forces=physics["forces"],
        apertures=(physics["aperture"],),
        volumes=(physics["bore"],),
        z_save=(APERTURE_Z, LENS_START, LENS_STOP, DETECTOR_Z),
    )
    kwargs.update(_solver_kwargs(fn, integrator))

    def forward():
        with torch.no_grad():
            for start in range(0, n, chunk_size):
                result = fn(
                    state[start : start + chunk_size], Z_STOP,
                    particle_ids=particle_ids[start : start + chunk_size], **kwargs,
                )
                del result

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    forward_times = _timing(torch, device, forward, warmups, repeats)
    peak_cuda_bytes = int(torch.cuda.max_memory_allocated(device)) if device.startswith("cuda") else None
    with torch.no_grad():
        survivor_count = 0
        integration_report = None
        for start in range(0, n, chunk_size):
            result = fn(
                state[start : start + chunk_size], Z_STOP,
                particle_ids=particle_ids[start : start + chunk_size], **kwargs,
            )
            if integration_report is None:
                integration_report = result.integration_report.to_dict()
            if hasattr(result, "hard_survival"):
                survivor_count += int(result.hard_survival.sum().item())
            else:
                survivor_count += int(result.final_state.shape[0])
            del result

    backward_times = []
    final_voltage_gradient = None
    final_gravity_gradient = None
    def backward_call():
        physics["voltage"].grad = None
        physics["gravity_y"].grad = None
        for start in range(0, n, chunk_size):
            result = fn(
                state[start : start + chunk_size], Z_STOP,
                particle_ids=particle_ids[start : start + chunk_size], **kwargs,
            )
            if result.final_state.shape[0]:
                # Fixed input-N denominator makes chunk gradients add to the
                # same objective as an unchunked sum over surviving y values.
                objective = result.final_state[:, 1].sum() / n
            else:
                objective = (physics["voltage"] * 0 + physics["gravity_y"] * 0) / n
            objective.backward()
            del result, objective

    for _ in range(warmups):
        backward_call()
    _sync(torch, device)
    for _ in range(repeats):
        _sync(torch, device)
        started = time.perf_counter()
        backward_call()
        _sync(torch, device)
        backward_times.append(time.perf_counter() - started)
        final_voltage_gradient = float(physics["voltage"].grad.detach().cpu())
        final_gravity_gradient = float(physics["gravity_y"].grad.detach().cpu())
    return {
        "particles": n,
        "chunk_size": chunk_size,
        "chunks": int((n + chunk_size - 1) // chunk_size),
        "survivor_count_unmeasured": survivor_count,
        "performance_backward_objective": "sum(surviving final_y) / input particle count",
        "device": device,
        "dtype": "float64",
        "force_model": force_model,
        "force_model_interpretation": (
            "historical legacy fast force" if force_model == "fast"
            else "full potential force with axial first and second derivatives"
        ),
        "field_span_m": [field_start, field_stop],
        "tilt_rad": tilt,
        "profile_at_cutoffs": physics["profile_at_cutoffs"],
        "profile_at_lens_center": physics["profile_at_lens_center"],
        "gravity_y_m_per_s2": physics["gravity_y_m_per_s2"],
        "integrator": integrator,
        "integrator_interpretation": {
            "dispatch": "exact constant acceleration where eligible; default RK4 for changing forces",
            "rk4": "fixed-step RK4 for changing force; exact constant-acceleration propagation outside fields",
            "forced_rk4": "historical forced fixed-step RK4 including gravity-only intervals",
            "rk45": "fixed-step Dormand-Prince 5(4) tableau",
            "dop853": "fixed-step DOP853 tableau",
        }[integrator],
        "api": api,
        "steps_per_m": steps_per_m,
        "integration_report": integration_report,
        "solver_work_estimate": work_estimate,
        "forward_seconds": forward_times,
        "forward_median_seconds": median(forward_times),
        "forward_backward_seconds": backward_times,
        "forward_backward_median_seconds": median(backward_times),
        "voltage_gradient_last": final_voltage_gradient,
        "gravity_y_gradient_last": final_gravity_gradient,
        "peak_cuda_allocated_bytes": peak_cuda_bytes,
    }


def _adaptive_driver_case(
    backend: Any,
    torch: Any,
    source_np: np.ndarray,
    device: str,
    force_model: str,
    method: str,
    field_start: float,
    field_stop: float,
    tilt: float,
    warmups: int,
    repeats: int,
    reference_steps_per_m: float,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    """Benchmark the standalone adaptive field integrator without collisions."""
    from centrex_trajectories.adaptive_integrators import integrate_adaptive_z

    dtype = torch.float64
    source = torch.as_tensor(source_np, dtype=dtype, device=device)
    initial_state = torch.cat((source, source.new_zeros((source.shape[0], 1))), dim=1)

    def make_callback(model: dict[str, Any]):
        def acceleration(time: Any, state: Any):
            total = torch.zeros_like(state[:, 3:6])
            for component in model["forces"]:
                if isinstance(component, backend.Segment):
                    value = component.force.acceleration(time, state)
                    active = (state[:, 2] >= component.start) & (state[:, 2] < component.stop)
                    value = torch.where(active[:, None], value, torch.zeros_like(value))
                else:
                    # LensFrameSegment performs its own local-axis activation.
                    value = component.acceleration(time, state)
                total = total + value
            return total
        return acceleration

    def run_forward():
        model = _make_physics(
            torch, backend, device, dtype, force_model, method,
            field_start, field_stop, tilt,
        )
        return integrate_adaptive_z(
            make_callback(model), initial_state, Z_STOP, method=method,
            rtol=rtol, atol=atol,
        )

    forward_seconds = _timing(torch, device, run_forward, warmups, repeats)
    model = _make_physics(
        torch, backend, device, dtype, force_model, method,
        field_start, field_stop, tilt,
    )
    adaptive = integrate_adaptive_z(
        make_callback(model), initial_state, Z_STOP, method=method,
        rtol=rtol, atol=atol,
    )

    backward_seconds = []
    last_voltage_gradient = last_gravity_gradient = None
    for _ in range(warmups):
        model = _make_physics(
            torch, backend, device, dtype, force_model, method,
            field_start, field_stop, tilt,
        )
        adaptive_warm = integrate_adaptive_z(
            make_callback(model), initial_state, Z_STOP, method=method,
            rtol=rtol, atol=atol,
        )
        torch.autograd.grad(adaptive_warm.final_state[:, 1].mean(),
                            (model["voltage"], model["gravity_y"]))
        del adaptive_warm
    _sync(torch, device)
    for _ in range(repeats):
        model = _make_physics(
            torch, backend, device, dtype, force_model, method,
            field_start, field_stop, tilt,
        )
        _sync(torch, device)
        started = time.perf_counter()
        adaptive_graph = integrate_adaptive_z(
            make_callback(model), initial_state, Z_STOP, method=method,
            rtol=rtol, atol=atol,
        )
        objective = adaptive_graph.final_state[:, 1].mean()
        grad_voltage, grad_gravity = torch.autograd.grad(
            objective, (model["voltage"], model["gravity_y"])
        )
        _sync(torch, device)
        backward_seconds.append(time.perf_counter() - started)
        last_voltage_gradient = float(grad_voltage.detach().cpu())
        last_gravity_gradient = float(grad_gravity.detach().cpu())
        del adaptive_graph, objective

    reference_model = _make_physics(
        torch, backend, device, dtype, force_model, "rk4",
        field_start, field_stop, tilt,
    )
    with torch.no_grad():
        reference = backend.propagate_z(
            source, Z_STOP, steps_per_m=reference_steps_per_m, integrator="rk4",
            forces=reference_model["forces"], z_save=(DETECTOR_Z,),
        )
    adaptive_state = adaptive.final_state.detach()
    reference_state = reference.final_state.detach()
    position_error = (adaptive_state[:, :3] - reference_state[:, :3]).abs()
    velocity_error = (adaptive_state[:, 3:6] - reference_state[:, 3:6]).abs()
    time_error = (adaptive_state[:, 6] - reference.final_time).abs()
    return {
        "scope": "standalone adaptive field integration; no collision or pruning integration",
        "device": device,
        "particles": int(source.shape[0]),
        "force_model": force_model,
        "method": method,
        "method_interpretation": "adaptive embedded RK45/DOP853 driver",
        "field_span_m": [field_start, field_stop],
        "tilt_rad": tilt,
        "rtol": rtol,
        "atol": atol,
        "forward_seconds": forward_seconds,
        "forward_median_seconds": median(forward_seconds),
        "forward_backward_seconds": backward_seconds,
        "forward_backward_median_seconds": median(backward_seconds),
        "accepted_steps": adaptive.accepted_steps,
        "rejected_steps": adaptive.rejected_steps,
        "force_evaluations": adaptive.force_evaluations,
        "reference": "fixed-step RK4 for lens force; exact gravity, no collision geometry",
        "reference_steps_per_m": reference_steps_per_m,
        "reference_integration_report": reference.integration_report.to_dict(),
        "max_position_abs_error_m": float(position_error.max().cpu()),
        "max_velocity_abs_error_m_per_s": float(velocity_error.max().cpu()),
        "max_flight_time_abs_error_s": float(time_error.max().cpu()),
        "voltage_gradient_last": last_voltage_gradient,
        "gravity_y_gradient_last": last_gravity_gradient,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, nargs="+", default=(10_000,))
    parser.add_argument("--devices", nargs="+", choices=("cpu", "cuda"), default=("cpu", "cuda"))
    parser.add_argument("--force-models", nargs="+", choices=("fast", "full_potential"), default=("fast",))
    parser.add_argument("--integrators", nargs="+", choices=("dispatch", "rk4", "forced_rk4", "rk45", "dop853"), default=("dispatch", "rk4", "rk45", "dop853"))
    parser.add_argument("--apis", nargs="+", choices=("dense", "hard"), default=("dense", "hard"))
    parser.add_argument("--steps-per-m", type=float, default=128)
    parser.add_argument("--steps-per-m-sweep", type=float, nargs="+", default=None,
                        help="run matched-cost accuracy points at each fixed-step count, e.g. 8 16 32 64")
    parser.add_argument("--reference-steps-per-m", type=float, default=1024)
    parser.add_argument("--reference-particles", type=int, default=128)
    parser.add_argument("--chunk-size", type=int, default=8192,
                        help="particle chunk size for full-size timings; reference accuracy stays a small batch")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--histogram-bins", type=int, default=24)
    parser.add_argument("--adaptive-rtol", type=float, default=1e-7)
    parser.add_argument("--adaptive-atol", type=float, default=1e-9)
    parser.add_argument("--adaptive-driver", action=argparse.BooleanOptionalAction, default=True,
                        help="also benchmark standalone adaptive integration without collisions")
    parser.add_argument("--match-position-tol", type=float, default=5e-6)
    parser.add_argument("--match-velocity-tol", type=float, default=5e-3)
    parser.add_argument("--match-time-tol", type=float, default=1e-8)
    parser.add_argument("--match-trace-l1-tol", type=float, default=0.1)
    parser.add_argument("--field-start", type=float, default=None,
                        help="active force interval start in metres (default: 0.25)")
    parser.add_argument("--field-stop", type=float, default=None,
                        help="active force interval stop in metres (default: 0.75)")
    parser.add_argument("--field-spans", nargs="+", default=None,
                        help="sweep active force spans written as START:STOP, e.g. 0:1 0.05:0.95 0.1:0.9 0.15:0.85")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/integrator-accuracy.json"))
    parser.add_argument("--tilt", type=float, default=0.0,
                        help="lens and mechanical-bore tilt in radians")
    args = parser.parse_args()
    if any(n < 1 for n in args.particles) or args.reference_particles < 1 or args.chunk_size < 1:
        parser.error("particle counts must be positive")
    step_values = args.steps_per_m_sweep or [args.steps_per_m]
    if any(value <= 0 for value in step_values) or args.reference_steps_per_m < max(step_values):
        parser.error("steps-per-m values must be positive and reference-steps-per-m must be >= every candidate")
    if args.adaptive_rtol <= 0 or args.adaptive_atol <= 0:
        parser.error("adaptive tolerances must be positive")
    if min(args.match_position_tol, args.match_velocity_tol, args.match_time_tol,
           args.match_trace_l1_tol) < 0:
        parser.error("accuracy match tolerances must be nonnegative")
    if args.warmups < 0 or args.repeats < 1 or args.histogram_bins < 2:
        parser.error("warmups must be nonnegative; repeats and histogram-bins must be valid")
    if args.field_spans is not None and (args.field_start is not None or args.field_stop is not None):
        parser.error("use either --field-spans or --field-start/--field-stop")
    field_spans = []
    if args.field_spans is not None:
        try:
            field_spans = [tuple(float(v) for v in span.split(":")) for span in args.field_spans]
            if any(len(span) != 2 for span in field_spans):
                raise ValueError("expected START:STOP")
        except ValueError as exc:
            parser.error(f"invalid --field-spans value: {exc}")
    else:
        field_spans = [(LENS_START if args.field_start is None else args.field_start,
                        LENS_STOP if args.field_stop is None else args.field_stop)]
    if any(start < 0 or stop > Z_STOP or stop <= start for start, stop in field_spans):
        parser.error(f"field spans must satisfy 0 <= start < stop <= {Z_STOP}")

    import torch
    from centrex_trajectories import differentiable as backend

    if args.tilt != 0.0 and (
        not hasattr(backend, "TiltedBore") or not hasattr(backend, "LensFrameSegment")
    ):
        parser.error("nonzero tilt requires TiltedBore and LensFrameSegment support")

    unavailable_cuda = "cuda" in args.devices and not torch.cuda.is_available()
    result: dict[str, Any] = {
        "schema_version": 1,
        "benchmark": "COMSOL polynomial lens integrator accuracy and performance",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "revision": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        },
        "settings": {
            "seed": args.seed,
            "particles": list(args.particles),
            "reference_particles": args.reference_particles,
            "chunk_size": args.chunk_size,
            "devices_requested": args.devices,
            "force_models": args.force_models,
            "integrators": args.integrators,
            "integrator_modes": {
                "dispatch": "exact constant acceleration where eligible; default RK4 for changing forces",
                "rk4": "fixed-step RK4 for changing force; exact constant-acceleration propagation outside fields",
                "forced_rk4": "historical forced fixed-step RK4 including gravity-only intervals",
                "rk45": "fixed-step Dormand-Prince 5(4) tableau",
                "dop853": "fixed-step DOP853 tableau",
            },
            "apis": args.apis,
            "steps_per_m": args.steps_per_m,
            "steps_per_m_sweep": step_values,
            "reference_steps_per_m": args.reference_steps_per_m,
            "warmups": args.warmups,
            "repeats": args.repeats,
            "histogram_bins": args.histogram_bins,
            "tilt_rad": args.tilt,
            "gravity_y_m_per_s2": -9.81,
            "mechanical_bore_radius_m": BORE_RADIUS_M,
            "field_evaluation_guard_radius_m": BORE_RADIUS_M + FIELD_EVALUATION_BUFFER_M,
            "field_spans_m": [list(span) for span in field_spans],
            "adaptive_driver_enabled": args.adaptive_driver,
            "adaptive_rtol": args.adaptive_rtol,
            "adaptive_atol": args.adaptive_atol,
            "match_tolerances": {
                "position_m": args.match_position_tol,
                "velocity_m_per_s": args.match_velocity_tol,
                "flight_time_s": args.match_time_tol,
                "detector_trace_normalized_l1": args.match_trace_l1_tol,
            },
        },
        "force_model_interpretations": {
            "fast": "historical legacy fast force",
            "full_potential": "full potential force with axial first and second derivatives",
        },
        "skipped": ([{"device": "cuda", "reason": "CUDA requested but unavailable"}] if unavailable_cuda else []),
        "runs": [],
        "accuracy": [],
            "adaptive_driver_runs": [],
        "steps_per_m_sweep_analysis": [],
    }
    dtype = torch.float64
    devices = [device for device in args.devices if device != "cuda" or torch.cuda.is_available()]
    for force_model in args.force_models:
        for integrator in args.integrators:
            for n in args.particles:
                source_np = _source(n, args.seed)
                accuracy_np = source_np[: min(n, args.reference_particles)].copy()
                for field_start, field_stop in field_spans:
                    for device in devices:
                        try:
                            for fixed_steps in step_values:
                                for api in args.apis:
                                    record = _case(
                                        backend, torch, n, device, force_model, integrator, api,
                                        fixed_steps, args.warmups, args.repeats, source_np,
                                        field_start, field_stop, args.tilt,
                                        args.chunk_size,
                                    )
                                    result["runs"].append(record)
                                    print(force_model, integrator, fixed_steps, n, device, api,
                                          f"forward={record['forward_median_seconds']:.3f}s",
                                          f"forward+backward={record['forward_backward_median_seconds']:.3f}s",
                                          flush=True)
                                for source_mode, accuracy_source in (
                                    ("nominal", accuracy_np),
                                    ("near_wall", _near_wall_source(
                                        min(n, args.reference_particles), args.seed, args.tilt
                                    )),
                                ):
                                    result["accuracy"].append({
                                        "device": device,
                                        "force_model": force_model,
                                        "integrator": integrator,
                                        "fixed_steps": fixed_steps,
                                        "field_span_m": [field_start, field_stop],
                                        "tilt_rad": args.tilt,
                                        "timing_particles": n,
                                        "comparison": _accuracy(
                                            backend, torch, accuracy_source, device, dtype,
                                            force_model, integrator, fixed_steps,
                                            args.reference_steps_per_m, args.histogram_bins,
                                            field_start, field_stop, args.tilt, source_mode,
                                        ),
                                    })
                            if args.adaptive_driver:
                                for adaptive_method in ("rk45", "dop853"):
                                    result["adaptive_driver_runs"].append(
                                        _adaptive_driver_case(
                                            backend, torch, accuracy_np, device,
                                            force_model, adaptive_method, field_start,
                                            field_stop, args.tilt, args.warmups, args.repeats,
                                            args.reference_steps_per_m, args.adaptive_rtol,
                                            args.adaptive_atol,
                                        )
                                    )
                        except Exception as exc:
                            if device.startswith("cuda") and torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            result["skipped"].append({
                                "particles": n,
                                "device": device,
                                "force_model": force_model,
                                "integrator": integrator,
                                "field_span_m": [field_start, field_stop],
                                "reason": f"{type(exc).__name__}: {exc}",
                            })
    run_lookup = {
        (row["force_model"], row["integrator"], row["particles"], row["device"],
         tuple(row["field_span_m"]), row["tilt_rad"], row["steps_per_m"], row["api"]): row
        for row in result["runs"]
    }
    sweep_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for item in result["accuracy"]:
        comparison = item["comparison"]
        key = (
            item["force_model"], item["integrator"], item["device"],
            tuple(item["field_span_m"]), item["tilt_rad"],
            comparison["source_mode"], comparison["particles"], item["timing_particles"],
        )
        sweep_groups.setdefault(key, []).append(item)
    for key, candidates in sweep_groups.items():
        force_model, integrator, device, field_span, tilt, source_mode, reference_count, timing_particles = key
        judged = []
        for item in candidates:
            cmp = item["comparison"]
            survivor_ok = cmp["survival"]["same_survivor_ids"]
            position_error = cmp["survivor_state_error"]["max_position_abs_m"]
            velocity_error = cmp["survivor_state_error"]["max_velocity_abs_m_per_s"]
            time_error = cmp["survivor_state_error"]["max_flight_time_abs_s"]
            trace_error = cmp["detector_trace"]["normalized_l1_histogram_error"]
            hit_ok = cmp["collision_records"]["same_hit_ids_and_kinds"]
            acceptable = (
                survivor_ok and hit_ok
                and position_error <= args.match_position_tol
                and velocity_error <= args.match_velocity_tol
                and time_error <= args.match_time_tol
                and trace_error <= args.match_trace_l1_tol
            )
            timing = run_lookup.get((force_model, integrator, timing_particles, device,
                                     field_span, tilt, cmp["coarse_steps_per_m"], "hard"))
            judged.append({
                "steps_per_m": cmp["coarse_steps_per_m"],
                "acceptable": acceptable,
                "forward_median_seconds": timing["forward_median_seconds"] if timing else None,
                "estimated_force_evaluations": (
                    timing["solver_work_estimate"]["estimated_force_evaluations"] if timing else None
                ),
                "position_error_m": position_error,
                "velocity_error_m_per_s": velocity_error,
                "time_error_s": time_error,
                "detector_trace_l1_error": trace_error,
                "survivor_ids_match": survivor_ok,
                "hit_ids_and_kinds_match": hit_ok,
            })
        matching = [item for item in judged if item["acceptable"] and item["forward_median_seconds"] is not None]
        best = min(matching, key=lambda item: item["forward_median_seconds"]) if matching else None
        result["steps_per_m_sweep_analysis"].append({
            "force_model": force_model,
            "integrator": integrator,
            "device": device,
            "field_span_m": list(field_span),
            "tilt_rad": tilt,
            "source_mode": source_mode,
            "accuracy_particles": reference_count,
            "timing_particles": timing_particles,
            "matching_candidate_with_lowest_forward_time": best,
            "all_step_points": judged,
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
