"""Locate and refine rare collision-ID differences in a near-wall source.

This diagnostic reproduces selected full-batch candidate settings to recover
particle IDs from their collision digests, then follows only differing source
rows at finer resolutions. It is intended for targeted accuracy checks, not
throughput timing.

Example::

    python benchmarks/run_collision_dispute_diagnostic.py \
      --output benchmarks/results/collision-dispute-100k-cpu.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.run_collision_location_convergence import _hit_rich_source
from benchmarks.run_hard_throughput_sweep import _hardware
from benchmarks.run_integrator_accuracy_benchmark import (
    BORE_RADIUS_M,
    LENS_MID,
    SEED,
    _make_physics,
    _numpy,
)


DEFAULT_CANDIDATES = (
    ("rk4", 128),
    ("dop853", 64),
    ("dop853", 128),
    ("rk4", 256),
)
DEFAULT_REFERENCES = (("rk4", 512), ("rk4", 1024), ("rk4", 2048),
                      ("rk4", 4096), ("dop853", 256), ("dop853", 512))
DEFAULT_ANCHOR = ("rk4", 256)


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], text=True, encoding="utf-8", stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _digest_pairs(ids: list[int], kinds: list[int]) -> str:
    values = (
        np.column_stack((ids, kinds)).astype(np.int64, copy=False)
        if ids else np.empty((0, 2), dtype=np.int64)
    )
    if values.size:
        values = values[np.lexsort((values[:, 1], values[:, 0]))]
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def _contact_detail(state: np.ndarray, tilt: float) -> dict[str, Any]:
    c, s = np.cos(tilt), np.sin(tilt)
    y_lens = c * state[1] - s * (state[2] - LENS_MID)
    z_lens = s * state[1] + c * (state[2] - LENS_MID)
    radius = float(np.hypot(state[0], y_lens))
    return {
        "state_xyz_vxyz": state.tolist(),
        "lens_frame_z_m": float(z_lens),
        "radius_m": radius,
        "signed_wall_margin_m": radius - BORE_RADIUS_M,
    }


def _run_batch_case(torch: Any, backend: Any, source: np.ndarray, *, device: str,
                    integrator: str, steps_per_m: float, chunk_size: int,
                    tilt: float) -> tuple[dict[str, Any], dict[int, int]]:
    physics = _make_physics(
        torch, backend, device, torch.float64, "full_potential", integrator,
        0.05, 0.95, tilt,
    )
    # Retain only the compact ID -> rejection-kind mapping for all particles.
    # Full event state vectors are recovered in single-particle refinement for
    # disputed IDs, which keeps the 1m batch result manageable.
    collision_kinds: dict[int, int] = {}
    integration_report = None
    for start in range(0, len(source), chunk_size):
        stop = min(start + chunk_size, len(source))
        state = torch.as_tensor(source[start:stop], dtype=torch.float64, device=device)
        particle_ids = torch.arange(start, stop, dtype=torch.int64, device=device)
        with torch.no_grad():
            result = backend.propagate_z_hard(
                state,
                1.0,
                backend="torch",
                particle_ids=particle_ids,
                steps_per_m=steps_per_m,
                forces=physics["forces"],
                apertures=(),
                volumes=(physics["bore"],),
                z_save=(0.25, 0.75, 1.0),
                integrator=integrator,
                collision_detection="events",
                collision_substeps=8,
            )
        if integration_report is None:
            integration_report = result.integration_report.to_dict()
        ids = _numpy(result.source_particle_ids).astype(np.int64)
        kinds = _numpy(result.rejection_kind).astype(np.int64)
        for row in np.flatnonzero(kinds != 0):
            pid = int(ids[row])
            collision_kinds[pid] = int(kinds[row])
        del result, state, particle_ids
    sorted_ids = sorted(collision_kinds)
    sorted_kinds = [collision_kinds[pid] for pid in sorted_ids]
    return ({
        "integrator": integrator,
        "steps_per_m": steps_per_m,
        "integration_report": integration_report,
        "collision_count": len(collision_kinds),
        "collision_ids_and_kinds_sha256": _digest_pairs(sorted_ids, sorted_kinds),
    }, collision_kinds)


def _run_single(torch: Any, backend: Any, initial: np.ndarray, *, device: str,
                integrator: str, steps_per_m: float, tilt: float,
                particle_id: int) -> dict[str, Any]:
    physics = _make_physics(
        torch, backend, device, torch.float64, "full_potential", integrator,
        0.05, 0.95, tilt,
    )
    state = torch.as_tensor(initial[None, :], dtype=torch.float64, device=device)
    ids = torch.tensor([particle_id], dtype=torch.int64, device=device)
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.no_grad():
        result = backend.propagate_z_hard(
            state,
            1.0,
            backend="torch",
            particle_ids=ids,
            steps_per_m=steps_per_m,
            forces=physics["forces"],
            apertures=(),
            volumes=(physics["bore"],),
            z_save=(0.25, 0.75, 1.0),
            integrator=integrator,
            collision_detection="events",
            collision_substeps=8,
        )
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    kind = int(_numpy(result.rejection_kind)[0])
    record: dict[str, Any] = {
        "integrator": integrator,
        "steps_per_m": steps_per_m,
        "integration_report": result.integration_report.to_dict(),
        "elapsed_seconds": elapsed,
        "rejected": kind != 0,
        "rejection_kind": kind,
    }
    if kind:
        record.update({
            "z_m": float(_numpy(result.rejection_z)[0]),
            "time_s": float(_numpy(result.rejection_time)[0]),
            **_contact_detail(_numpy(result.rejection_state)[0], tilt),
        })
    else:
        final_state = _numpy(result.final_state)[0]
        record["final_state_xyz_vxyz"] = final_state.tolist()
        record["final_time_s"] = float(_numpy(result.final_time)[0])
    return record


def _parse_cases(items: list[str] | None,
                 defaults: tuple[tuple[str, float], ...]) -> list[tuple[str, float]]:
    if items is None:
        return list(defaults)
    cases = []
    for item in items:
        method, count = item.split(":", 1)
        steps_per_m = float(count)
        if method not in ("rk4", "dop853") or steps_per_m <= 0:
            raise ValueError(item)
        cases.append((method, steps_per_m))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--tilt", type=float, default=0.005)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--candidates", nargs="+", default=None,
                        help="integrator:steps-per-m cases; default reproduces four 100k pilot settings")
    parser.add_argument("--anchor", default="rk4:256",
                        help="integrator:steps-per-m candidate used as the discrepancy anchor")
    parser.add_argument("--references", nargs="+", default=None,
                        help="single-particle integrator:steps-per-m refinements")
    parser.add_argument("--throughput-record", type=Path,
                        default=None,
                        help="optional throughput JSON to compare; defaults to the legacy 100k CPU pilot only at 100k")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.particles < 1 or args.chunk_size < 1:
        parser.error("particle and chunk sizes must be positive")
    try:
        candidates = _parse_cases(args.candidates, DEFAULT_CANDIDATES)
        references = _parse_cases(args.references, DEFAULT_REFERENCES)
        anchor = _parse_cases([args.anchor], DEFAULT_ANCHOR)[0]
    except (ValueError, TypeError):
        parser.error("cases must use integrator:positive steps-per-m syntax")
    if len(set(candidates)) != len(candidates):
        parser.error("candidate cases must be unique")
    if anchor not in candidates:
        parser.error("anchor case must be included in candidates")

    import torch
    from centrex_trajectories import differentiable as backend

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")

    source = _hit_rich_source(args.particles, args.seed, args.tilt)
    candidate_runs = []
    candidate_hits: dict[tuple[str, float], dict[int, int]] = {}
    for integrator, steps_per_m in candidates:
        print(f"Collecting IDs for {integrator}/{steps_per_m:g}", flush=True)
        run, hits = _run_batch_case(
            torch, backend, source, device=args.device, integrator=integrator,
            steps_per_m=steps_per_m, chunk_size=args.chunk_size, tilt=args.tilt,
        )
        candidate_hits[(integrator, steps_per_m)] = hits
        candidate_runs.append(run)

    anchor_hits = candidate_hits[anchor]
    other_keys = [key for key in candidate_hits if key != anchor]
    other_sets = [set(candidate_hits[key]) for key in other_keys]
    common_ids = set.intersection(*other_sets) if other_sets else set(anchor_hits)
    union_ids = set.union(*other_sets) if other_sets else set(anchor_hits)
    all_ids = set.union(*(set(hits) for hits in candidate_hits.values()))
    # Preserve the historical 100k default result. Every other configuration,
    # including default candidates at a different particle count, refines all
    # IDs whose collision presence or rejection kind differs from the anchor.
    historical_100k = (
        args.candidates is None
        and args.particles == 100_000
        and args.seed == SEED
        and args.tilt == 0.005
        and anchor == DEFAULT_ANCHOR
    )
    if historical_100k:
        anchor_only = set(anchor_hits) - common_ids
        other_only = common_ids - set(anchor_hits)
        refine_ids = sorted(anchor_only | other_only)
    else:
        refine_ids = sorted(
            pid for pid in all_ids
            if any(candidate_hits[key].get(pid) != anchor_hits.get(pid)
                   for key in other_keys)
        )
    disputed_ids = sorted(
        pid for pid in all_ids
        if any(candidate_hits[key].get(pid) != anchor_hits.get(pid)
               for key in other_keys)
    )
    # Also report every ID whose presence differs from the majority candidate set.
    majority = {
        pid for pid in all_ids
        if sum(pid in hits for hits in candidate_hits.values()) >= (len(candidate_hits) + 1) // 2
    }
    majority_disputes = sorted(
        pid for pid in all_ids
        if any((pid in hits) != (pid in majority) for hits in candidate_hits.values())
    )
    anchor_ids = set(anchor_hits)
    anchor_only = sorted(anchor_ids - common_ids)
    other_only = sorted(common_ids - anchor_ids)

    particle_refinements = []
    for particle_id in refine_ids:
        initial = source[particle_id]
        coarse = {
            f"{integrator}_{steps_per_m:g}": {"rejection_kind": kind}
            for (integrator, steps_per_m), hits in candidate_hits.items()
            if (kind := hits.get(particle_id)) is not None
        }
        fine = [
            _run_single(
                torch, backend, initial, device=args.device,
                integrator=integrator, steps_per_m=steps_per_m, tilt=args.tilt,
                particle_id=particle_id,
            )
            for integrator, steps_per_m in references
        ]
        rk4_references = {
            item["steps_per_m"]: item for item in fine if item["integrator"] == "rk4"
        }
        reference_refinement = []
        rk4_steps = sorted(rk4_references)
        for low_steps, high_steps in zip(rk4_steps, rk4_steps[1:]):
            low = rk4_references[low_steps]
            high = rk4_references[high_steps]
            same_rejection = low["rejected"] == high["rejected"] and (
                not low["rejected"] or low["rejection_kind"] == high["rejection_kind"]
            )
            refinement: dict[str, Any] = {
                "from_steps_per_m": low_steps,
                "to_steps_per_m": high_steps,
                "same_rejection_and_kind": same_rejection,
            }
            if low["rejected"] and high["rejected"]:
                low_state = np.asarray(low["state_xyz_vxyz"][:3])
                high_state = np.asarray(high["state_xyz_vxyz"][:3])
                refinement["contact_position_delta_m"] = float(
                    np.linalg.norm(low_state - high_state)
                )
                refinement["contact_z_delta_m"] = abs(low["z_m"] - high["z_m"])
                refinement["contact_time_delta_s"] = abs(low["time_s"] - high["time_s"])
                refinement["wall_margin_delta_m"] = abs(
                    low["signed_wall_margin_m"] - high["signed_wall_margin_m"]
                )
            reference_refinement.append(refinement)
        particle_refinements.append({
            "particle_id": particle_id,
            "initial_state_xyz_vxyz": initial.tolist(),
            "candidate_observations": coarse,
            "fine_single_particle_runs": fine,
            "rk4_reference_refinement": reference_refinement,
        })

    throughput_context = None
    throughput_record = args.throughput_record
    if throughput_record is None and args.particles == 100_000:
        throughput_record = Path(
            "benchmarks/results/hard-throughput-100k-cpu-pilot-20260928.json"
        )
    if throughput_record is not None and throughput_record.exists():
        throughput = json.loads(throughput_record.read_text(encoding="utf-8"))
        signature = throughput.get("run_signature")
        record_settings = (signature.get("settings") if isinstance(signature, dict) else None)
        if record_settings is None:
            record_settings = throughput.get("settings")
        if not isinstance(record_settings, dict):
            record_settings = {}
        signature_metadata_present = bool(record_settings)
        expected_cases = {tuple(case) for case in candidates}
        record_case_rows = record_settings.get("cases")
        if record_case_rows is None:
            record_case_rows = record_settings.get("integrator_steps", [])
        record_cases = set()
        for case in record_case_rows:
            if isinstance(case, (list, tuple)) and len(case) == 2:
                record_cases.add((str(case[0]), float(case[1])))
            elif isinstance(case, dict) and "integrator" in case:
                rate = case.get("steps_per_m", case.get("steps"))
                if rate is not None:
                    record_cases.add((str(case["integrator"]), float(rate)))
        record_particles = record_settings.get("particles")
        if record_particles is None:
            record_particles = record_settings.get("total_particles_per_source")
        record_tilt = record_settings.get("tilt")
        if record_tilt is None:
            record_tilt = record_settings.get("lens_and_bore_tilt_rad")
        signature_checks = {
            "particles_match": record_particles == args.particles if record_particles is not None else None,
            "seed_match": record_settings.get("seed") == args.seed if "seed" in record_settings else None,
            "tilt_match": record_tilt == args.tilt if record_tilt is not None else None,
            "device_match": args.device in record_settings["devices"] if "devices" in record_settings else None,
            "near_wall_source_in_signature": (
                "near_wall" in record_settings["sources"] if "sources" in record_settings else None
            ),
            "all_candidates_in_signature": (
                expected_cases.issubset(record_cases)
                if "cases" in record_settings or "integrator_steps" in record_settings else None
            ),
        }
        near_wall_runs = []
        unmatched_near_wall_runs = []
        for row in throughput.get("runs", []):
            if row.get("source_mode") != "near_wall":
                continue
            row_rate = row.get("steps_per_m", row.get("steps"))
            case = (row.get("integrator"), float(row_rate) if row_rate is not None else None)
            local_run = next((run for run in candidate_runs
                              if (run["integrator"], run["steps_per_m"]) == case), None)
            mismatch_reasons = []
            if row.get("device") != args.device:
                mismatch_reasons.append("device_mismatch_or_missing")
            if row.get("total_particles") != args.particles:
                mismatch_reasons.append("particle_count_mismatch_or_missing")
            if local_run is None:
                mismatch_reasons.append("case_not_in_diagnostic")
            row_info = {
                "integrator": row.get("integrator"),
                "steps_per_m": row_rate,
                "device": row.get("device"),
                "total_particles": row.get("total_particles"),
                "chunk_size": row.get("chunk_size"),
            }
            if mismatch_reasons:
                unmatched_near_wall_runs.append({**row_info, "unmatched_reasons": mismatch_reasons})
                continue
            validation = row.get("validation", {})
            near_wall_runs.append({
                **row_info,
                "collision_count": validation.get("collision_count"),
                "collision_ids_and_kinds_sha256": validation.get("collision_ids_and_kinds_sha256"),
                "matches_diagnostic_count": validation.get("collision_count") == local_run["collision_count"],
                "matches_diagnostic_digest": (
                    validation.get("collision_ids_and_kinds_sha256")
                    == local_run["collision_ids_and_kinds_sha256"]
                ),
            })
        throughput_context = {
            "path": str(throughput_record),
            "file_sha256": hashlib.sha256(throughput_record.read_bytes()).hexdigest(),
            "revision": throughput.get("revision"),
            "signature_metadata_present": signature_metadata_present,
            "record_signature_settings": record_settings,
            "signature_checks": signature_checks,
            "near_wall_runs": near_wall_runs,
            "unmatched_near_wall_runs": unmatched_near_wall_runs,
        }

    output = {
        "schema_version": 1,
        "benchmark": "Targeted near-wall collision-ID discrepancy diagnostic",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "revision": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")),
        "dirty_paths": [line[3:] for line in (_git("status", "--porcelain") or "").splitlines()],
        "hardware_and_software": _hardware(torch),
        "settings": {
            "seed": args.seed,
            "particles": args.particles,
            "chunk_size": args.chunk_size,
            "device": args.device,
            "dtype": "float64",
            "source": "same seeded near-wall generator as the 100k throughput pilot; aperture disabled",
            "candidate_cases": [{"integrator": method, "steps_per_m": steps_per_m} for method, steps_per_m in candidates],
            "anchor_case": {"integrator": anchor[0], "steps_per_m": anchor[1]},
            "single_particle_reference_cases": [{"integrator": method, "steps_per_m": steps_per_m} for method, steps_per_m in references],
            "force_model": "packaged TlF full-potential COMSOL polynomial lens with gravity",
            "tilt_rad": args.tilt,
            "bore": "TiltedBore radius 0.022225 m, z 0.25 to 0.75 m",
            "field_evaluation_guard_m": 0.001,
            "collision_detection": "events with 8 Hermite probe intervals per fixed step",
        },
        "throughput_record_context": throughput_context,
        "candidate_batch_runs": candidate_runs,
        "disagreement_summary": {
            "anchor": {"integrator": anchor[0], "steps_per_m": anchor[1]},
            "anchor_only_ids_vs_intersection_of_other_candidates": anchor_only,
            "intersection_other_candidates_only_ids_vs_anchor": other_only,
            # Retain the original 100k report keys for downstream readers.
            **({
                "rk4_256_only_ids_vs_intersection_of_other_candidates": anchor_only,
                "other_candidates_only_ids_vs_rk4_256": other_only,
            } if anchor == DEFAULT_ANCHOR else {}),
            "candidate_majority_disagreement_ids": majority_disputes,
            "majority_candidate_collision_count": len(majority),
            "number_of_candidates": len(candidate_hits),
            "intersection_other_candidate_ids_count": len(common_ids),
            "union_other_candidate_ids_count": len(union_ids),
            "ids_with_presence_mismatch_vs_anchor": sorted(
                pid for pid in all_ids
                if any((pid in candidate_hits[key]) != (pid in anchor_ids)
                       for key in other_keys)
            ),
            **({
                "ids_with_presence_mismatch_vs_rk4_256": sorted(
                    pid for pid in all_ids
                    if any((pid in candidate_hits[key]) != (pid in anchor_ids)
                           for key in other_keys)
                ),
            } if anchor == DEFAULT_ANCHOR else {}),
            "ids_with_collision_presence_or_kind_mismatch_vs_anchor": disputed_ids,
        },
        "particle_refinements": particle_refinements,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print("Wrote", args.output)
    print("Disputed IDs:", refine_ids)


if __name__ == "__main__":
    main()
