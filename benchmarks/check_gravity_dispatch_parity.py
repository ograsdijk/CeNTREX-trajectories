"""Compare survivor identities and event records across gravity propagators.

Run from the repository root. This validation is untimed; the paired timing
measurements are produced by ``run_gravity_dispatch_benchmark.py``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import run_gravity_dispatch_benchmark as bench


def _array(tensor):
    return tensor.detach().cpu().numpy()


def _digest(values) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def _max_abs(a, b, mask=None):
    if mask is not None:
        a, b = a[mask], b[mask]
    if not a.size:
        return 0.0
    return float(np.max(np.abs(a - b)))


def _run(backend, source, scenario):
    gravity_y = torch.tensor(-9.80665, dtype=torch.float64, device=source.device)
    physics = bench._setup(backend, scenario, gravity_y)
    kwargs = dict(steps_per_m=128, collision_detection="events", collision_substeps=8,
                  z_save=(0.5,), **physics)
    with torch.no_grad():
        dense = backend.propagate_z(source, 1.0, **kwargs)
        hard = backend.propagate_z_hard(source, 1.0, **kwargs)
    return dense, hard


def _case(scenario, n, device, baseline_ref):
    source = bench._source(n, device)
    old = bench._backend("baseline", baseline_ref)
    new = bench._backend("current", baseline_ref)
    baseline_dense, baseline_hard = _run(old, source, scenario)
    current_dense, current_hard = _run(new, source, scenario)

    bd, bh = _array(baseline_dense.hard_survival), _array(baseline_hard.hard_survival)
    cd, ch = _array(current_dense.hard_survival), _array(current_hard.hard_survival)
    survivors = {}
    for name, mask in (("baseline_dense", bd), ("baseline_hard", bh),
                       ("current_dense", cd), ("current_hard", ch)):
        survivors[name] = {"count": int(mask.sum()),
                           "source_index_sha256": _digest(np.flatnonzero(mask).astype(np.int64))}
    mismatch = lambda a, b: np.flatnonzero(a != b).astype(np.int64)  # noqa: E731
    mismatches = {}
    for name, a, b in (
        ("baseline_dense_vs_hard", bd, bh),
        ("current_dense_vs_hard", cd, ch),
        ("baseline_vs_current_dense", bd, cd),
        ("baseline_vs_current_hard", bh, ch),
    ):
        rows = mismatch(a, b)
        mismatches[name] = {"count": int(rows.size), "first_source_rows": rows[:20].tolist()}

    both_survive = bd & cd
    both_hit = ~bh & ~ch
    old_kind, new_kind = _array(baseline_hard.rejection_kind), _array(current_hard.rejection_kind)
    old_index, new_index = _array(baseline_hard.rejection_index), _array(current_hard.rejection_index)
    same_event = both_hit & (old_kind == new_kind) & (old_index == new_index)
    old_time, new_time = _array(baseline_hard.rejection_time), _array(current_hard.rejection_time)
    old_state, new_state = _array(baseline_hard.rejection_state), _array(current_hard.rejection_state)
    newly_rejected_rows = np.flatnonzero(bh & ~ch).astype(np.int64)
    source_examples = _array(source[newly_rejected_rows[:20]])
    newly_rejected_examples = [
        {"source_row": int(row), "source_state": source_examples[i].tolist(),
         "rejection_time_s": float(new_time[row]),
         "rejection_state": new_state[row].tolist(),
         "rejection_kind": int(new_kind[row]), "rejection_index": int(new_index[row])}
        for i, row in enumerate(newly_rejected_rows[:20])
    ]
    return {
        "scenario": scenario, "particles": n, "device": device,
        "baseline_dense_integration_report": baseline_dense.integration_report.to_dict(),
        "baseline_hard_integration_report": baseline_hard.integration_report.to_dict(),
        "current_dense_integration_report": current_dense.integration_report.to_dict(),
        "current_hard_integration_report": current_hard.integration_report.to_dict(),
        "survivors": survivors, "mismatches": mismatches,
        "dense_final_state_max_abs": _max_abs(
            _array(baseline_dense.final_state), _array(current_dense.final_state), both_survive
        ),
        "dense_final_time_max_abs_s": _max_abs(
            _array(baseline_dense.final_time), _array(current_dense.final_time), both_survive
        ),
        "hard_rejection_kind_mismatch_count": int(np.count_nonzero(old_kind != new_kind)),
        "hard_rejection_index_mismatch_count": int(np.count_nonzero(old_index != new_index)),
        "same_event_count": int(same_event.sum()),
        "same_event_time_max_abs_s": _max_abs(old_time, new_time, same_event),
        "same_event_state_max_abs": _max_abs(old_state, new_state, same_event),
        "newly_rejected_examples": newly_rejected_examples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", default=bench.BASELINE_REF)
    parser.add_argument("--particles", type=int, default=10000)
    parser.add_argument("--devices", nargs="+", choices=("cpu", "cuda"), default=("cpu",))
    parser.add_argument("--scenarios", nargs="+", choices=("drift", "bore", "plates", "lens"),
                        default=("drift", "bore", "plates", "lens"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = []
    skipped = []
    for scenario in args.scenarios:
        for device in args.devices:
            if device == "cuda" and not torch.cuda.is_available():
                skipped.append({"scenario": scenario, "device": device, "reason": "CUDA unavailable"})
                continue
            record = _case(scenario, args.particles, device, args.baseline_ref)
            records.append(record)
            print(scenario, args.particles, device, record["mismatches"], flush=True)
    payload = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
               "baseline_ref": args.baseline_ref,
               "worktree_revision": bench._git("rev-parse", "HEAD"),
               "settings": {"particles": args.particles, "devices": args.devices,
                            "scenarios": args.scenarios, "seed": bench.SEED,
                            "dtype": "float64", "steps": 128, "collision_substeps": 8},
               "records": records, "skipped": skipped}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
