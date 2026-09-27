"""Small deterministic checks for the legacy SciPy laser fit path."""

from __future__ import annotations

import numpy as np
import pytest
import sys
import json

torch = pytest.importorskip("torch")

from benchmarks import run_legacy_api_laser_fit as legacy  # noqa: E402
from benchmarks import run_pruning_benchmark as pruning  # noqa: E402


def test_legacy_trace_hard_matches_inclusive_footprint_and_half_open_time_bins():
    states = np.zeros((6, 6), dtype=np.float64)
    states[:, 0] = [0.0, 2e-3, -2e-3, 0.0, 0.0, 0.0]
    states[:, 1] = [0.0, 0.0, 0.0, 0.5e-3, -0.5e-3, 0.0]
    times = np.array([5e-3, 5.5e-3, 5.5e-3, 6e-3, 6e-3, 7e-3])
    heights = np.array([0.0, 0.5e-3])
    edges = np.array([5e-3, 6e-3, 7e-3])

    traces = legacy._trace_hard(states, times, heights, edges)

    # x/y footprint edges are inclusive; time bins are [lo, hi), including
    # internal-edge samples in the bin to their right and excluding final edge.
    expected = np.array([[3.0, 2.0], [3.0, 1.0]])
    np.testing.assert_array_equal(traces, expected)


def test_legacy_trace_hard_handles_empty_population():
    traces = legacy._trace_hard(
        np.empty((0, 6)), np.empty((0,)), np.array([-1e-3, 1e-3]),
        np.array([5e-3, 6e-3, 7e-3]),
    )
    assert traces.shape == (2, 2)
    np.testing.assert_array_equal(traces, np.zeros((2, 2)))


def test_legacy_runner_reuses_benchmark_source_and_lens_force():
    from centrex_trajectories.beamline_objects import ElectrostaticLensPolynomial

    actual_source = pruning._initial_states(32, legacy.SEED, "mild")
    expected_source = pruning._initial_states(32, pruning.SEED, "mild")
    np.testing.assert_array_equal(actual_source, expected_source)

    lens, mass = legacy._build_legacy_lens()
    assert isinstance(lens, ElectrostaticLensPolynomial)
    reference = pruning._make_physics()
    states = np.array([
        [0.001, -0.002, 0.3, 0.0, 0.0, 150.0],
        [0.005, 0.003, 0.5, 0.0, 0.0, 150.0],
    ])
    scalar_force = np.array([
        lens.force_fast_scalar(0.0, *state[:3]) for state in states
    ])
    tensor_acceleration = reference["force"].acceleration(
        torch.zeros(2, dtype=torch.float64), torch.as_tensor(states, dtype=torch.float64)
    ).numpy()
    np.testing.assert_allclose(scalar_force / mass, tensor_acceleration, rtol=1e-12, atol=1e-12)


def test_legacy_forward_is_deterministic_for_fixed_source_and_fit_parameters():
    from joblib import Parallel

    source = np.zeros((4, 6), dtype=np.float64)
    source[:, 3:5] = np.array([[0.0, 0.0], [0.01, 0.0], [0.0, -0.01], [0.01, 0.01]])
    source[:, 5] = 150.0
    lens, mass = legacy._build_legacy_lens()
    with Parallel(n_jobs=1, prefer="processes", return_as="list") as parallel:
        first = legacy.evaluate_legacy_forward(
            source, 0.0, legacy.VOLTAGE, parallel, lens, mass, chunk_size=2
        )
        second = legacy.evaluate_legacy_forward(
            source, 0.0, legacy.VOLTAGE, parallel, lens, mass, chunk_size=2
        )

    np.testing.assert_array_equal(first["traces"], second["traces"])
    np.testing.assert_array_equal(first["survivor_ids"], second["survivor_ids"])
    np.testing.assert_array_equal(first["final_states"], second["final_states"])
    np.testing.assert_array_equal(first["final_times"], second["final_times"])
    assert first["counts"] == second["counts"]


def test_legacy_fit_records_each_optimizer_evaluation(tmp_path, monkeypatch):
    output = tmp_path / "legacy-fit.json"
    monkeypatch.setattr(sys, "argv", [
        "run_legacy_api_laser_fit.py",
        "--particles", "8",
        "--workers", "1",
        "--max-iterations", "1",
        "--max-evaluations", "3",
        "--output", str(output),
    ])

    legacy.main()

    payload = json.loads(output.read_text(encoding="utf-8"))
    history = payload["optimizer_evaluation_history"]
    assert len(history) == payload["configuration"]["nfev"]
    assert len(history) <= payload["configuration"]["max_evaluations"]
    assert [entry["evaluation"] for entry in history] == list(range(len(history)))
    assert all(entry["elapsed_seconds"] >= 0 for entry in history)
    assert payload["timing_seconds"]["optimizer_evaluations"] == len(history)
    assert payload["fit"]["training_trace_metrics_initial"]["rmse_counts"] >= 0
