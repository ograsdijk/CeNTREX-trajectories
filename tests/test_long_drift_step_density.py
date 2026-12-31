from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")

from benchmarks.run_long_drift_step_density import (  # noqa: E402
    _assert_reports,
    _run_pair,
    _sample_at,
)


def test_long_exact_gravity_drift_preserves_eql_schedule_and_state():
    source = torch.tensor(
        [
            [0.0002, -0.0003, 0.0, 0.05, 0.02, 145.0],
            [-0.0004, 0.0001, 0.0, -0.03, 0.04, 165.0],
        ],
        dtype=torch.float64,
    )
    with torch.no_grad():
        short, long = _run_pair(source, "cpu", steps_per_m=32, integrator="dop853")

    _assert_reports(short.integration_report, long.integration_report)
    torch.testing.assert_close(short.final_state, _sample_at(long, 1.0), atol=2e-10, rtol=2e-12)

    at_one = _sample_at(long, 1.0)
    dt = 9.0 / at_one[:, 5]
    expected = at_one.clone()
    expected[:, 0] += at_one[:, 3] * dt
    expected[:, 1] += at_one[:, 4] * dt + 0.5 * -9.81 * dt.square()
    expected[:, 2] = 10.0
    expected[:, 4] += -9.81 * dt
    torch.testing.assert_close(long.final_state, expected, atol=2e-10, rtol=2e-12)

