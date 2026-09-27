"""Compare time-domain integrator candidates at a shared target-z plane.

Run with ``python benchmarks/benchmark_rkn_integrators.py``. Verlet uses half
the physical-time step of the fourth-order kernels so callback counts are
approximately equal. The reference is a fine z-domain RK4 trajectory with
nonzero longitudinal acceleration. This is a small candidate benchmark, not a
large-scale throughput benchmark.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from centrex_trajectories.rkn_integrators import integrate_to_z  # noqa: E402


def acceleration(time_value, state, strength=None):
    """Smooth position/time force with nonzero longitudinal acceleration."""
    result = torch.zeros_like(state[:, 3:6])
    strength = 0.35 if strength is None else strength
    result[:, 0] = -strength * state[:, 0] + 0.015 * torch.sin(2.0 * time_value)
    result[:, 1] = -0.2 * state[:, 1]
    result[:, 2] = 0.25 + 0.08 * state[:, 2]
    return result


def reference_z_rk4(initial, target_z, steps, strength=None):
    """Fine fixed-z RK4 reference, using the physical acceleration callback."""
    dz = (target_z - initial[:, 2]) / steps
    state = initial

    def rhs(s):
        vz = s[:, 5]
        acc = acceleration(s[:, 6], s[:, :6], strength)
        return torch.cat(
            (s[:, 3:6] / vz[:, None], acc / vz[:, None], (1 / vz)[:, None]),
            dim=1,
        )

    for _ in range(steps):
        k1 = rhs(state)
        dz_col = dz[:, None]
        k2 = rhs(state + 0.5 * dz_col * k1)
        k3 = rhs(state + 0.5 * dz_col * k2)
        k4 = rhs(state + dz_col * k3)
        state = state + (dz_col / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return torch.cat(
        (state[:, :2], torch.full_like(state[:, 2:3], target_z), state[:, 3:]),
        dim=1,
    )


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run(device, n_particles, steps, repeats, reference_steps):
    dtype = torch.float64
    initial = torch.zeros((n_particles, 7), dtype=dtype, device=device)
    index = torch.arange(n_particles, dtype=dtype, device=device)
    initial[:, 0] = 0.025 * torch.sin(index * 0.013)
    initial[:, 1] = 0.018 * torch.cos(index * 0.017)
    initial[:, 2] = 0.05
    initial[:, 3] = 0.025 + 0.004 * torch.sin(index * 0.011)
    initial[:, 4] = -0.012
    initial[:, 5] = 0.8 + 0.4 * (index / max(n_particles - 1, 1))
    target_z = 0.8
    reference = reference_z_rk4(initial, target_z, reference_steps)

    # Approximate total elapsed physical time from the batch-average speed.
    dt4 = (target_z - 0.05) / float(initial[:, 5].mean().item()) / steps
    configs = (("rkn4", dt4), ("rk4", dt4), ("verlet", dt4 / 2))
    measurements = {}
    for method, dt in configs:
        forward_samples, forward_backward_samples = [], []
        state_errors, arrival_errors, costs = [], [], []
        force_gradients = []
        for repeat in range(repeats + 1):
            strength = torch.tensor(0.35, dtype=dtype, device=device, requires_grad=True)
            _sync(device)
            start = time.perf_counter()
            result = integrate_to_z(
                lambda t, s: acceleration(t, s, strength),
                initial,
                target_z,
                dt,
                method=method,
            )
            _sync(device)
            forward_end = time.perf_counter()
            loss = result.final_state[:, 0].square().mean() + 0.1 * result.final_state[:, 3].square().mean()
            loss.backward()
            _sync(device)
            end = time.perf_counter()
            state_error = torch.max(torch.abs(result.final_state[:, :6] - reference[:, :6]))
            arrival_error = torch.max(torch.abs(result.final_state[:, 6] - reference[:, 6]))
            if repeat:
                forward_samples.append(forward_end - start)
                forward_backward_samples.append(end - start)
                state_errors.append(float(state_error.item()))
                arrival_errors.append(float(arrival_error.item()))
                costs.append(result.force_evaluations)
                force_gradients.append(float(strength.grad.item()))
        measurements[method] = {
            "forward_seconds_raw": forward_samples,
            "forward_backward_seconds_raw": forward_backward_samples,
            "forward_seconds_median": sorted(forward_samples)[len(forward_samples) // 2],
            "forward_backward_seconds_median": sorted(forward_backward_samples)[len(forward_backward_samples) // 2],
            "max_state_error_raw": state_errors,
            "max_state_error": max(state_errors),
            "max_arrival_time_error_raw": arrival_errors,
            "max_arrival_time_error": max(arrival_errors),
            "force_parameter_gradient_raw": force_gradients,
            "force_parameter_gradient_mean": sum(force_gradients) / len(force_gradients),
            "force_evaluations_raw": costs,
            "force_evaluations": costs[-1],
            "steps": result.steps,
        }
    reference_gradient = measurements["rk4"]["force_parameter_gradient_mean"]
    for method in measurements:
        gradient = measurements[method]["force_parameter_gradient_mean"]
        measurements[method]["force_parameter_gradient_abs_difference_from_rk4"] = abs(
            gradient - reference_gradient
        )
        measurements[method]["force_parameter_gradient_relative_difference_from_rk4"] = (
            abs(gradient - reference_gradient) / max(abs(reference_gradient), 1e-30)
        )
    return measurements


def git_metadata(root):
    def git(*args):
        try:
            return subprocess.check_output(
                ["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = git("status", "--porcelain")
    return {
        "revision": git("rev-parse", "HEAD"),
        "dirty": bool(status) if status is not None else None,
        "status_porcelain": status,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=128)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--reference-steps", type=int, default=4096)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, help="JSON output path (default: timestamped file under benchmarks/results)")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    root = Path(__file__).resolve().parents[1]
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()
    command = [sys.executable, *sys.argv]
    output = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "command": command,
            "configuration": {
                "particles": args.particles,
                "steps": args.steps,
                "repeats": args.repeats,
                "reference_steps": args.reference_steps,
                "device_argument": args.device,
                "output": str(args.output) if args.output else None,
            },
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "device": str(device),
            "device_name": device_name,
            "cuda_version": torch.version.cuda,
            "dtype": "float64",
            "dependencies": {"torch": torch.__version__},
            "git": git_metadata(root),
            "verlet_step_rule": "half dt to approximately match force evaluations",
        },
        "results": run(device, args.particles, args.steps, args.repeats, args.reference_steps),
    }
    destination = args.output or root / "benchmarks" / "results" / (
        f"rkn-integrators-{device.type}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {destination}")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
