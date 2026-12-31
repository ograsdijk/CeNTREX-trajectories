"""Scan the CeNTREX beamline with the differentiable propagation API.

The scan compares transmission through a 0.6 m ideal TlF Stark quadrupole
against a no-lens reference. PyTorch is optional (``pip install '.[differentiable]'``).

Examples::

    python Examples/CeNTREX_beamline.py --device cpu
    python Examples/CeNTREX_beamline.py --particles 10000 --repeats 10 --device cuda
    python Examples/CeNTREX_beamline.py --particles 64 --repeats 1 --voltage-points 2 --steps-per-m 24 --device cpu  # smoke run
"""

from __future__ import annotations

import argparse
import math

import matplotlib.pyplot as plt
import numpy as np
import torch

from centrex_trajectories.differentiable import (
    Bore,
    CircularAperture,
    Gravity,
    RectangularAperture,
    Segment,
    StarkQuadrupole,
    propagate_z_hard,
)
from centrex_trajectories.particles import TlF


IN_TO_M = 0.0254
LENS_START_M = 1.01
LENS_RADIUS_M = 1.75 * IN_TO_M / 2
SOURCE_SIGMA_M = 1.5e-3
MEAN_VELOCITY_M_S = (0.0, 0.0, 184.0)
VELOCITY_SIGMA_M_S = (39.4, 39.4, 16.0)


class BoreLimitedStarkQuadrupole(StarkQuadrupole):
    """Limit the ideal Stark force to the physical clear bore."""

    def acceleration(self, time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        inside = torch.linalg.vector_norm(state[:, :2], dim=1) <= self.bore_radius
        safe_xy = torch.where(inside[:, None], state[:, :2], torch.zeros_like(state[:, :2]))
        safe_state = torch.cat((safe_xy, state[:, 2:]), dim=1)
        acceleration = super().acceleration(time, safe_state)
        return torch.where(inside[:, None], acceleration, torch.zeros_like(acceleration))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=4_000_000, help="particles per repeat (default: 4,000,000)")
    parser.add_argument("--repeats", type=int, default=10, help="independent source ensembles (default: 10)")
    parser.add_argument("--voltage-points", type=int, default=16, help="points from 0 to 30 kV")
    parser.add_argument(
        "--lengths", type=float, nargs="+", default=(0.0, 0.6),
        help="lens lengths in metres; 0 supplies the no-lens reference (default: 0 0.6)",
    )
    parser.add_argument("--steps-per-m", type=int, default=256, help="nominal integration steps per metre")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--plot", action="store_true", help="plot mean gain and standard error")
    args = parser.parse_args()
    for name in ("particles", "repeats", "voltage_points", "steps_per_m"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    if any(length < 0 for length in args.lengths) or not any(length == 0 for length in args.lengths):
        parser.error("--lengths must be nonnegative and include 0 for the no-lens reference")
    if not any(length > 0 for length in args.lengths):
        parser.error("--lengths must include at least one positive lens length")
    return args


def beamline(lens_length: float) -> tuple[float, tuple[object, ...]]:
    """Return the detector plane and thin apertures from the legacy layout."""
    four_k_stop = (1.75 + 0.25) * IN_TO_M
    forty_k_start = four_k_stop
    forty_k_stop = forty_k_start + (1.25 + 0.25) * IN_TO_M
    source_start = forty_k_stop
    source_stop = source_start + (2.5 + 0.75) * IN_TO_M
    state_prep_start = source_stop
    state_prep_stop = state_prep_start + (19.6 + 0.375 + 9.625 + 0.375) * IN_TO_M

    lens_stop = LENS_START_M + lens_length
    interaction_start = lens_stop + 0.82
    interaction_stop = interaction_start + 3.0
    detection_start = interaction_stop + 1.01
    detection_stop = detection_start + 0.01
    apertures = (
        CircularAperture(1.75 * IN_TO_M, 0.5 * IN_TO_M),
        CircularAperture(forty_k_start + 1.25 * IN_TO_M, 0.5 * IN_TO_M),
        CircularAperture(source_start + 2.5 * IN_TO_M, 2.0 * IN_TO_M),
        # The source script's 1.75 * 2 / 0.0254 radius is dimensionally
        # inconsistent; interpret it as a 3.5-inch radius, as in the new API example.
        CircularAperture(state_prep_start + 19.6 * IN_TO_M, 3.5 * IN_TO_M),
        CircularAperture(
            state_prep_start + (19.6 + 0.375 + 9.625) * IN_TO_M,
            (1.75 / 2) * IN_TO_M,
        ),
        RectangularAperture(lens_stop + 0.82 + 0.1, 0.03, 0.03),
        RectangularAperture(interaction_stop + 1.01 + 0.001, 0.03, 0.03),
    )
    assert state_prep_stop > state_prep_start and detection_stop > detection_start
    return detection_stop, apertures


def draw_source(count: int, generator: torch.Generator) -> torch.Tensor:
    """Draw the legacy Gaussian source, truncated to forward-moving particles."""
    samples = torch.randn(
        (count, 6), generator=generator, dtype=torch.float64, device=generator.device
    )
    samples[:, :2] *= SOURCE_SIGMA_M
    samples[:, 2] = 0.0
    for axis, mean, sigma in zip((3, 4, 5), MEAN_VELOCITY_M_S, VELOCITY_SIGMA_M_S):
        samples[:, axis] = samples[:, axis] * sigma + mean
    # z-based propagation requires positive vz; redraw the negligible negative tail.
    while torch.any(samples[:, 5] <= 0):
        mask = samples[:, 5] <= 0
        samples[mask, 5] = (
            torch.randn(
                (int(mask.sum()),), generator=generator, dtype=samples.dtype,
                device=samples.device,
            )
            * VELOCITY_SIGMA_M_S[2]
            + MEAN_VELOCITY_M_S[2]
        )
    return samples


def simulate(
    source: torch.Tensor,
    voltage: float,
    lens_length: float,
    *,
    detector_z: float,
    apertures: tuple[object, ...],
    steps_per_m: int,
    device: torch.device,
) -> int:
    forces = [Gravity((0.0, -9.81, 0.0))]
    volumes = ()
    if lens_length > 0:
        lens = BoreLimitedStarkQuadrupole(
            voltage=voltage, bore_radius=LENS_RADIUS_M, mass=TlF().mass
        )
        forces.append(Segment(LENS_START_M, LENS_START_M + lens_length, lens))
        volumes = (Bore(0.0, 0.0, LENS_START_M, LENS_START_M + lens_length, LENS_RADIUS_M),)
    with torch.no_grad():
        result = propagate_z_hard(
            source.to(device), detector_z, steps_per_m=steps_per_m,
            forces=forces, apertures=apertures, volumes=volumes,
        )
    return int(result.final_state.shape[0])


def main() -> None:
    args = parse_args()
    device = torch.device(
        "cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    voltages = np.linspace(0.0, 30_000.0, args.voltage_points)
    lengths = tuple(dict.fromkeys(args.lengths))
    reference_z, reference_apertures = beamline(0.0)
    scans = {length: beamline(length) for length in lengths if length > 0}
    rng = torch.Generator(device=device).manual_seed(args.seed)
    gains_by_repeat: list[np.ndarray] = []

    print(
        f"device: {device}; particles/repeat: {args.particles}; repeats: {args.repeats}; "
        f"steps per metre: {args.steps_per_m}"
    )
    for repeat in range(args.repeats):
        source = draw_source(args.particles, rng)
        reference_count = simulate(
            source, 0.0, 0.0, detector_z=reference_z,
            apertures=reference_apertures, steps_per_m=args.steps_per_m, device=device,
        )
        gains_for_repeat = []
        for length, (detector_z, apertures) in scans.items():
            counts = []
            for voltage in voltages:
                count = simulate(
                    source, float(voltage), length, detector_z=detector_z,
                    apertures=apertures, steps_per_m=args.steps_per_m, device=device,
                )
                counts.append(count)
                gain = count / reference_count if reference_count else math.nan
                print(
                    f"repeat {repeat + 1}/{args.repeats}: L={length:.1f} m "
                    f"V={voltage:7.1f} V survivors={count}/{args.particles} "
                    f"throughput={count / args.particles:.5%} gain={gain:.5g} "
                    f"(reference={reference_count})"
                )
            gains_for_repeat.append(np.asarray(counts, dtype=float) / reference_count
                                    if reference_count else np.full(len(counts), np.nan))
        gains_by_repeat.append(np.stack(gains_for_repeat))

    gains = np.stack(gains_by_repeat)
    mean_gain = gains.mean(axis=0)
    standard_error = (
        gains.std(axis=0, ddof=1) / math.sqrt(len(gains))
        if len(gains) > 1 else np.zeros_like(mean_gain)
    )
    print("\nmean gain relative to the no-lens reference:")
    for length_index, length in enumerate(scans):
        print(f"L={length:.1f} m")
        for voltage, mean, error in zip(voltages, mean_gain[length_index], standard_error[length_index]):
            print(f"  {voltage:7.1f} V  {mean:.6g} +/- {error:.3g}")

    if args.plot:
        fig, ax = plt.subplots(figsize=(8, 5))
        for length_index, length in enumerate(scans):
            ax.errorbar(
                voltages, mean_gain[length_index], yerr=standard_error[length_index],
                marker="o", lw=2, label=f"L={length:.1f} m",
            )
        ax.set(xlabel="Lens voltage [V]", ylabel="Gain relative to no lens")
        ax.set_yscale("log")
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
