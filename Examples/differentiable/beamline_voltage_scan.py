"""Tensor API port of the legacy CeNTREX beamline voltage scan.

The source ensemble, shield/aperture locations, gravity, 0.6 m ideal Stark
quadrupole, and 0--30 kV voltage scan follow ``Examples/CeNTREX_beamline.py``.
The defaults are deliberately small enough for a quick CPU run. PyTorch is an
optional dependency (``pip install '.[differentiable]'``).

Examples::

    python Examples/differentiable/beamline_voltage_scan.py --device cpu
    python Examples/differentiable/beamline_voltage_scan.py --particles 10000 --repeats 10 --device cuda
"""

from __future__ import annotations

import argparse
import math
import time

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
LENS_LENGTH_M = 0.6
SOURCE_SIGMA_M = 1.5e-3
MEAN_VELOCITY_M_S = (0.0, 0.0, 184.0)
VELOCITY_SIGMA_M_S = (39.4, 39.4, 16.0)


class BoreLimitedStarkQuadrupole(StarkQuadrupole):
    """Keep the ideal quadrupole field within its physical clear bore.

    The legacy example propagated every ray through the ideal field even after
    it had crossed outside the lens bore. The ideal field is unbounded there
    and can produce invalid accelerations. Rays outside the bore are counted
    as lost by the volume geometry and receive no further lens force.
    """

    def acceleration(self, time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        radial_distance = torch.linalg.vector_norm(state[:, :2], dim=1)
        inside_bore = radial_distance <= self.bore_radius
        # Replace off-bore coordinates before evaluating the ideal polynomial
        # force. Masking only the result still lets the unbounded field overflow.
        safe_x = torch.where(inside_bore, state[:, 0], torch.zeros_like(state[:, 0]))
        safe_y = torch.where(inside_bore, state[:, 1], torch.zeros_like(state[:, 1]))
        safe_state = torch.cat((safe_x[:, None], safe_y[:, None], state[:, 2:]), dim=1)
        acceleration = super().acceleration(time, safe_state)
        return torch.where(inside_bore[:, None], acceleration, torch.zeros_like(acceleration))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=512, help="particles per repeat (default: 512)")
    parser.add_argument("--repeats", type=int, default=1, help="independent source ensembles (default: 1)")
    parser.add_argument("--voltage-points", type=int, default=16, help="points from 0 to 30 kV (default: 16)")
    parser.add_argument("--steps-per-m", type=int, default=256, help="nominal RK4 steps per metre in field regions (default: 256)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--plot", action="store_true", help="plot mean gain with repeat-to-repeat standard error")
    args = parser.parse_args()
    for name in ("particles", "repeats", "voltage_points", "steps_per_m"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    return args


def beamline(lens_length: float) -> tuple[float, tuple[object, ...]]:
    """Return the detector plane and the legacy thin-aperture planes."""
    # The three upstream shields are represented by their legacy thin circular
    # apertures. Each plane lies inside the corresponding physical section.
    four_k_stop = (1.75 + 0.25) * IN_TO_M
    forty_k_start = four_k_stop
    forty_k_stop = forty_k_start + (1.25 + 0.25) * IN_TO_M
    beam_source_start = forty_k_stop
    beam_source_stop = beam_source_start + (2.5 + 0.75) * IN_TO_M

    state_prep_start = beam_source_stop
    state_prep_stop = state_prep_start + (19.6 + 0.375 + 9.625 + 0.375) * IN_TO_M
    lens_stop = LENS_START_M + lens_length
    interaction_start = lens_stop + 0.82
    interaction_stop = interaction_start + 3.0
    detection_start = interaction_stop + 1.01
    detection_stop = detection_start + 0.01

    apertures = (
        CircularAperture(1.75 * IN_TO_M, 0.5 * IN_TO_M),
        CircularAperture(forty_k_start + 1.25 * IN_TO_M, 0.5 * IN_TO_M),
        CircularAperture(beam_source_start + 2.5 * IN_TO_M, 2.0 * IN_TO_M),
        # The legacy script wrote 1.75 * 2 / 0.0254 here (137.8 m). Treating
        # this as a 3.5-inch radius is the dimensionally consistent correction.
        CircularAperture(state_prep_start + 19.6 * IN_TO_M, 1.75 * 2 * IN_TO_M),
        CircularAperture(
            state_prep_start + (19.6 + 0.375 + 9.625) * IN_TO_M,
            (1.75 / 2) * IN_TO_M,
        ),
        RectangularAperture(lens_stop + 0.82 + 0.1, 0.03, 0.03),
        RectangularAperture(interaction_stop + 1.01 + 0.001, 0.03, 0.03),
    )
    # Keep these named endpoints explicit: they document the section geometry
    # retained from the source script and guard accidental edits to its planes.
    assert state_prep_stop > state_prep_start and detection_stop > detection_start
    return detection_stop, apertures


def draw_source(count: int, generator: torch.Generator, dtype: torch.dtype) -> torch.Tensor:
    """Sample the legacy 2D Gaussian source and independent Gaussian velocities."""
    samples = torch.randn((count, 6), generator=generator, dtype=dtype)
    samples[:, 0:2] *= SOURCE_SIGMA_M
    samples[:, 2] = 0.0
    for axis, mean, sigma in zip((3, 4, 5), MEAN_VELOCITY_M_S, VELOCITY_SIGMA_M_S):
        samples[:, axis] = samples[:, axis] * sigma + mean
    # z-as-independent-variable propagation requires positive forward speed.
    # The legacy time-domain propagator accepted the tiny negative-vz tail;
    # redraw just those samples from the same normal distribution, truncated at 0.
    while torch.any(samples[:, 5] <= 0):
        mask = samples[:, 5] <= 0
        samples[mask, 5] = (
            torch.randn((int(mask.sum()),), generator=generator, dtype=dtype)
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
    steps: int,
    device: torch.device,
) -> int:
    """Run one ensemble and return the count passing every aperture."""
    initial_state = source.to(device)
    forces = [Gravity((0.0, -9.81, 0.0))]
    if lens_length > 0:
        lens = BoreLimitedStarkQuadrupole(
            voltage=voltage,
            bore_radius=1.75 * IN_TO_M / 2,
            mass=TlF().mass,
        )
        forces.append(Segment(LENS_START_M, LENS_START_M + lens_length, lens))
    with torch.no_grad():
        result = propagate_z_hard(
            initial_state,
            detector_z,
            steps_per_m=steps,
            forces=forces,
            apertures=apertures,
            volumes=(
                (Bore(0.0, 0.0, LENS_START_M, LENS_START_M + lens_length, lens.bore_radius),)
                if lens_length > 0
                else ()
            ),
        )
    return int(result.final_state.shape[0])


def main() -> None:
    args = parse_args()
    device = torch.device(
        "cuda"
        if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    dtype = torch.float64
    rng = torch.Generator(device="cpu").manual_seed(args.seed)
    voltages = np.linspace(0.0, 30_000.0, args.voltage_points)
    lens_length = LENS_LENGTH_M
    reference_detector_z, reference_apertures = beamline(0.0)
    scan_detector_z, scan_apertures = beamline(lens_length)
    gains_by_repeat: list[np.ndarray] = []
    elapsed_start = time.perf_counter()

    print(
        f"device: {device}; particles/repeat: {args.particles}; repeats: {args.repeats}; "
        f"RK4 steps per metre: {args.steps_per_m}"
    )
    print(
        f"detector planes: no-lens reference z={reference_detector_z:.6f} m, "
        f"lens scan z={scan_detector_z:.6f} m; voltage points: {len(voltages)}"
    )
    for repeat in range(args.repeats):
        source = draw_source(args.particles, rng, dtype)
        # Match the legacy L=0 reference: one no-lens run, with V forced to 0.
        reference_count = simulate(
            source,
            0.0,
            0.0,
            detector_z=reference_detector_z,
            apertures=reference_apertures,
            steps=args.steps_per_m,
            device=device,
        )
        scan_counts = []
        for voltage in voltages:
            count = simulate(
                source,
                float(voltage),
                lens_length,
                detector_z=scan_detector_z,
                apertures=scan_apertures,
                steps=args.steps_per_m,
                device=device,
            )
            scan_counts.append(count)
            throughput = count / args.particles
            gain = count / reference_count if reference_count else math.nan
            print(
                f"repeat {repeat + 1}/{args.repeats}: V={voltage:7.1f} V "
                f"survivors={count:5d}/{args.particles} throughput={throughput:.5%} "
                f"gain={gain:.5g} (reference={reference_count})"
            )
        if reference_count:
            gains_by_repeat.append(np.asarray(scan_counts, dtype=float) / reference_count)
        else:
            print("warning: the no-lens reference had zero survivors; gain is undefined")

    if gains_by_repeat:
        gains = np.stack(gains_by_repeat)
        mean_gain = gains.mean(axis=0)
        standard_error = gains.std(axis=0, ddof=1) / math.sqrt(len(gains)) if len(gains) > 1 else np.zeros_like(mean_gain)
        print("\nmean gain relative to the no-lens reference:")
        for voltage, mean, error in zip(voltages, mean_gain, standard_error):
            print(f"  {voltage:7.1f} V  {mean:.6g} +/- {error:.3g}")
        if args.plot:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(8, 5))
            ax.errorbar(voltages, mean_gain, yerr=standard_error, marker="o", lw=2)
            ax.set(xlabel="Lens voltage [V]", ylabel="Gain relative to no lens")
            ax.set_yscale("log")
            ax.grid(True)
            fig.tight_layout()
            plt.show()
    print(f"elapsed: {time.perf_counter() - elapsed_start:.3f} s")


if __name__ == "__main__":
    main()
