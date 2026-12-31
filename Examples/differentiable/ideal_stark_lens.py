"""Propagate a TlF beam through an ideal Stark quadrupole with PyTorch.

The setup follows the legacy ``Examples/EQL test.ipynb`` example: a point
source at z=0, Gaussian transverse velocities, a 30 kV / 1.75-inch-bore lens
from z=1.0 to 1.6 m, and a detector plane at z=5 m. Unlike the notebook's
zero-gravity run, this example includes gravity from source to detector. The
differentiable model uses the ideal TlF Stark polynomial, not a measured COMSOL
field map.

Run from the repository root, for example::

    python Examples/differentiable/ideal_stark_lens.py --device cpu
    python Examples/differentiable/ideal_stark_lens.py --device cuda

PyTorch is an optional dependency (``pip install '.[differentiable]'``).
"""

from __future__ import annotations

import argparse

import torch

from centrex_trajectories.differentiable import (
    Bore,
    CircularAperture,
    Gravity,
    Segment,
    StarkQuadrupole,
    propagate_z,
    propagate_z_hard,
)
from centrex_trajectories.particles import TlF


IN_TO_M = 2.54e-2
LENS_START_M = 1.0
LENS_LENGTH_M = 0.6
LENS_STOP_M = LENS_START_M + LENS_LENGTH_M
DETECTOR_Z_M = 5.0
VOLTAGE_V = 30_000.0
BORE_RADIUS_M = 1.75 / 2 * IN_TO_M
SOURCE_APERTURE_Z_M = LENS_START_M - 1e-3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--particles", type=int, default=4096)
    parser.add_argument("--steps-per-m", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--smooth-width", type=float, default=1e-3, metavar="M")
    args = parser.parse_args()
    if args.particles < 1 or args.steps_per_m < 1:
        parser.error("--particles and --steps-per-m must be positive")
    if args.smooth_width <= 0:
        parser.error("--smooth-width must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    return args


def main() -> None:
    args = parse_args()
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)
    dtype = torch.float64
    generator = torch.Generator(device="cpu").manual_seed(args.seed)

    # Legacy EQL test source: x=y=0, vz=200 m/s, and independent Gaussian
    # transverse velocities with sigma=57 m/s.
    transverse_velocity = torch.randn(
        (args.particles, 2), generator=generator, dtype=dtype
    ) * 57.0
    source_state = torch.zeros((args.particles, 6), dtype=dtype)
    source_state[:, 3:5] = transverse_velocity
    source_state[:, 5] = 200.0
    source_z = torch.full((args.particles,), SOURCE_APERTURE_Z_M, dtype=dtype)
    source_time = source_z / 200.0
    gravity_y = -9.80665
    source_state[:, 0] = transverse_velocity[:, 0] * source_time
    source_state[:, 1] = transverse_velocity[:, 1] * source_time + 0.5 * gravity_y * source_time.square()
    source_state[:, 2] = source_z
    source_state[:, 4] += gravity_y * source_time
    entrance_crossings = torch.linalg.vector_norm(source_state[:, :2], dim=1) <= BORE_RADIUS_M
    entrance_count = int(entrance_crossings.sum().item())
    # Particles intercepted by the source aperture cannot enter the lens.
    # Remove them before applying the ideal field model, which is only intended
    # inside the bore and becomes unphysical for arbitrarily distant rays.
    initial_state = source_state[entrance_crossings].to(device)

    voltage = torch.tensor(VOLTAGE_V, dtype=dtype, device=device, requires_grad=True)
    lens = StarkQuadrupole(
        voltage=voltage,
        bore_radius=BORE_RADIUS_M,
        mass=TlF().mass,
    )
    source_aperture = CircularAperture(SOURCE_APERTURE_Z_M, BORE_RADIUS_M)
    lens_bore = Bore(
        x=0.0,
        y=0.0,
        start=LENS_START_M,
        stop=LENS_STOP_M,
        radius=BORE_RADIUS_M,
    )
    result = propagate_z(
        initial_state,
        DETECTOR_Z_M,
        steps_per_m=args.steps_per_m,
        forces=(Gravity(), Segment(LENS_START_M, LENS_STOP_M, lens)),
        apertures=(source_aperture,),
        volumes=(lens_bore,),
        z_save=(LENS_START_M, LENS_STOP_M, DETECTOR_Z_M),
        smooth_width=args.smooth_width,
    )

    with torch.no_grad():
        physical_result = propagate_z_hard(
            initial_state,
            DETECTOR_Z_M,
            steps_per_m=args.steps_per_m,
            forces=(Gravity(), Segment(LENS_START_M, LENS_STOP_M, lens)),
            apertures=(source_aperture,),
            volumes=(lens_bore,),
        )
    hard_count = physical_result.final_state.shape[0]

    # This smooth acceptance objective keeps gradients informative near the
    # source aperture and cylindrical bore boundary. Hard counts are discrete.
    if entrance_count:
        soft_survival_fraction = (entrance_count / args.particles) * result.smooth_survival.mean()
    else:
        # Keep the zero-acceptance edge case runnable and its zero derivative
        # connected to the selected force parameter.
        soft_survival_fraction = voltage * 0.0
    (voltage_gradient,) = torch.autograd.grad(soft_survival_fraction, voltage)

    print(f"device: {device}")
    print(f"particles emitted: {args.particles}")
    print(
        f"integrated to detector plane z={DETECTOR_Z_M:.3f} m: "
        f"{entrance_count}/{entrance_count} source-aperture crossers"
    )
    print(
        f"passed source aperture at z={SOURCE_APERTURE_Z_M:.3f} m: "
        f"{entrance_count}/{args.particles} ({entrance_count / args.particles:.1%})"
    )
    print(
        f"hard survivors through source aperture and lens bore: "
        f"{hard_count}/{args.particles} ({hard_count / args.particles:.1%})"
    )
    print(f"mean smooth survival: {soft_survival_fraction.item():.6f}")
    print(
        "d(mean smooth survival)/d(lens voltage): "
        f"{voltage_gradient.item():.6e} per volt"
    )
    print(
        f"lens: {VOLTAGE_V / 1e3:.1f} kV, ideal Stark quadrupole, "
        f"length {LENS_LENGTH_M:.3f} m, bore radius {BORE_RADIUS_M * 1e3:.3f} mm; "
        f"RK4 steps/m {args.steps_per_m}"
    )


if __name__ == "__main__":
    main()
