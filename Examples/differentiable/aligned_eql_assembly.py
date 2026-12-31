"""A fitted EQL, aperture, and transport bore sharing one alignment.

Run from the repository root::

    python Examples/differentiable/aligned_eql_assembly.py --particles 256

The alignment shifts and tilts every component in the assembly. Gravity is
global and remains in lab coordinates. The report shows which intervals used
exact propagation and which used the fitted-field numerical integrator.
"""

from __future__ import annotations

import argparse

import torch

from centrex_trajectories.assembly import Alignment, Assembly, FittedPolynomialLens
from centrex_trajectories.lens_data import lens_coeffs_default
from centrex_trajectories.differentiable import (
    Bore,
    CircularAperture,
    DoubleRichardsProfile,
    Gravity,
    propagate_z_hard,
)
from centrex_trajectories.particles import TlF


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=256)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps-per-m", type=float, default=32.0)
    args = parser.parse_args()
    if args.particles < 1:
        parser.error("--particles must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available")

    device = torch.device(args.device)
    dtype = torch.float64
    profile = DoubleRichardsProfile(
        c1=-0.2772285477882198,
        c2=0.2772285477882198,
        y0=0.0,
        dy=1.0,
        Q=0.17549989486349324,
        B=199.16917527732758,
        nu=3.3589614392622846,
    )
    voltage = torch.tensor(30_000.0, device=device, dtype=dtype)
    eql = FittedPolynomialLens(
        voltage=voltage,
        potential_xy_coefficients=lens_coeffs_default,
        axial_profile=profile,
        field_start=0.05,
        field_stop=0.95,
        field_radius=0.023225,  # 1 mm field-evaluation guard
        bore_start=0.25,
        bore_stop=0.75,
        bore_radius=0.022225,  # mechanical collision radius
        mass=float(TlF().mass),
    )
    aligned_eql = Assembly(
        components=(
            eql,
            CircularAperture(z=0.10, radius=0.018),
            Bore(0.0, 0.0, 0.12, 0.22, 0.0042),
        ),
        alignment=Alignment(pivot_z=0.50, offset_y=0.0002, tilt_x=0.005),
    )

    generator = torch.Generator(device=device).manual_seed(20260926)
    initial = torch.empty((args.particles, 6), device=device, dtype=dtype)
    initial[:, :2] = torch.randn((args.particles, 2), generator=generator, device=device, dtype=dtype) * 0.001
    initial[:, 2] = 0.0
    initial[:, 3:5] = torch.randn((args.particles, 2), generator=generator, device=device, dtype=dtype) * 0.5
    initial[:, 5] = 120.0 + torch.rand((args.particles,), generator=generator, device=device, dtype=dtype) * 60.0

    result = propagate_z_hard(
        initial,
        z_stop=1.0,
        components=(Gravity((0.0, -9.81, 0.0)), aligned_eql),
        z_save=(0.25, 0.75),
        integrator="dop853",
        steps_per_m=args.steps_per_m,
        collision_detection="events",
    )
    print(f"launched: {args.particles}; survived: {len(result.particle_ids)}")
    print(result.integration_report.to_markdown())


if __name__ == "__main__":
    main()
