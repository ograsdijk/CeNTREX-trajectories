"""Tensor-native fitted-field port of the COMSOL polynomial-lens example.

The fitted unit-voltage transverse potential coefficients, double-Richards
axial profile, source distribution, lens dimensions, and beamline distances
below are transcribed from ``Examples/CeNTREX lens test extended beamline
comsol field.ipynb`` (cells 8, 9, 11, and the scan helper in cell 18). The original notebook computes its
TlF mF=0 Stark curve from a separate Hamiltonian package. This standalone
example uses the package's shipped TlF Stark polynomial instead, so it needs
only this repository and PyTorch and has no data-specific paths.

Run from the repository root, for example:

    python Examples/differentiable/comsol_polynomial_lens.py --particles 10000 --steps 256 --device cpu

States use SI units in ``[x, y, z, vx, vy, vz]`` order. The propagation is
fully tensor based; discrete aperture/bore acceptance is reported alongside
the endpoint statistics.
"""

from __future__ import annotations

import argparse
import time

import torch

from centrex_trajectories.differentiable import (
    Bore,
    CircularAperture,
    DoubleRichardsProfile,
    Gravity,
    PolynomialElectrostaticLens,
    RectangularAperture,
    Segment,
    propagate_z,
)
from centrex_trajectories.particles import TlF


# Fitted unit-voltage potential_xy polynomial [V/V * m^-(i+j)],
# where entry [i, j] multiplies x**i * y**j. Notebook cell 9.
POTENTIAL_XY_COEFFICIENTS = [
    [0.00000000e00, 0.00000000e00, -1.85807316e-03, -3.68838654e-01, 9.05179603e01, 5.02802652e02, -2.33774653e05],
    [0.00000000e00, -4.01516882e03, -4.57787118e-02, -8.53726662e03, -9.44499189e03, 5.34213172e08, 2.04894221e07],
    [1.55556469e-02, -1.08269983e01, 4.98195718e02, 1.21401040e05, -6.62042908e06, -2.00043668e08, 1.63384388e10],
    [4.95047018e-01, -8.94339785e03, 1.44796476e04, -1.69855041e09, -6.86084354e07, -6.47064425e09, -2.57901217e04],
    [-1.83341406e02, 4.73566410e04, 2.21617329e06, -3.02270553e08, -7.46259863e09, -1.14022371e05, -3.74750620e05],
    [-1.83757741e03, 5.34389645e08, -1.65987718e07, 6.46968544e09, -2.13239592e04, -1.31548209e02, -7.07835673e00],
    [2.78503072e05, -4.15374780e07, -1.08606156e09, -1.22530620e05, -2.91966193e06, -3.60532824e01, -5.51716726e02],
]

# Notebook cell 9: c1, c2, y0, dy, Q, B, nu.
DOUBLE_RICHARDS_PARAMETERS = (
    -0.2772285477882198,
    0.2772285477882198,
    0.0,
    1.0,
    0.17549989486349324,
    199.16917527732758,
    3.3589614392622846,
)

IN_TO_M = 25.4e-3
LENS_LENGTH = 0.6
LENS_RADIUS = 1.75 * IN_TO_M / 2
LENS_VOLTAGE = 28_000.0


class BoreLimitedForce:
    """Avoid evaluating the fitted field at already rejected off-bore states."""

    def __init__(self, force, radius: float):
        self.force = force
        self.radius = radius

    def acceleration(self, time, state):
        radial_distance = torch.linalg.vector_norm(state[:, :2], dim=1)
        in_bore = radial_distance < self.radius
        # The propagation API keeps collided particles in the batch. Their
        # subsequent states do not affect acceptance, and the high-order fit is
        # only valid near the lens axis. Evaluate a harmless on-axis state for
        # particles outside the bore, then set their lens force to zero.
        safe_xy = torch.where(in_bore[:, None], state[:, :2], torch.zeros_like(state[:, :2]))
        safe_state = torch.cat((safe_xy, state[:, 2:]), dim=1)
        acceleration = self.force.acceleration(time, safe_state)
        return torch.where(in_bore[:, None], acceleration, torch.zeros_like(acceleration))


def beamline_planes() -> dict[str, float]:
    """Return the notebook's source, lens, and detection plane locations."""
    four_k_stop = (1.75 + 0.25) * IN_TO_M
    forty_k_stop = four_k_stop + (1.25 + 0.25) * IN_TO_M
    bbexit_stop = forty_k_stop + (2.5 + 0.75) * IN_TO_M

    lens_chamber_length = (24 + 5 / 8) * IN_TO_M
    lens_start = bbexit_stop + 36 * IN_TO_M + (lens_chamber_length - LENS_LENGTH) / 2
    lens_stop = lens_start + LENS_LENGTH

    lens_reducer_flange = (3 + 1 / 8 + 7 / 8) * IN_TO_M
    nipple_length = 39 * IN_TO_M
    detector_base_z = (
        lens_stop
        + lens_reducer_flange
        + 3 * nipple_length
        + 10.5 * IN_TO_M
        + 5.25 * IN_TO_M
    )
    return {
        "four_k": 1.75 * IN_TO_M,
        "forty_k": four_k_stop + 1.25 * IN_TO_M,
        "beam_source_exit": forty_k_stop + 2.5 * IN_TO_M,
        # The notebook defines this plane from bbexit.stop, then adds the
        # chamber-centre distance and aperture offset.
        "rotational_cooling": bbexit_stop + (16 + 3 / 8 + 3.56) * IN_TO_M,
        "lens_start": lens_start,
        "lens_stop": lens_stop,
        # The Monte Carlo scan helper (not the initial illustrative section)
        # places the detection aperture one inch upstream of the laser plane.
        "detector_aperture": detector_base_z - 1.0 * IN_TO_M,
        "detector_stop": detector_base_z,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=10000, help="number of Monte Carlo particles (default: 10000)")
    parser.add_argument("--steps", type=int, default=256, help="RK4 steps across the full line (default: 256)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.particles < 1 or args.steps < 1:
        parser.error("--particles and --steps must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    dtype = torch.float64
    generator = torch.Generator(device="cpu").manual_seed(args.seed)

    # Source distribution from notebook cell 8/20: Gaussian positions and
    # transverse velocities, with a positive longitudinal velocity mean.
    sigma_xy = 0.25 * 25.4 / 5 * 3.8e-3
    count = args.particles
    source = torch.randn((count, 6), dtype=dtype, generator=generator)
    source[:, 0:2] *= sigma_xy
    source[:, 2] = 0.0
    source[:, 3:5] *= 39.4
    source[:, 5] = source[:, 5] * 16.0 + 184.0
    # Truncation is effectively never used with the notebook's mean/sigma;
    # redraw any non-forward samples to satisfy z-propagation's invariant.
    while torch.any(source[:, 5] <= 0):
        mask = source[:, 5] <= 0
        source[mask, 5] = torch.randn((int(mask.sum()),), dtype=dtype, generator=generator) * 16 + 184
    source = source.to(device)

    z = beamline_planes()
    lens_center_z = (z["lens_start"] + z["lens_stop"]) / 2
    axial_profile = DoubleRichardsProfile(*DOUBLE_RICHARDS_PARAMETERS)
    lens_force = PolynomialElectrostaticLens(
        LENS_VOLTAGE,
        torch.tensor(POTENTIAL_XY_COEFFICIENTS, dtype=dtype, device=device),
        TlF().mass,
        potential_z=lambda lens_z: axial_profile(lens_z - lens_center_z),
        stark_coefficients=None,  # shipped TlF Stark polynomial
        legacy_force="fast",  # matches the notebook's production force path
    )
    lens_force = BoreLimitedForce(lens_force, LENS_RADIUS)

    aperture_stages = (
        ("4K shield", CircularAperture(z["four_k"], 0.5 * IN_TO_M)),
        ("40K shield", CircularAperture(z["forty_k"], 0.5 * IN_TO_M)),
        ("beam source exit", CircularAperture(z["beam_source_exit"], 2.0 * IN_TO_M)),
        ("rotational cooling", CircularAperture(z["rotational_cooling"], 0.011)),
        ("detection", RectangularAperture(z["detector_aperture"], 13e-3, 3e-3)),
    )
    apertures = tuple(aperture for _, aperture in aperture_stages)
    bore = Bore(0.0, 0.0, z["lens_start"], z["lens_stop"], LENS_RADIUS)
    start = time.perf_counter()
    result = propagate_z(
        source,
        z["detector_stop"],
        n_steps=args.steps,
        forces=(
            Gravity((0.0, -9.81, 0.0)),
            Segment(z["lens_start"], z["lens_stop"], lens_force),
        ),
        apertures=apertures,
        volumes=(bore,),
        z_save=[aperture.z for aperture in apertures],
        smooth_width=1e-4,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start

    accepted = int(result.hard_survival.sum().item())
    endpoint = result.final_state
    tlf_speed = torch.linalg.vector_norm(endpoint[:, 3:6], dim=1)
    print(f"device: {device}; particles: {count}; RK4 steps: {args.steps}; elapsed: {elapsed:.3f} s")
    cumulative = torch.ones(count, dtype=torch.bool, device=device)
    print("cumulative hard aperture acceptance:")
    for name, aperture in aperture_stages:
        plane_index = torch.argmin(torch.abs(result.sampled_z - aperture.z))
        stage_state = result.sampled_states[plane_index]
        cumulative &= aperture.hard_acceptance(stage_state)
        stage_count = int(cumulative.sum().item())
        print(f"  through {name}: {stage_count}/{count} ({stage_count / count:.3%})")
    print(f"all-geometry survivors (apertures + finite lens bore): {accepted}/{count} ({accepted / count:.3%})")
    print(f"mean smooth survival weight: {result.smooth_survival.mean().item():.3e}")
    print(f"endpoint z: {endpoint[0, 2].item():.6f} m; mean flight time: {result.final_time.mean().item():.6f} s")
    if accepted:
        survivors = result.hard_survival
        print(
            f"survivor endpoint mean x/y: {endpoint[survivors, 0].mean().item() * 1e3:.3f} / "
            f"{endpoint[survivors, 1].mean().item() * 1e3:.3f} mm; "
            f"mean speed: {tlf_speed[survivors].mean().item():.2f} m/s; "
            f"mean vz: {endpoint[survivors, 5].mean().item():.2f} m/s"
        )
    else:
        print("survivor endpoint summary: no hard survivors in this Monte Carlo batch")


if __name__ == "__main__":
    main()
