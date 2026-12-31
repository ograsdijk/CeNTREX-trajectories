# Integrator run status (2026-09-27)

The JSON files in this directory are raw benchmark records. Read each file's
configuration, timestamp, hardware, and dirty Git state before comparing it
with another run.

## Current `steps_per_m` validation (2026-09-30)

The five `long-drift-1m-*.json` records, including the
`-chunk500k` and `-chunk1m` variants, compare one million particles on the
Ryzen 7 9800X3D and RTX 5070 Ti. They use the full `0.05–0.95 m` COMSOL-fit
EQL field, a separate `0.25–0.75 m` mechanical bore, gravity and
16 steps per metre. Each contains both full integration reports, raw timing
samples, chunk sizes, memory and parity errors. The 1 m and 10 m runs have
identical EQL step spacing and states at 1 m; the 1–10 m drift is analytic.
The [current benchmark report](../README.md#current-api-one-million-particles-1-m-versus-10-m-2026-09-30)
has the timing table and figure. Older files below used the previous global
`n_steps` setting; their step labels and timing records have not been changed.

The following exploratory runs are retained for traceability but **superseded**:

- `integrator-sweep-128-cpu-cuda-tilt-20260927.json`,
  `integrator-nearwall-128-cpu-20260927.json`, and
  `integrator-convergence-128-cpu-tilt-20260927.json` used a field evaluation
  radius equal to the mechanical bore radius. This created a discontinuous
  force exactly at contact and distorted coarse-step collision positions.
- `integrator-final-smoke.json` was an early small-batch smoke run before the
  buffered production setup was finalized.
- `inverse-smoke-corrected.json`, `inverse-gpu-scaling-1024.json`,
  `inverse-gpu-scaling-8192.json`, `inverse-cpu-scaling-8192.json`,
  `inverse-gpu-neartruth-8192.json`, and `inverse-gpu-fullfield-8192.json`
  preceded the 1 mm field evaluation guard. They are scaling and diagnostic
  runs, not the production inverse result.

Use `integrator-convergence-buffered-128-cpu-tilt-20260927.json`, the two
`integrator-throughput-*-10k-cpu-cuda-20260927.json` files, and
`inverse-full-potential-1000000-*-20260927.json` for the corrected model.
`inverse-full-potential-1000000-chunk16384-cuda-20260927.json` and
`inverse-full-potential-1000000-chunk16384-rk4-cuda-20260927.json` provide
the matched large-batch DOP853/RK4 comparison. Their respective
`inverse-full-potential-16384-preflight-cuda-20260927.json` and
`inverse-full-potential-16384-rk4-preflight-cuda-20260927.json` records check
GPU fit and memory before those full runs.
`inverse-full-potential-24576-preflight-cuda-20260927.json` and
`inverse-full-potential-1000000-chunk24576-cuda-20260927.json` extend the
DOP853 batch-size comparison to 24,576 particles with limited free VRAM.
`inverse-full-potential-cpu-chunk-sweep-98304-20260927.json` summarizes the
five `inverse-full-potential-cpu-98304-chunk*-preflight-20260927.json`
CPU runs on the same source and force model.
`inverse-full-potential-1000000-chunk24576-cpu-20260927.json` is the
million-particle CPU counterpart to the 24,576-chunk CUDA result. It includes
system available-memory and swap-I/O monitoring.
`inverse-full-potential-1000000-chunk49152-cpu-20260927.json` records the
larger and faster million-particle CPU configuration, also with memory and
swap monitoring.
The four `field-cutoffs-*-10k-*-20260927.json` records and
`adaptive-driver-32-cpu-cuda-20260927.json` also use the corrected model;
the adaptive record has a narrower, collision-free scope.
The explanatory comparisons are in [the benchmark guide](../README.md).

`laser-fit-convergence-cuda-20260928.json` records the fine-target DOP853
16/32-step synthetic inverse-fit comparison, including its DOP853/64 optimizer
baseline, DOP853/128 reference-grid check, independent-seed score, and hard
survivor/trace validation. Its candidate optimizers stopped above the strict
1e-9 gradient threshold, as recorded in the fit entries.

## Differentiable collision-location convergence

`collision-location-convergence-cpu.json` records the near-wall contact
convergence sweep from `../run_collision_location_convergence.py`; the matched
CUDA run is in `collision-location-convergence-cuda.json`. The final runs use
512 seeded outward-going rays, with initial radial clearance 3–5 mm, radial
speed 0.9–2.2 m/s, and longitudinal speed 120–180 m/s. They use the packaged
TlF full-potential COMSOL force, gravity, a 5 mrad tilted mechanical bore,
and event detection with eight Hermite probe intervals per step. The CPU fine
reference had 136 contacts: 28 at the bore entrance and 108 on the interior
side wall. Each record reports entrance and interior errors separately.

The maximum 3D contact-position errors versus fine RK4 references are:

| Device | Integrator | Steps | Same contact IDs | Max interior error | Median time |
| --- | --- | ---: | --- | ---: | ---: |
| CPU | RK4 | 16 | No | 9.31 mm | 0.20 s |
| CPU | RK4 | 32 | No | 7.65 mm | 0.34 s |
| CPU | RK4 | 64 | Yes | 286.9 µm | 0.65 s |
| CPU | RK4 | 128 | Yes | 0.44 µm | 1.26 s |
| CPU | RK4 | 256 | Yes | <0.01 µm | 2.38 s |
| CPU | DOP853 | 16 | Yes | 2.04 mm | 0.41 s |
| CPU | DOP853 | 32 | Yes | 155.5 µm | 0.72 s |
| CPU | DOP853 | 64 | Yes | 1.19 µm | 1.33 s |
| CPU | DOP853 | 128 | Yes | <0.01 µm | 2.58 s |
| CPU | DOP853 | 256 | Yes | <0.01 µm | 4.98 s |
| CUDA | RK4 | 32 | No | 7.65 mm | 1.10 s |
| CUDA | RK4 | 64 | Yes | 286.9 µm | 2.02 s |
| CUDA | RK4 | 128 | Yes | 0.44 µm | 3.85 s |
| CUDA | DOP853 | 32 | Yes | 155.5 µm | 2.19 s |
| CUDA | DOP853 | 64 | Yes | 1.19 µm | 4.13 s |
| CUDA | DOP853 | 128 | Yes | <0.01 µm | 7.63 s |

CPU forward-time entries are medians of three repeats; CUDA entries are one
timed repeat. The contact-error values agree between devices within the
reference refinement recorded below.

For this sample and a 25 µm maximum-position target, both RK4-128 and
DOP853-64 meet the observed target over the 108 interior contacts; RK4-128
is slightly faster on CPU and has a smaller measured maximum error. RK4 at
16/32 steps also changed which rays collided, so those contact coordinates
are not a sufficient accuracy check by themselves.

The maximum difference between the CPU 2,048- and 4,096-step RK4 references
was 0.023 µm overall and below 0.00001 µm for interior contacts. The CUDA
1,024-to-2,048-step reference difference was 0.046 µm overall. These values
give context for the reported errors but are not rigorous error bounds.
The corresponding current-API CPU command is
`python benchmarks/run_collision_location_convergence.py --device cpu --particles 512 --steps-per-m 16 32 64 128 256 --reference-steps-per-m 2048 4096 --repeats 3`.
For CUDA, use
`--device cuda --particles 512 --steps-per-m 32 64 128 --reference-steps-per-m 1024 2048 --repeats 1`.
The script accepts `--particles`, `--steps-per-m`, `--reference-steps-per-m`,
`--integrators`, `--tilt`, and `--seed` to extend the convergence sample.

`collision-location-throughput-cpu-10k.json` and
`collision-location-throughput-cuda-10k.json` record separate 10,000-ray
forward timing pilots using the same source distribution, with one warmup and
three timed repeats per method. In each run, RK4-128 and DOP853-64 had 2,938
contacts and identical rejected ID hashes. Median times were 3.30 s (RK4-128)
and 3.79 s (DOP853-64) on CPU, and 4.19 s and 4.26 s on CUDA. The CUDA
medians are close relative to sample variation, so these workload-specific
records do not establish a universal throughput ranking.
