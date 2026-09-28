# Integrator run status (2026-09-27)

The JSON files in this directory are raw benchmark records. Read each file's
configuration, timestamp, hardware, and dirty Git state before comparing it
with another run.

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
