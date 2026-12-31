# Propagation benchmarks

## Executive summary

The tables and figures in this section are historical measurements from the
1 m beamline before the `steps_per_m` API change. Their `/16`, `/32`, etc.
labels are the old whole-beamline step targets; they must not be read as newly
measured 16 or 32 steps per metre. The new long-drift validation appears below.

These measurements answer two different performance questions. **Hard-forward
propagation** transports particles through the full-potential COMSOL polynomial
lens with gravity and collision rejection under `torch.no_grad()`; it does not
retain a gradient graph. **Differentiable inverse fitting** retains a graph for
each replay chunk and evaluates gradients. A 500,000-particle hard-forward
chunk fitting on the GPU does **not** imply a 500,000-particle inverse-fit chunk
will fit. The measured million-particle GPU inverse fit used 24,576-particle
chunks; the newer 100,000-particle L-BFGS screen used 4,096-particle chunks.

| Question | Measured result on this machine | Scope |
| --- | --- | --- |
| Which device is faster for production hard-forward lens transport? | CUDA was 5.68× faster for 1m near-wall RK4/128 contact propagation (CPU 113.570 s, CUDA 20.013 s) and 6.50× faster for 1m typical-beam DOP853/16 signal propagation (CPU 60.253 s, CUDA 9.266 s). | Fastest tested chunks: CPU 500k in both cases; CUDA 1m for contact and 500k for signal. One warmup and three timed repeats. |
| Which tested solver is fastest for detector signal? | DOP853/16 was fastest on both devices; DOP853/32 reduced the inverse-fit trace error but cost more. | DOP853/16 differed by two summed hard trace counts in the separate 10k accuracy sample. |
| Which tested settings are dependable for grazing contacts? | RK4/256 found a fine-confirmed contact missed by RK4/128 in a 100k near-wall sample; DOP853/64 missed two fine-confirmed contacts in a 1m near-wall sample. | Contact-coordinate accuracy comes from a separate 10k high-resolution sample plus targeted refinement of disputed rays, not a full 1m high-resolution reference. |
| Which device is faster for inverse modeling? | For the one-million-particle DOP853/16 two-update fit, the optimizer phase took 520.08 s on CPU and 301.39 s on CUDA (1.73× GPU speedup). A separate fixed-parameter loss-and-gradient screen gave 1.77× for DOP853/16 and 1.23× for DOP853/32. | The two-update fit did not establish convergence. The fixed-parameter screen did not run an optimizer. These timings exclude synthetic-target generation and validation. |
| Does generating initial states on CUDA help? | At 1m, direct Torch CUDA generation took 1.26 ms versus 57.1 ms for NumPy CPU generation. Full CUDA generation plus hard propagation took 9.37 s versus 9.51 s with NumPy generation and transfer. | The full-run repeat ranges overlap and the two generators use different random streams. The large generation-only gain yields a small end-to-end difference for this lens workload. |

**Initial-state location matters.** Earlier hard-forward sweeps generated
source states with NumPy in system RAM and copied each chunk to CUDA inside the
timed pass. The earlier inverse fits moved the whole source to CUDA once before
optimizer timing. The new `--source-generator torch` option draws source states
directly on CUDA and keeps them there; the separate source benchmark below
measures generation, transfer, and complete hard-forward runs.

### One-million-particle EQL timings

All times below are for one million launched particles in float64 on a Ryzen 7
9800X3D (61.6 GiB usable RAM) and RTX 5070 Ti (15.9 GiB VRAM). The chunk after
each time is the **fastest tested**, not a proven optimum. GPU speedup divides
the listed CPU time by the listed GPU time; the devices may use different chunk
sizes. Hard-forward times include CPU-to-GPU chunk transfers but exclude source
generation. Reusing a propagated result for several laser heights does not
repeat the propagation.

**Beamline and integration behind these tables.** Particles start at `z=0`
and are propagated to the `z=1.00 m` detector plane. All three workloads use
the packaged TlF COMSOL-fit polynomial electrostatic lens (sixth-order
transverse polynomial and fitted double-Richards axial profile) with the
**full scalar-potential force**, nominal **30 kV** voltage, and global gravity
`(0, -9.81, 0) m/s²`. The mechanical lens bore runs from `z=0.25` to
`0.75 m` (**0.50 m long**) with a **22.225 mm radius**. Its fitted fringe field
is evaluated over approximately `z=0.05–0.95 m` along the beamline axis, with
a 1 mm radial field-evaluation guard outside the mechanical bore. The full
force includes longitudinal acceleration in the fringes. The guard extends
the field model's evaluation domain; it does not widen the collision bore.
Propagation outside the active
fringe-field interval uses exact constant-acceleration motion under gravity;
the listed RK4 or DOP853 scheme integrates the active field interval. The
`/16`, `/32`, etc. are the dimensionless `n_steps` target across the full
`z=0–1 m` propagation: nominal longitudinal step sizes are 1 m / 16 = 62.5 mm,
1 m / 32 = 31.25 mm, and 1 m / 64 = 15.625 mm. The solver splits at beamline
boundaries and rounds up the number of steps within each interval, so the
actual number of numerical steps can differ from `n_steps`. They are
integration steps, not optimizer iterations. Hard collision checks use event
detection with eight Hermite probe intervals per numerical step.

**Step-count portability:** The historical `n_steps` setting derived nominal
`dz` from the entire source-to-detector distance. Keeping `/16` while moving
the detector from 1 m to 10 m would have changed nominal `dz` from 62.5 to
625 mm and coarsened the EQL integration. The current propagation API instead
uses `steps_per_m`: each numerical interval gets
`ceil(interval_length_m * steps_per_m)` steps. Exact constant-acceleration
intervals stay analytic. The `integration_report` on each result records the
actual method, step count and `dz` per interval.

### Current API: one million particles, 1 m versus 10 m (2026-09-30)

This validation uses the current `steps_per_m` API and the full-potential
30 kV TlF COMSOL-fit polynomial lens. Its numerical fringe field spans
`z=0.05–0.95 m`; the separate mechanical bore spans `0.25–0.75 m`, has a
22.225 mm radius, and has a 1 mm field-evaluation guard. Gravity is
`(0, -9.81, 0) m/s²`. The same million Gaussian-source particles are
propagated to 1 m and 10 m, with the latter also saved at 1 m. This is a
**dense, forward-only** `propagate_z` schedule/throughput check under
`torch.no_grad()`, with event collision checks; it does not time hard pruning,
laser binning, an inverse gradient, or source generation. The NumPy source is
placed on the compute device before timing. Each case used one warmup and two
timed repeats; times are the median for the *pair* of propagations.

| Device | Chunk size | Median pair time | Notes |
| --- | ---: | ---: | --- |
| CPU | 49,152 | 102.05 s | Fastest of two tested CPU chunks |
| CPU | 500,000 | 102.41 s | Larger RAM batch gave no measurable gain |
| CUDA | 32,768 | 60.26 s | Small batch underuses this GPU |
| CUDA | 500,000 | **16.95 s** | Fastest of three tested CUDA chunks; **6.02×** versus the listed fastest CPU case |
| CUDA | 1,000,000 | 17.86 s | Fits in the 15.9 GiB GPU; slightly slower than 500k |

Machine: Ryzen 7 9800X3D, 61.6 GiB usable RAM, RTX 5070 Ti, Windows 11,
PyTorch 2.11.0+cu128, float64. The full field is split at the bore endpoints:
DOP853 took 4 steps over `0.05–0.25 m` (`dz=50 mm`), 8 over `0.25–0.75 m`
(`dz=62.5 mm`), and 4 over `0.75–0.95 m` (`dz=50 mm`) **for both detector
distances**. The 1–10 m continuation was one exact gravity advance. All
million states saved at 1 m matched the short run exactly; the maximum error
against the analytic 1–10 m gravity trajectory was `4.44e-16` in each record.
The reported 6.02× is specific to this dense two-endpoint workload and the
listed chunks, not a replacement for the hard-forward or inverse-fit rows.

![Chunk throughput and unchanged EQL step sizes](figures/long-drift-step-density.png)

Raw records: [CPU 49,152](results/long-drift-1m-cpu-dop853-16-20260930.json),
[CPU 500,000](results/long-drift-1m-cpu-dop853-16-chunk500k-20260930.json),
[CUDA 32,768](results/long-drift-1m-cuda-dop853-16-20260930.json),
[CUDA 500,000](results/long-drift-1m-cuda-dop853-16-chunk500k-20260930.json),
and [CUDA 1,000,000](results/long-drift-1m-cuda-dop853-16-chunk1m-20260930.json).
Each contains the full integration reports, raw timings, parity errors,
settings, memory and environment. Run the
[`benchmark script`](run_long_drift_step_density.py) with `--million`,
`--device cpu` or `cuda`, `--steps-per-m 16`, and the desired `--chunk-size`;
[`plot_long_drift_step_density.py`](plot_long_drift_step_density.py) regenerates
the figure.

| Workload below | Other beamline elements and source | EQL/bore tilt | Observation |
| --- | --- | ---: | --- |
| Drop collisions | Circular aperture at `z=0.10 m`, radius 18 mm; centered Gaussian `x/y` source with 1 mm standard deviation, transverse velocity standard deviation 0.5 m/s, and `v_z` uniform over 120–180 m/s | 5 mrad | Hard survivors at `z=1.00 m`; propagation timing excludes laser binning |
| Record contacts | No entrance aperture; outward-going near-wall rays start 3–5 mm inside the lens bore, with radial speed 0.9–2.2 m/s and `v_z` 120–180 m/s | 5 mrad | First contact and survivor state; propagation timing excludes a detector trace |
| Inverse work | Circular aperture at `z=0.10 m`, radius 18 mm; **4.2 mm-radius transport bore at `z=0.12–0.22 m`**; mild Gaussian source as above | 0 mrad | Smooth laser-height/time-bin trace at `z=1.00 m`: five heights from −3 to 3 mm, 16 bins over 5–9 ms, 4 × 1 mm footprint |

The forward throughput cases have no separate upstream transport bore; the
inverse case includes one. For the tilted forward cases, the quoted field and
bore `z` limits are positions along the beamline axis.

The inverse fit starts at 31,042.5 V and fits voltage and source vertical
offset against a synthetic target generated at 30,000 V; the fixed-parameter
loss-and-gradient screen evaluates saved near-truth candidates. These
configuration differences mean the hard-forward and inverse row times should
not be compared as a solver-only speedup. The exact settings are saved in the
[signal](results/hard-throughput-1m-cuda-signal-20260929.json),
[contact](results/hard-throughput-1m-cuda-contact-20260929.json), and
[inverse fit](results/inverse-full-potential-1000000-chunk24576-cuda-20260927.json)
records.

**Drop collided rays; detector-signal workload.** This typical source has few
contacts. Collided rays do not contribute to the detector signal. One warmup
and three timed repeats were used; values are full-run medians.

| EQL integrator | CPU time / chunk | GPU time / chunk | GPU speedup |
| --- | ---: | ---: | ---: |
| RK4 / 64 | 73.084 s / 500k | 11.998 s / 500k | 6.09× |
| DOP853 / 16 | 60.253 s / 500k | 9.266 s / 500k | 6.50× |
| DOP853 / 32 | 108.974 s / 500k | 16.412 s / 500k | 6.64× |

**Record contacts and drop collided rays.** This near-wall source exercises
first-contact detection. Contact information is retained while collided rays
are removed from subsequent transport and the detector signal. Timings use the
same repeat protocol as the detector-signal workload.

| EQL integrator | CPU time / chunk | GPU time / chunk | GPU speedup |
| --- | ---: | ---: | ---: |
| RK4 / 128 | 113.570 s / 500k | 20.013 s / 1m | 5.68× |
| RK4 / 256 | 222.798 s / 500k | 39.561 s / 1m | 5.63× |
| DOP853 / 64 | 155.176 s / 500k | 26.195 s / 1m | 5.92× |

DOP853/64 missed two fine-confirmed grazing contacts in this million-particle
case; choose a contact-accuracy setting based on the validation below.

**Differentiable inverse work.** The first row is the *optimizer phase only* of
the saved two-update Adam fit: it excludes synthetic-target generation,
gradient preflight, initial/final predictions, held-out validation, and hard
validation. The remaining rows time one fixed-parameter, two-pass loss and
gradient evaluation on the same million source rows; they are not complete
fits. The two-update fit itself did not establish optimizer convergence.

| EQL integrator | Timed work | CPU time / chunk | GPU time / chunk | GPU speedup |
| --- | --- | ---: | ---: | ---: |
| DOP853 / 16 | Two Adam updates | 520.08 s / 49,152 | 301.39 s / 24,576 | 1.73× |
| DOP853 / 16 | One loss + gradient | 235.22 s / 49,152 | 132.79 s / 24,576 | 1.77× |
| DOP853 / 32 | One loss + gradient | 430.63 s / 49,152 | 350.59 s / 16,384 | 1.23× |
| RK4 / 64 | Two Adam updates | Not measured | 572.81 s / 16,384 | — |

No matched CPU million-particle RK4/64 two-update fit or million-particle
DOP853/32 optimizer run was recorded. In the loss-and-gradient screen,
DOP853/32 at a 24,576-row GPU chunk took 366.73 s versus 350.59 s at 16,384;
49,152 was the largest CPU chunk tested. The fit and fixed-parameter screen
used different saved runs, so compare CPU and GPU only within each row. The
historical dense-row benchmark used a different force model and collision
policy; it is not mixed into these full-potential EQL tables.

`run_benchmarks.py` benchmarks the analytic NumPy drift reference and, when
available, `centrex_trajectories.differentiable.propagate_z` on CPU and optional
CUDA. It records forward and forward-plus-backward timings, a multiple-plane
crossing workload, numerical accuracy, retained input/output sizes, CUDA peak
allocation, seeds, environment, and Git revision/dirty paths. The harmonic case
runs the NumPy RK4 of `scipy_reference.py` and PyTorch `HarmonicForce` at
matching precision and step count, and checks both against the closed-form
solution. Timings include per-repeat samples as well as summary statistics.

The runner compares a SciPy RK45 per-particle ODE (`scipy_reference.py`) with the batched
TlF `StarkQuadrupole` model at 30 kV for a lens active from 0.25 to 0.75 m. The
SciPy baseline is explicitly split at the lens entrance and exit, and includes
the same free drifts on either side. It uses eight joblib workers by default,
matching a common lens-example setting; select another count with
`--scipy-cores`. Each device also measures a five-voltage scan from 15 to 45 kV.
The report includes crossing state and time errors relative to SciPy.

A separate polynomial-lens workload uses the COMSOL transverse polynomial and
fitted double-Richards axial profile from
`Examples/CeNTREX lens test extended beamline comsol field.ipynb`, plus a finite
cylindrical bore. Its SciPy side uses the eight-worker RK45 baseline and bore
collision event; the tensor side uses 256-step RK4 and volume checks. Accuracy
is computed on particles both solvers classify as survivors, and survival count
difference and disagreement particle IDs are reported. A separate near-wall
batch exercises bore rejection. The 10,000 particle run also records 512- and
1,024-step tensor results against the same SciPy endpoints.

Run from the repository root:

```powershell
python benchmarks/run_benchmarks.py --particles 1000 10000 --lens-particles 100 1000 `
  --polynomial-lens-particles 100 1000 10000 --polynomial-collision-particles 1000 `
  --large-particles 1000000 --large-harmonic-particles 100000 --cuda --scipy-cores 8 `
  --output benchmarks/results/local-run.json
```

The default runner does not claim speedups: it stores measurements for later
comparison. It records unavailable backends as skipped with the reason, and
does not synthesize missing results. Keep result records tied to the exact
revision and environment that produced them. The default workload uses float64
and 128 propagation steps; change these explicitly when testing other
precision/accuracy tradeoffs. Larger batches, such as one million particles,
can be requested with `--particles 1000000` when available memory permits.

## Gravity-inclusive analytic dispatch (2026-09-27)

[`run_gravity_dispatch_benchmark.py`](run_gravity_dispatch_benchmark.py) loads
the pre-change tensor propagator from Git revision `95e1c0b` and measures it
against the current worktree in separate processes. Both use the same seeded
float64 source, explicit global `Gravity()`, 128 nominal steps, eight fallback
collision probes, and output at 0.5 and 1 m. The scenarios are open drift, a
finite 4.2 mm bore, finite plate electrodes, and the packaged COMSOL-fit
polynomial lens with its transport and lens bores. CPU and CUDA, dense and
hard-pruned propagation, forward and forward-plus-backward are recorded where
the result files specify them. The 1m bore, plate, and lens records are
forward-only; the million-particle drift and smaller cases include gradients.
Each JSON contains raw repeat times, device/environment data, Git revision,
settings, survivor counts, and memory allocation for CUDA.

Selected median forward times from the RTX 5070 Ti / 16-logical-CPU Windows
run are below. These are workload-specific comparisons; the COMSOL lens still
uses RK4 through its nonlinear field.

| Scenario | Particles | Device / API | Before | After | Ratio |
| --- | ---: | --- | ---: | ---: | ---: |
| Gravity drift | 1m | CPU dense | 11.59 s | 0.079 s | 147× |
| Bore | 1m | CPU dense | 28.82 s | 4.07 s | 7.08× |
| Bore | 1m | CUDA dense | 1.96 s | 0.594 s | 3.30× |
| Bore | 1m | CUDA hard | 3.34 s | 0.164 s | 20.4× |
| Plates | 1m | CUDA dense | 2.31 s | 0.521 s | 4.43× |
| Plates | 1m | CUDA hard | 3.70 s | 0.047 s | 79.0× |
| COMSOL lens | 1m | CUDA dense | 12.19 s | 11.75 s | 1.04× |
| COMSOL lens | 1m | CUDA hard | 12.83 s | 11.68 s | 1.10× |

The 1m CPU dense drift forward-plus-backward time fell from 46.49 to 0.175 s,
with the gravity gradient agreeing to floating-point precision. At 100k in the
bore, CUDA dense forward-plus-backward fell from 0.798 to 0.138 s and survivor
counts matched. The 10k COMSOL lens gradient and survivor counts also matched;
its smaller forward gain was 1.09× on CUDA dense. The exploratory 1m CUDA
drift record used zero warmups and has an unstable first current sample, so it
is retained as raw data but excluded from this speedup table.

For the inverse-facing **smooth-survival** objective, the 100k CUDA bore
forward-plus-backward median fell from 0.984 to 0.136 s; its gravity gradient
agreed within 7×10⁻⁹ relative error. At 100k for plates, it fell from 10.879
to 0.202 s, but the gradient changed by 16.5% because the new continuous
margin detects plate contacts that finite probes missed. The new gradient is
also checked against a central finite difference in the test suite. New-only
million-particle smooth-survival medians were 0.788 s for the bore and 30.0 s
for plates on CUDA. The latter reached about 32 GB peak CUDA allocation and
needs chunking for practical inverse fits. These timings include the backward
pass through collision margins, unlike a final-position-only objective.

[`check_gravity_dispatch_parity.py`](check_gravity_dispatch_parity.py) compares
survivor **identities**, endpoint states/times, and first-hit kind, index,
time, and state. At 10k, all four scenarios have identical survivor IDs;
the largest survivor endpoint difference is 1.42×10⁻¹⁴ in state coordinates.
At 1m, bore and COMSOL-lens survivor IDs agree. Plate event detection finds 29 additional
real contacts that the former probes missed; dense and hard outputs agree on
their IDs. One such particle reaches the plate x face at z=0.5761 m while y
is 4.9967 mm from its center, just inside the 5 mm half-width. This is a
collision-accuracy change, so plate survivor counts differ intentionally.

Raw paired runs: [10k drift/bore baseline](results/gravity-dispatch-baseline-10k.json)
and [current](results/gravity-dispatch-current-10k.json),
[100k bore baseline](results/gravity-dispatch-baseline-100k-bore.json) and
[current](results/gravity-dispatch-current-100k-bore.json),
[1m drift baseline](results/gravity-dispatch-baseline-1m-drift.json) and
[current](results/gravity-dispatch-current-1m-drift.json),
[1m bore baseline](results/gravity-dispatch-baseline-1m-bore.json) and
[current](results/gravity-dispatch-current-1m-bore.json),
[10k lens baseline](results/gravity-dispatch-baseline-10k-lens.json) and
[current](results/gravity-dispatch-current-10k-lens.json),
[1m lens baseline](results/gravity-dispatch-baseline-1m-lens-cuda.json) and
[current](results/gravity-dispatch-current-1m-lens-cuda.json),
[10k/100k plates baseline](results/gravity-dispatch-baseline-plates-10k-100k.json)
and [current](results/gravity-dispatch-current-plates-10k-100k.json), and
[1m plates baseline](results/gravity-dispatch-baseline-1m-plates-cuda.json)
and [current](results/gravity-dispatch-current-1m-plates-cuda.json).
Smooth-survival records are [100k bore baseline](results/gravity-dispatch-baseline-100k-bore-smooth-cuda.json)
and [current](results/gravity-dispatch-current-100k-bore-smooth-cuda.json),
[100k plates baseline](results/gravity-dispatch-baseline-100k-plates-smooth-cuda.json)
and [current](results/gravity-dispatch-current-100k-plates-smooth-cuda.json),
[1m bore current](results/gravity-dispatch-current-1m-bore-smooth-cuda.json),
and [1m plates current](results/gravity-dispatch-current-1m-plates-smooth-cuda.json).
Identity/event validation records are
[10k CPU](results/gravity-dispatch-parity-10k-cpu.json),
[100k plates CPU](results/gravity-dispatch-parity-100k-plates.json), and
[1m plates CUDA](results/gravity-dispatch-parity-1m-plates-cuda.json), and
[1m bore/lens CUDA](results/gravity-dispatch-parity-1m-bore-lens-cuda.json).

Example reproduction commands from the repository root:

```powershell
.venv\Scripts\python.exe benchmarks/run_gravity_dispatch_benchmark.py `
  --implementation baseline --particles 1000000 --devices cuda `
  --scenarios bore --forward-only --warmups 1 --repeats 2 `
  --output benchmarks/results/gravity-baseline-local.json
.venv\Scripts\python.exe benchmarks/run_gravity_dispatch_benchmark.py `
  --implementation current --particles 1000000 --devices cuda `
  --scenarios bore --forward-only --warmups 1 --repeats 2 `
  --output benchmarks/results/gravity-current-local.json
```

## Measured run

The checked-in result is [windows-20260925.json](results/windows-20260925.json).
It records Windows 11, Python 3.13.9, PyTorch 2.11.0+cu128, an RTX 5070 Ti,
an AMD64 Family 26 Model 68 processor string, 16 logical CPUs, float64, two
warmups, and three timed repeats. The source project version is 0.5.0; the
environment still reports installed distribution metadata 0.4.1. The worktree
was dirty at revision `772c6f0`. The legacy SciPy runs used joblib's
`LokyBackend` with eight workers. `PropagationOptions` itself defaults to six.
The complete run was recorded at 2026-09-25 20:24 UTC; it had no skipped cases.

| Workload | CPU result | CUDA result | Accuracy / comparison |
| --- | ---: | ---: | --- |
| 100 TlF particles through 30 kV ideal Stark lens | 56.5 ms vs 64.7 ms legacy SciPy (1.14× faster) | 319 ms (4.93× slower than SciPy) | Max position difference: 0.84 nm |
| 1,000 particles through the ideal Stark lens | 87.1 ms vs 293 ms legacy SciPy (3.36× faster) | 378 ms (1.29× slower than SciPy) | Max position difference: 1.39 nm; max velocity difference: 0.153 µm/s |
| 100 particles through the COMSOL polynomial lens | 203 ms vs 109 ms legacy SciPy (1.86× slower) | 709 ms (6.49× slower than SciPy) | Max difference from default SciPy: 18.3 nm position; 2.97 µm/s velocity |
| 1,000 particles through the COMSOL polynomial lens | 316 ms vs 423 ms legacy SciPy (1.34× faster) | 683 ms (1.61× slower than SciPy) | Max difference from default SciPy: 52.9 nm position; 12.5 µm/s velocity |
| 10,000 particles through the COMSOL polynomial lens | 1.18 s vs 2.23 s legacy SciPy (1.89× faster) | 750 ms (2.97× faster than SciPy) | Max difference from default SciPy: 2.985 µm position; 0.636 mm/s velocity; see tolerance diagnostic below |
| 1,000 polynomial-lens near-wall particles | 317 ms tensor CPU vs 440 ms eight-worker SciPy (1.39× faster) | 699 ms tensor CUDA (1.59× slower than SciPy) | SciPy rejected 114; tensor rejected 116. Disagreement IDs 56 and 150; entry clearances 1.156 mm and 1.138 mm |
| 1,000,000 particle drift | 25.1 ms | 2.54 ms (9.87× faster than Torch CPU) | Zero reported error against analytic drift |
| 100,000 particle harmonic force | 889 ms vs 1.54 s existing NumPy RK4 (1.73× faster) | 271 ms (3.28× faster than Torch CPU) | Max analytic position error: 1.18×10⁻¹⁶ m |
| 10,000 particle harmonic force | 449 ms vs 70.7 ms existing NumPy RK4 (6.36× slower) | 207 ms (2.93× slower than NumPy) | Max analytic position error: 8.63×10⁻¹⁷ m |

For polynomial particle 3826, the 256-, 512-, and 1,024-step tensor results
converge to each other; their 256-step endpoint differs from default SciPy by
2.985 µm. A separate tight RK45 solve (`rtol=1e-10`, `atol=1e-12`) agrees with
the tensor 256-step endpoint within 1.21×10⁻¹¹ m and 1.69×10⁻⁹ m/s. This
identifies the default SciPy tolerance as the source of that outlier. The full
per-particle result and endpoint comparison are in
[polynomial-tolerance-diagnostic-20260925.json](results/polynomial-tolerance-diagnostic-20260925.json).
The full-batch 512/1,024-step timings are in `windows-20260925.json` under
`step_convergence_vs_legacy_scipy`: CPU 2.280/4.741 s and CUDA 1.474/3.042 s.
The one-particle tight-diagnostic timing includes first-use JIT compilation
and is provided for accuracy comparison only.

For the near-wall case, the tensor run rejected particles 56 and 150 while the
default-tolerance SciPy event solve retained them. Tensor sampled bore margins
were −0.85 µm and −19.9 µm for those IDs. A follow-up RK45 event solve at
`rtol=1e-10`, `atol=1e-12` detects wall collisions for both particles, matching
the tensor classification. Their lens-entry clearances are 1.156 mm and
1.138 mm. The default SciPy tolerance misses these two collisions in this
workload; the 2-of-1,000 count mismatch is recorded in
[polynomial-bore-event-diagnostic-20260925.json](results/polynomial-bore-event-diagnostic-20260925.json).

These timings use parallel SciPy workers and apply only to the recorded batch
sizes, models, and tolerances. They show that polynomial-lens CPU gains appear
at 1,000 particles in this setup, while the 100-particle polynomial and all
small-batch CUDA cases are slower. The harmonic CPU case at 10,000 particles is
also slower than the existing NumPy RK4. They are measurements for this run,
not general speed guarantees.

## Finite-wall crossing localization

`run_collision_event_benchmark.py` compares finite-volume `collision_detection="nodes"`
with `collision_detection="events"` and the legacy per-particle SciPy event
solver. Its exact regression uses `x(z)=4z(1-z)`, `vz=1 m/s`, and a cylindrical
bore of radius `0.5 m` over `0 <= z <= 1 m`. The trajectory leaves the bore at
`z=(1-sqrt(0.5))/2`, re-enters before the endpoint, and finishes inside. A
single-step node check therefore sees only clear endpoints; event mode must
report the first crossing and agree with the analytic state and SciPy event.
The runner also checks that dense and hard tensor propagation agree on the
survival mask.

A second exact parabola has a brief wall excursion centered at `z=0.47 m`.
The default eight probes per RK4 interval can miss this narrow excursion; the
runner compares eight and thirty-two probes to make the finite event-probe
resolution explicit. For performance, the runner reuses the seeded TlF-like
source, fitted COMSOL lens, early aperture, transport bore, and lens bore from
the pruning benchmark. It times mild and severe transmission
cases with node/event hard propagation on CPU and available CUDA. The legacy
SciPy CPU event baseline is recorded separately on the exact analytic
trajectory, where all solvers perform equivalent work. Each tensor pair uses
identical inputs and records survival-ID parity, rejection counts, raw timing
samples, solver settings, hardware/software versions, and Git status in the
result JSON.

Run the default stored workload from the repository root:

```powershell
python benchmarks/run_collision_event_benchmark.py `
  --output benchmarks/results/collision-events-windows.json
```

Use `--particles`, `--steps-per-m`, `--collision-substeps`, `--warmups`, and
`--repeats` to select another timing workload. Keep the recorded configuration
and machine metadata with each result; these measurements describe the tested
workload and do not imply a universal event-mode overhead.

### Measured run

Runs were collected on Windows 11, Python 3.13.9, NumPy 2.2.6, PyTorch
2.11.0+cu128, an NVIDIA RTX 5070 Ti, and a 16-logical-CPU AMD processor. Each
used float64, 128 RK4 steps, and eight event probes per step. The 10k run used
two warmups and three repeats; 100k and 1m used one warmup and two repeats.
All mild/severe CPU/CUDA pairs had identical node/event survivor IDs.

| Particles | Attrition | Survivors | CPU nodes (s) | CPU events (s) | CUDA nodes (s) | CUDA events (s) | CPU/CUDA, nodes / events |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | Severe | 1,271 | 0.301 | 0.515 | 0.624 | 1.430 | 0.48× / 0.36× |
| 10,000 | Mild | 9,971 | 0.987 | 1.555 | 0.616 | 1.270 | 1.60× / 1.22× |
| 100,000 | Severe | 12,127 | 1.091 | 1.688 | 0.679 | 1.453 | 1.61× / 1.16× |
| 100,000 | Mild | 99,615 | 3.977 | 5.631 | 1.279 | 2.178 | 3.11× / 2.59× |
| 1,000,000 | Severe | 120,422 | 4.936 | 7.141 | 1.341 | 2.406 | 3.68× / 2.97× |
| 1,000,000 | Mild | 996,222 | 45.839 | 70.690 | 8.661 | 12.427 | 5.29× / 5.69× |

Each timing is one full hard-forward propagation at the stated particle count.
Nodes and events are separate collision-detection modes. The final column
divides CPU time by CUDA time for the *same* mode; values below 1 mean CUDA
was slower. The former parenthetical ratios compared events with nodes on one
device and did not compare CPU with CUDA.

The raw samples and run metadata are in the [10k](results/collision-events-windows-20260926.json),
[100k](results/collision-events-100000-windows-20260926.json), and
[1m](results/collision-events-1000000-windows-20260926.json) records. At one
million particles, CUDA peak allocation reached 2.58 GB for mild event mode.

The analytic trajectory's first crossing is at `z=0.14644660940673 m` and
`t=0.14644660940673 s`. SciPy and tensor event mode both reject it; tensor
event mode reports `z=0.14644660941849 m` (1.18×10⁻¹¹ m error), while node mode
keeps it because both sampled endpoints are clear. The narrow excursion's
first crossing is at `z=0.45513729499721 m`: eight probes miss it and 32 probes
locate it within 4.9×10⁻¹⁴ m. This establishes the resolution limit: event
mode samples a finite number of interpolated positions, so sufficiently brief
excursions can still fall between probes. Dense 1,000-particle forward/backward
measurements use mean smooth survival as the objective and differentiate the
transport-bore radius. Node/event gradients are finite and agree at
33.745974 m⁻¹ on CPU and CUDA; the raw timings are included in each result.

### Million-particle comparison with parallel SciPy

`run_million_collision_vs_scipy.py` measures the existing seeded COMSOL-fit
lens workload with one million particles per severity. The severe and mild
cases use the same early aperture, transport bore, lens force, and lens bore as
the tensor event benchmark above. SciPy uses eight parallel RK45 workers for
the lens; force-free drift and the straight transport-bore check are exact and
vectorized. The lens force uses the same outside-bore guard as the tensor run.
It processes fixed-size chunks and retains survivor IDs rather than all SciPy
solver histories. The tensor reference is hard propagation with 128 nominal
RK4 steps and eight event probes. Runs were on the same Windows machine and
used two timed repeats each, but were collected in separate sessions.

| One-million-particle case | SciPy, 8 workers | Tensor CPU events | Tensor CUDA events | Survivors |
| --- | ---: | ---: | ---: | ---: |
| Severe early loss | 20.70 s | 7.14 s (2.90× faster) | 2.41 s (8.60× faster) | 120,422 |
| Mild loss | 130.44 s | 70.69 s (1.85× faster) | 12.43 s (10.50× faster) | 996,222 |

SciPy and tensor survivor-ID hashes match exactly in both cases. The severe
case loses 853,832 particles at the aperture and 25,746 at the transport
bore. The mild case loses 3,778 at the transport bore. Neither case hits the
lens bore, so these measurements test full beamline attrition and the cost of
checking the lens wall, but not many lens-wall event localizations. SciPy uses
adaptive RK45 with `rtol=atol=1e-7`; tensor propagation uses fixed-step RK4.

Raw SciPy samples and run metadata are in [severe](results/million-collision-scipy-severe-windows-20260926.json)
and [mild](results/million-collision-scipy-mild-windows-20260926.json); the
[tensor reference](results/collision-events-1000000-windows-20260926.json)
contains its CPU/CUDA samples and metadata. To rerun a case from the repository
root, use:

```powershell
python benchmarks/run_million_collision_vs_scipy.py --particles 1000000 `
  --severities severe --chunk-size 10000 --workers 8 --repeats 2 `
  --output benchmarks/results/million-collision-scipy-severe-local.json
```

Use `--severities mild` for the low-attrition case.

### Small-batch event diagnostic versus parallel SciPy

`run_current_collision_vs_scipy.py` runs the same COMSOL-fit polynomial lens,
finite lens bore, initial particles, and 0–1.5 m propagation through the legacy
eight-worker SciPy RK45 solver and the current dense and hard-pruned tensor
propagators with eight event probes. It uses float64, 256 nominal RK4 steps,
two warmups, and three timed repeats. Run it from the repository root with:

```powershell
python benchmarks/run_current_collision_vs_scipy.py `
  --output benchmarks/results/current-collision-vs-scipy-local.json
```

The [2026-09-26 record](results/current-collision-vs-scipy-windows-20260926.json)
stores raw timings, model and input settings, survivor comparisons, hardware,
versions, and Git revision. Medians below are seconds; ratios use SciPy time
divided by tensor time.

| Input | SciPy, 8 workers | Tensor CPU dense / hard | Tensor CUDA dense / hard | Survivors, SciPy / tensor |
| --- | ---: | ---: | ---: | ---: |
| 1,000, half near wall | 0.430 | 0.500 (0.86×) / 0.617 (0.70×) | 1.175 (0.37×) / 1.739 (0.25×) | 886 / 884 |
| 10,000, common source | 2.389 | 1.636 (1.46×) / 1.713 (1.39×) | 1.280 (1.87×) / 2.661 (0.90×) | 10,000 / 10,000 |

In the near-wall batch, default-tolerance SciPy missed two wall hits detected
by the tensor solver; the earlier tight-tolerance SciPy diagnostic confirmed
those hits. Dense and hard tensor survival IDs agree in both batches. The
10,000-particle batch had no hits, so it measures bore-check and compaction
overhead with many active particles. SciPy uses adaptive RK45 steps and the
tensor path uses fixed RK4 steps, so the ratio also reflects different
integration work and tolerances. These small batches are diagnostic and do not
represent the usual million-particle run.

## Million-particle synthetic inverse fit

[`Examples/inverse/production_scale_laser_fit.py`](../Examples/inverse/production_scale_laser_fit.py)
reuses the pruning benchmark's seeded TlF source, early aperture, finite
transport bore, and COMSOL-fit polynomial lens with a finite lens bore. It
generates synthetic laser height/time counts at 1 m, then fits the source's
vertical offset and the lens voltage. The target and fit replay the same
source particles; a separate seed checks the fitted smooth trace. Dense
propagation applies smooth survival weights in the differentiable objective.
Hard-pruned propagation separately checks survivor counts and the hard laser
trace. This is a synthetic, noiseless recovery test, not a fit to measured
laser scans.

The two-pass objective first sums detached traces over all chunks, then
recomputes each chunk's propagation graph to accumulate its exact contribution
to the gradient of the full trace loss. It retains one chunk's graph at a
time. A 1,024-particle preflight compares its gradients with a single-batch
graph and centered finite differences for both fitted parameters. The
[10k warm-start record](results/inverse-10000-convergence-20260926.json)
contains 15 Adam updates from −0.3 mm and 24 kV; its fitted 0.780 mm and
31.04 kV were used to initialize the
[million-particle record](results/inverse-1000000-mild-cuda-20260926.json).

The million-particle run used Windows 11, Python 3.13.9, PyTorch
2.11.0+cu128, an RTX 5070 Ti, float64, 128 RK4 steps, eight collision probes
per step, 62 chunks of at most 16,384 particles, mild attrition, and two Adam
updates at learning rate 0.02. The target parameters were 0.700 mm and
30,000 V; the fit reached 0.741 mm and 29,906 V. Trace counts were measured
at five heights from −3 to 3 mm in 16 time bins over 5–9 ms.

| Measured quantity | Result |
| --- | ---: |
| Full-trace mean-square loss, initial → final | 21.411 → 0.226 |
| Training relative trace L2 error, initial → final | 6.410% → 0.658% |
| Independent-seed relative smooth-trace error | 0.655% |
| Hard-trace relative error | 0.723% |
| Hard survivors, truth / fitted | 992,562 / 992,054 |
| Two-pass gradient objectives | 220.95 s and 222.88 s |
| End-to-end run, including targets and validation | 978.17 s (16.30 min) |
| Peak CUDA allocated / reserved | 7.98 / 9.46 GB |
| Process peak resident memory | 1.94 GB |

The preflight centered-difference relative errors were 3.17×10⁻⁸ for source
offset and 6.77×10⁻⁷ for voltage ratio; chunked and single-batch gradients
also passed their recorded parity thresholds. The hard survivor difference is
508 out of one million launched particles. The result record includes trace
arrays, seeds, settings, raw stage times, hardware, software, and Git state.
The 10k record was created before the runner corrected its project versus
installed distribution version labels; the million-particle record reports
project 0.5.0 and installed distribution 0.4.1 correctly.

Rerun the one-metre setup with the current `steps_per_m` API from the
repository root. This is a new run; the saved historical timing above used
the former whole-beamline `--steps` setting:

```powershell
python Examples/inverse/production_scale_laser_fit.py --particles 1000000 `
  --chunk-size 16384 --steps-per-m 128 --iterations 2 --device cuda `
  --severity mild --learning-rate 0.02 --initial-y-offset-mm 0.78 `
  --initial-voltage-ratio 1.03475 --gradient-check-particles 1024 `
  --held-out-seed 20260927 --hard-validation `
  --output benchmarks/results/inverse-1000000-mild-cuda-local.json
```

Reduce `--chunk-size` if GPU memory is smaller; the complete million-particle
CPU inverse run was not benchmarked. Two updates demonstrate recovery from
the warm start but do not establish optimizer convergence or performance on
experimental data.

### Fit sensitivity to integrator resolution

[`run_laser_fit_convergence.py`](run_laser_fit_convergence.py) measures how
integration choices change the recovered source offset and lens voltage. It
creates one noiseless smooth-trace target with a fine DOP853 integration on a
fixed seeded source ensemble. Each candidate fit uses that same target and
source; a fine-grid fit from each matching start supplies the optimizer
baseline. The saved record includes fitted parameters, parameter deltas from
the fine-grid fit, trace residuals, optimizer closure history and stopping
diagnostics. A hard-propagation check at truth parameters reports survivor
count differences and hard laser-trace residuals on a seeded prefix.

The [saved CUDA run](results/laser-fit-convergence-cuda-20260928.json) used
256 mild-severity source rows, one start at the planted parameters, DOP853/64
as its fit target and baseline, and 12 maximum L-BFGS iterations. DOP853/128
truth traces differed from DOP853/64 by only 5.2×10⁻⁸ relative L2, checking
that the reference target was already stable. The fit results were:

| Candidate fit | Offset error vs truth | Voltage error vs truth | Relative trace error vs DOP853/64 target | Final gradient norm |
| --- | ---: | ---: | ---: | ---: |
| DOP853, 16 steps | −0.000069 mm | +0.173 V | 5.28×10⁻⁵ | 9.09×10⁻⁶ |
| DOP853, 32 steps | −0.0000028 mm | +0.075 V | 1.65×10⁻⁶ | 4.79×10⁻⁹ |

The fine baseline started at the planted parameters, so it had zero residual
and gradient by construction. DOP853/32 greatly reduced the fit residual and
parameter shift relative to DOP853/16. Neither candidate met the configured
1×10⁻⁹ gradient tolerance; treat the values as near-truth fits with recorded
optimizer residual, not a proof of full optimizer convergence. The independent
128-row seed had relative trace errors of 2.09×10⁻⁵ and 7.64×10⁻⁶ when each
recovered parameter pair was rescored at DOP853/64. In the hard check, both
tested step counts retained the same 127 of 128 rows and the hard trace arrays
matched.
The saved run compares DOP853 resolutions; pass additional `--cases` entries
to compare other methods on the same source and fine target.

Reproduce the saved comparison from the repository root:

```powershell
python benchmarks/run_laser_fit_convergence.py --device cuda `
  --particles 256 --chunk-size 256 --cases dop853:16 dop853:32 `
  --reference-steps 64 --reference-sensitivity-steps 128 --max-iterations 12 `
  --starts 0.7 1.0 --hard-validation-particles 128 --held-out-particles 128 `
  --output benchmarks/results/laser-fit-convergence-local.json
```

Add optimizer starts with repeated `--starts Y_MM VOLTAGE_RATIO` options; add
cases such as `rk4:64` to include another integration method. Pass zero to
`--hard-validation-particles` or `--held-out-particles` to omit those checks.
The runner atomically writes a checkpoint after each completed candidate and
fine-baseline fit. Re-run the same command with `--resume` to skip completed
fits after an interruption; resume checks the source, device, optimizer,
physics, and SHA-256 fingerprints of the runner and differentiable model files
before using an existing checkpoint. It records the exact CPU/GPU and memory
sizes, per-fit host peak RSS and minimum available RAM, CUDA allocation peaks,
raw closure timings, optimizer histories/stopping diagnostics, and trace arrays
alongside the Git state.

For a cross-device comparison, generate the reference target in one run and
pass its output JSON to the other device with `--target-from`. The runner checks
that source size, seed, physics, reference settings, and model fingerprints
match, then records the imported target's path and SHA-256. For example, run
the CUDA screen first, then add
`--target-from benchmarks/results/inverse-fit-screen-10k-cuda.json` to the
otherwise matched CPU command.

#### Matched 10,000-particle numerical preflight (2026-09-29)

The [CUDA record](results/laser-fit-convergence-10k-cuda-20260929.json) and
[CPU record](results/laser-fit-convergence-10k-cpu-20260929.json) use 10,000
mild-severity rows (seed 20260926), float64, the production full-potential
model, and the same displaced start: source offset 0.78 mm and voltage ratio
1.03475. The CUDA run generated the common target with DOP853/64 at the planted
0.70 mm and 30 kV parameters. The CPU run imported that target; its recorded
`target-from` SHA-256 is
`d7c8e44a48d47f39bb453cd2c01ea0dd511e19e0b8b55318c51a60e3ae195b56`, matching
the CUDA JSON. A DOP853/128 truth trace changed the target by 4.26×10⁻⁸
relative L2 (3.40×10⁻⁶ trace-count RMSE), providing a fine-grid sensitivity
check.

Every fit used L-BFGS with a strong-Wolfe line search, capped at 16 iterations.
All four reached the iteration cap with final gradient norms near 4.36×10⁻⁶,
above the configured 1×10⁻⁹ gradient tolerance, so report these as capped fits.
The fitted results were numerically the same on CPU and CUDA:

| Fit | Offset bias vs truth | Voltage bias vs truth | Relative trace L2 | Final loss | Optimizer elapsed, CUDA / CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| RK4, 64 steps | −3.30×10⁻⁶ mm | +0.164 V | 1.35×10⁻⁶ | 1.15×10⁻⁸ | 174.6 / 163.5 s |
| DOP853, 16 steps | −6.59×10⁻⁵ mm | +0.443 V | 2.59×10⁻⁵ | 4.26×10⁻⁶ | 116.8 / 110.3 s |
| DOP853, 32 steps | −3.04×10⁻⁶ mm | +0.0833 V | 7.20×10⁻⁷ | 3.30×10⁻⁹ | 212.2 / 199.0 s |
| Fine baseline, DOP853/64 | +3.84×10⁻⁹ mm | −2.62×10⁻⁶ V | 3.34×10⁻¹⁰ | 7.11×10⁻¹⁶ | 429.9 / 382.8 s |

The hard check at each fitted parameter pair used 1,000 rows: every candidate
and its fine-solver comparison retained 995 rows, with zero survivor-count or
trace difference. An independent 1,000-row held-out set (seed 20260927), scored
at fine resolution, had relative trace L2 of 1.10×10⁻⁵, 3.03×10⁻⁵, and
5.59×10⁻⁶ for RK4/64, DOP853/16, and DOP853/32 respectively. These checks
support the observed numerical agreement on this seeded synthetic workload;
they do not establish performance or fit quality for experimental data.

CUDA peak allocated memory was 4.56, 3.28, 5.91, and 11.36 GB for the three
candidates and fine baseline. Peak host fit RSS was 2.03, 2.00, 2.10, and
2.41 GB on the CUDA run, and 5.75, 5.47, 7.22, and 13.31 GB on CPU. CPU fit
times were about 6% lower for the three candidates and 11% lower for the fine
baseline in this 10,000-row run; this small-N result does not predict the
relative performance at larger batch sizes. The 10k run checks matched targets,
CPU/CUDA numerical agreement, and solver-resolution sensitivity; it is not a
production CPU/GPU speed benchmark.

Reproduce from the repository root, creating the CUDA target first and using
that saved target for the matched CPU run:

```powershell
python benchmarks/run_laser_fit_convergence.py --device cuda --particles 10000 --chunk-size 8192 --seed 20260926 --severity mild --cases rk4:64 dop853:16 dop853:32 --reference-integrator dop853 --reference-steps 64 --reference-sensitivity-steps 128 --max-iterations 16 --starts 0.78 1.03475 --hard-validation-particles 1000 --held-out-particles 1000 --output benchmarks/results/laser-fit-convergence-10k-cuda-20260929.json
python benchmarks/run_laser_fit_convergence.py --device cpu --particles 10000 --chunk-size 8192 --seed 20260926 --severity mild --cases rk4:64 dop853:16 dop853:32 --reference-integrator dop853 --reference-steps 64 --reference-sensitivity-steps 128 --max-iterations 16 --starts 0.78 1.03475 --hard-validation-particles 1000 --held-out-particles 1000 --target-from benchmarks/results/laser-fit-convergence-10k-cuda-20260929.json --output benchmarks/results/laser-fit-convergence-10k-cpu-20260929.json
```

#### 100,000-particle CUDA fit screen (2026-09-29)

The [completed record](results/laser-fit-convergence-100k-cuda-20260929.json)
fits 100,000 mild-severity rows (seed 20260926) in float64, using 4,096-row
chunks on an RTX 5070 Ti. It uses the full-potential model, gravity, a 1 mm
field-evaluation guard, zero lens tilt, and the same 5-height by 16-time-bin
smooth trace as the 10k screen. The target is generated at the planted 0.70 mm
and 30 kV parameters with DOP853/64; a DOP853/128 truth trace changes it by
4.24×10⁻⁸ relative L2 (3.32×10⁻⁵ trace-count RMSE). Each candidate starts from
0.78 mm and voltage ratio 1.03475 and uses L-BFGS with a strong-Wolfe line
search and a 16-iteration cap.

The completed record includes the fine DOP853/64 fit from the same displaced
start. Per-fit elapsed times below include the initial and final predictions
and optimizer step; the separate final-gradient diagnostic is excluded.

| Fit | Fitted offset | Fitted voltage | Final loss vs DOP853/64 target | Relative trace L2 | Per-fit elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| RK4/64 | 0.69999795 mm | 30,000.166 V | 8.92×10⁻⁹ | 1.21×10⁻⁶ | 2,232 s |
| DOP853/16 | 0.69996260 mm | 30,000.484 V | 3.31×10⁻⁶ | 2.33×10⁻⁵ | 1,449 s |
| DOP853/32 | 0.69999773 mm | 30,000.084 V | 2.59×10⁻⁹ | 6.51×10⁻⁷ | 2,582 s |
| Fine baseline, DOP853/64 | 0.70000000 mm | 30,000.000 V | 1.66×10⁻¹⁶ | 1.65×10⁻¹⁰ | 4,996 s |

All four report 15 iterations and 18 function evaluations. Their final
gradient norms are 1.81–1.93×10⁻⁶, above the configured 1×10⁻⁹ threshold;
the saved stop reason is `stopped_before_iteration_cap; inspect closure history
and tolerance_change`. The record does not show that the gradient tolerance
was met, and this stop reason does not establish why L-BFGS stopped. Candidate
offsets differ from the fine fit by −0.00205, −0.0374, and −0.00227 µm for
RK4/64, DOP853/16, and DOP853/32. Their voltage differences are +0.166, +0.484,
and +0.0843 V. Candidate peak CUDA allocation was 1.55–2.79 GiB;
the fine fit peaked at 5.36 GiB.

On the independent 10,000-row held-out source (seed 20260927), fine-resolution
relative trace L2 errors were 1.07×10⁻⁵, 3.12×10⁻⁵, and 5.42×10⁻⁶ for the three
candidates; the fine fit scored 1.74×10⁻¹⁰. In the 10,000-row hard check at each
fitted parameter pair, every candidate and its DOP853/64 comparison retained
9,932 rows. RK4/64 and DOP853/32 had identical hard binned traces to DOP853/64;
DOP853/16 differed by relative L2 0.144% despite the same survivor count. At
truth parameters, all methods also retained 9,932 rows and DOP853/16 had the
same 0.144% hard-trace difference. These checks describe this seeded synthetic
workload; the fits stopped above the configured gradient tolerance, and the
results do not establish fit quality for experimental data.

![Inverse fit accuracy versus optimizer time](figures/inverse_100000.png)

*100,000-particle differentiable L-BFGS screen. Candidate runs used CUDA with
4,096-row chunks; the matched CPU candidate fits also used 4,096-row chunks.
All candidates stopped before the 16-iteration cap without meeting the strict
gradient tolerance.*

Reproduce or resume the saved CUDA screen from the repository root with:

```powershell
python benchmarks/run_laser_fit_convergence.py --device cuda --particles 100000 --chunk-size 4096 --seed 20260926 --severity mild --cases rk4:64 dop853:16 dop853:32 --reference-integrator dop853 --reference-steps 64 --reference-sensitivity-steps 128 --max-iterations 16 --starts 0.78 1.03475 --hard-validation-particles 10000 --held-out-particles 10000 --output benchmarks/results/laser-fit-convergence-100k-cuda-20260929.json
```

Append `--resume` to continue the matching checkpoint after interruption.

#### Matched 100,000-particle CPU candidate fits (2026-09-29)

The [CPU candidate record](results/laser-fit-convergence-100k-cpu-20260929.json)
uses the saved CUDA DOP853/64 target and the same NumPy source rows, start,
4,096-row chunks, float64 physics, and 15-iteration/18-evaluation outcomes.
The table compares **optimizer elapsed time** for the identical three
candidate fits; source creation and shared target generation are outside it.

| Candidate | CPU optimizer (s) | CUDA optimizer (s) | CPU advantage | CPU final loss vs shared target |
| --- | ---: | ---: | ---: | ---: |
| RK4/64 | 1,841.4 | 2,232.3 | 1.21× | 8.92×10⁻⁹ |
| DOP853/16 | 1,242.8 | 1,449.2 | 1.17× | 3.31×10⁻⁶ |
| DOP853/32 | 1,939.0 | 2,581.8 | 1.33× | 2.59×10⁻⁹ |

Each CPU final loss agrees with the matching CUDA loss to the displayed
precision. These 100k timings favor CPU on this host for this 4,096-row
L-BFGS workload. The CPU runner checkpointed all three requested candidates,
then its optional DOP853/64 fine optimizer baseline was interrupted; its
status is `candidate_fits_complete`. The CPU record therefore has no separate
post-fit held-out or hard checks. The completed CUDA campaign above contains
those checks. The separate one-million-row loss-and-gradient measurements
below test the larger inverse workload directly.

```powershell
.venv\Scripts\python.exe -u benchmarks\run_laser_fit_convergence.py --device cpu --particles 100000 --chunk-size 4096 --dtype float64 --severity mild --seed 20260926 --cases rk4:64 dop853:16 dop853:32 --reference-integrator dop853 --reference-steps 64 --reference-sensitivity-steps 128 --starts 0.78 1.03475 --max-iterations 16 --hard-validation-particles 10000 --held-out-particles 10000 --target-from benchmarks\results\laser-fit-convergence-100k-cuda-20260929.json --output benchmarks\results\laser-fit-convergence-100k-cpu-20260929.json
```

#### One-million-particle out-of-sample transfer validation (2026-09-29)

The [transfer record](results/inverse-transfer-1000000-cuda-20260929.json)
scores the completed 100k CUDA fits without further optimization. It uses a
new mild-severity, float64 source ensemble with seed 20261001, independent of
the 100k training seed 20260926 and its 10k held-out seed 20260927. The source
is streamed in 24,576-particle chunks on the RTX 5070 Ti. One DOP853/64 trace
at the planted 0.70 mm and 30 kV parameters supplies the shared target over all
one million rows. Every fitted parameter pair is rescored with DOP853/64 to
measure transfer at a common resolution; each candidate is also evaluated at
its native fit resolution.

| Frozen 100k fit | Common DOP853/64 relative L2 | Native solver relative L2 |
| --- | ---: | ---: |
| RK4/64 | 1.057×10⁻⁵ | 1.229×10⁻⁶ |
| DOP853/16 | 3.102×10⁻⁵ | 2.387×10⁻⁵ |
| DOP853/32 | 5.371×10⁻⁶ | 6.670×10⁻⁷ |
| Fine-fit DOP853/64 | 1.688×10⁻¹⁰ | — |

The common-resolution score isolates fitted-parameter transfer against the
shared DOP853/64 truth trace. Native-resolution scores include both parameter
transfer and integration differences. The full run took 939.8 s. It spent
146.57 s generating the shared target; candidate common-resolution passes
took 146.76, 144.98, and 145.63 s for RK4/64, DOP853/16, and DOP853/32, and the
fine-fit pass took 145.84 s. Native candidate passes took 62.77, 42.28, and
76.02 s in the same method order.

On the 10,000-row refinement prefix, DOP853/128 changed the DOP853/64 trace by
4.27×10⁻⁸ relative L2 (3.36×10⁻⁶ trace-count RMSE). In the 10,000-row hard
check at each fixed fitted parameter pair, every candidate and its DOP853/64
comparison retained 9,938 rows; survivor counts and hard binned traces matched
exactly. These are forward scores on one independent synthetic source sample;
the validation does not run an optimizer or establish optimizer convergence,
and it does not establish fit quality for experimental data.

The host had 61.6 GiB RAM and the RTX 5070 Ti had 15.9 GiB VRAM. Peak sampled
process RSS was 1.54 GiB and peak PyTorch CUDA allocation was 0.088 GiB for
these no-gradient passes. CUDA allocation excludes the driver and context.

Reproduce the transfer validation from the repository root with:

```powershell
.venv\Scripts\python.exe -u benchmarks\run_inverse_transfer_validation.py --source-run benchmarks\results\laser-fit-convergence-100k-cuda-20260929.json --device cuda --seed 20261001 --particles 1000000 --chunk-size 24576 --refinement-particles 10000 --hard-validation-particles 10000 --output benchmarks\results\inverse-transfer-1000000-cuda-20260929.json
```

#### Matched one-million-particle loss and gradient (2026-09-30)

The [completed CPU/CUDA record](results/inverse-loss-gradient-1m-20260929.json)
times a single two-pass loss-and-gradient evaluation at fixed parameters from
the 100k fits. It reuses the saved one-million-row DOP853/64 truth target and
one identical NumPy-seeded source tensor on CPU and CUDA. Each case had zero
warmups and two timed repeats; the table gives their median. This is the
full-potential lens, gravity, smooth survival, and laser-height/time-bin
observable used by the fits above. Source generation and the one-time CUDA
transfer are outside the objective timings.

| Solver | CPU 24,576 (s) | CPU 49,152 (s) | CUDA 8,192 (s) | CUDA 16,384 (s) | CUDA 24,576 (s) | Fastest tested CUDA / CPU speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DOP853/16 | 289.0 | 235.2 | 370.3 | 191.7 | 132.8 | 1.77× |
| DOP853/32 | 518.2 | 430.6 | 671.3 | 350.6 | 366.7 | 1.23× |

The best CUDA chunk changes with solver resolution: 24,576 for DOP853/16 and
16,384 for DOP853/32. The smallest CUDA chunk was slower than either CPU
chunk for both methods. The maximum CUDA-versus-CPU relative loss difference
across the chunk sweep was 1.15×10⁻¹⁰; the maximum relative component-gradient
difference was 5.12×10⁻⁹. The one-time transfer of the 48 MB source tensor to
CUDA took 0.0054 s in this run. This benchmark measures one fixed-parameter
objective evaluation, not L-BFGS convergence or source generation. It shows
that CUDA gains from larger production batches even though the matched 100k
optimizer screen above favored CPU.

![Million-particle inverse loss and gradient by chunk size](figures/source-and-gradient/inverse-loss-gradient-dop853-32.png)

*One million identical source rows on CPU and CUDA, DOP853/32, full two-pass
loss and gradient. The dashed line marks the fastest tested CPU chunk
(49,152 rows, 430.6 s); every CUDA speedup label compares its time with that
CPU result. Thus 0.64× at the 8,192-row CUDA chunk means CUDA took longer
than the 49,152-row CPU run; no 8,192-row CPU case was tested.
[DOP853/16](figures/source-and-gradient/inverse-loss-gradient-dop853-16.png)
uses the same CPU reference chunk, 49,152. Ryzen 7 9800X3D, 61.6 GiB RAM,
RTX 5070 Ti, 15.9 GiB VRAM.*

![Million-particle inverse loss and gradient by chunk size, DOP853/16](figures/source-and-gradient/inverse-loss-gradient-dop853-16.png)

*DOP853/16 uses the same one-million-particle source and fastest-CPU reference:
49,152 rows, 235.2 s. CUDA at 8,192 rows runs at 0.64× the CPU rate (slower);
CUDA at 16,384 rows runs at 1.23× the CPU rate.*

```powershell
.venv\Scripts\python.exe -u benchmarks\run_inverse_loss_gradient_benchmark.py --devices cpu cuda --chunk-sizes-cpu 24576 49152 --chunk-sizes-cuda 8192 16384 24576 --parameter-labels dop853/16 dop853/32 --warmups 0 --repeats 2 --output benchmarks\results\inverse-loss-gradient-1m-20260929.json
```

#### CPU versus device-native CUDA source generation (2026-09-30)

The paired [CPU](results/source-generation-500k-1m-cpu-20260930.json) and
[CUDA](results/source-generation-500k-1m-cuda-20260930.json) records compare
NumPy source generation in system RAM with Torch draws directly on CUDA. Both
use seed 20260926, mild source distributions, float64, the full-potential
COMSOL-fit lens, gravity, DOP853/16, hard event collisions, and 500,000-row
propagation chunks. Each complete path includes source generation and a full
hard-forward pass; the NumPy-to-CUDA path includes chunk transfers. Times are
medians of three repeats after one warmup, synchronized around CUDA timings.

| Launched | NumPy CPU generation | Torch CUDA generation | NumPy source H2D only | CPU NumPy + forward | CUDA NumPy + forward | CUDA native + forward |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500k | 32.9 ms | 0.76 ms | 0.95 ms | 24.16 s | 4.66 s | 4.71 s |
| 1m | 57.1 ms | 1.26 ms | 1.98 ms | 47.43 s | 9.51 s | 9.37 s |

The 1m device-native source avoids copying the 48 MB initial-state tensor
from system RAM to CUDA. Only 24 aggregate source-statistic scalars return to
the host for the benchmark audit; the full GPU source remains on the device.
NumPy CPU and CUDA runs had identical hard survivor counts (996,235 at 1m),
while the different Torch stream yielded 996,176 survivors. The NumPy/CUDA
and Torch/CUDA full-run repeat ranges overlap at both sizes, so the measured
generation-only gain does not establish a reliable improvement in total lens
runtime. For simulations dominated by the lens propagation, the CUDA device
itself matters much more than where these source rows are generated.
An [initial CPU run](results/source-generation-500k-1m-cpu-initial-20260930.json)
before a documentation-only fit-script edit measured 53.13 s for the 1m
NumPy/CPU full path, versus 47.43 s in the matched-code rerun above. Both raw
records are retained to show the observed CPU run-to-run variation; the figure
and table use the CPU record with the same fit-script hash as the CUDA record.

```powershell
.venv\Scripts\python.exe -u benchmarks\run_source_generation_benchmark.py --particle-counts 500000 1000000 --chunk-size 500000 --warmups 1 --repeats 3 --seed 20260926 --severity mild --device cpu --dtype float64 --integrator dop853 --steps-per-m 16 --output benchmarks\results\source-generation-500k-1m-cpu-current.json
.venv\Scripts\python.exe -u benchmarks\run_source_generation_benchmark.py --particle-counts 500000 1000000 --chunk-size 500000 --warmups 1 --repeats 3 --seed 20260926 --severity mild --device cuda --dtype float64 --integrator dop853 --steps-per-m 16 --output benchmarks\results\source-generation-500k-1m-cuda-current.json
.venv\Scripts\python.exe benchmarks\plot_source_and_gradient_benchmarks.py --source-cpu-result benchmarks\results\source-generation-500k-1m-cpu-20260930.json --source-cuda-result benchmarks\results\source-generation-500k-1m-cuda-20260930.json --gradient-result benchmarks\results\inverse-loss-gradient-1m-20260929.json --cpu-name "AMD Ryzen 7 9800X3D (16 logical threads)" --output-dir benchmarks\figures\source-and-gradient
```

The [plot manifest](figures/source-and-gradient/plot-manifest.json) records
the input hashes, plot script hash, hardware-label override, and output paths.

![Source generation, transfer, and full propagation](figures/source-and-gradient/source-generation-transfer.png)

*500k and 1m source-generation, transfer, and full hard-forward timings. The
same source distributions use different NumPy and Torch random streams. The
figure labels the CPU, GPU, RAM, VRAM, and PyTorch version.*

The 1m production tradeoff figure combines the saved 10k accuracy records with
the completed 1m CPU/CUDA contact and signal timings:

```powershell
.venv\Scripts\python.exe benchmarks\plot_solver_tradeoffs.py `
  --accuracy benchmarks\results\collision-location-accuracy-typical-aperture-10000-cpu-20260928.json benchmarks\results\collision-location-accuracy-typical-interior_wall-10000-cpu-20260928.json benchmarks\results\collision-location-accuracy-typical-interior_wall-10000-cuda-20260928.json `
  --throughput benchmarks\results\hard-throughput-1m-cpu-contact-20260929.json benchmarks\results\hard-throughput-1m-cuda-contact-20260929.json benchmarks\results\hard-throughput-1m-cpu-signal-20260929.json benchmarks\results\hard-throughput-1m-cuda-signal-20260929.json `
  --production-tradeoff --production-particles 1000000 --output-dir benchmarks\figures
```

The inverse convergence figure uses the completed L-BFGS fit records; this
command writes `inverse_10000` and `inverse_100000` figures. The 1m transfer
measurements are preserved in the linked JSON record.

```powershell
.venv\Scripts\python.exe benchmarks\plot_solver_tradeoffs.py `
  --inverse benchmarks\results\laser-fit-convergence-10k-cuda-20260929.json benchmarks\results\laser-fit-convergence-10k-cpu-20260929.json benchmarks\results\laser-fit-convergence-100k-cuda-20260929.json `
  --output-dir benchmarks\figures
```

### Gravity-inclusive exact/RK4 rerun (2026-09-27)

The [million-particle rerun](results/inverse-gravity-1000000-mild-cuda-20260927.json)
uses the same source seed, scan bins, 62 chunks, warm start, and two Adam
updates as the preceding fit. It adds explicit global gravity
`(0, -9.81, 0) m/s²`. Transport outside the COMSOL-fit EQL segment at
`z=0.25–0.75 m` uses exact constant-acceleration steps, including analytic
finite-bore collision checks; the active lens segment uses RK4. The target and
fit both use this gravity-inclusive model. The 1,024-particle gradient
preflight and independent-seed and hard-survivor checks all passed.

| Measured quantity | Gravity-inclusive rerun |
| --- | ---: |
| Source vertical offset, truth / fitted | 0.700 / 0.741 mm |
| EQL voltage, truth / fitted | 30,000 / 29,906 V |
| Full-trace mean-square loss, initial → final | 21.254 → 0.227 |
| Training relative smooth-trace error, initial → final | 6.386% → 0.660% |
| Independent-seed relative smooth-trace error | 0.657% |
| Hard-trace relative error | 0.664% |
| Hard survivors, truth / fitted | 992,696 / 992,189 |
| Two-pass gradient objectives | 196.39 s and 197.01 s |
| End-to-end run, including target and validation | 855.65 s (14.26 min) |
| Peak CUDA allocated / reserved | 7.90 / 9.39 GB |

Chunked and single-batch preflight gradients agreed to floating-point
precision. For source height, a centered finite-difference step of 0.001 mm
crossed a collision-margin transition; refining it to 0.0001 mm reduced the
relative error against autograd to 5.81×10⁻¹⁰. The voltage-ratio check had
1.21×10⁻⁵ relative error at a step of 0.0001. The JSON keeps both source
height trials and all raw timings. An [exploratory 10k cold-start run](results/inverse-gravity-10000-convergence-cuda-20260927.json)
predates the refined preflight reporting and overshot after its best loss;
its final parameters were not used for this million-particle warm start.

The earlier no-gravity fit took 978.17 s, about 14% longer than this rerun.
Because gravity changes the generated target and collision history, that
end-to-end timing difference is not an isolated propagator speedup. The
matched gravity-inclusive before/after propagation benchmark above provides
that comparison; its nonlinear COMSOL-lens case improved only modestly.

Reproduce the rerun from the repository root:

```powershell
.venv\Scripts\python.exe Examples/inverse/production_scale_laser_fit.py `
  --particles 1000000 --chunk-size 16384 --steps-per-m 128 --iterations 2 `
  --device cuda --severity mild --learning-rate 0.02 `
  --initial-y-offset-mm 0.78 --initial-voltage-ratio 1.03475 `
  --gradient-check-particles 1024 --held-out-seed 20260927 `
  --hard-validation `
  --output benchmarks/results/inverse-gravity-1000000-mild-cuda-local.json
```

### Legacy API inverse-fit comparison

The old API was removed in 0.6.0. This script and `run_million_collision_vs_scipy.py`
need an environment with `centrex-trajectories==0.4.2`. The "legacy SciPy" timings in
this file were measured with the old API; `run_benchmarks.py` and
`run_collision_event_benchmark.py` now use the slower, independent
`scipy_reference.py`, so their SciPy timings are not comparable with those.

[`run_legacy_api_laser_fit.py`](run_legacy_api_laser_fit.py) fits the same two
parameters with the legacy per-particle SciPy RK45 solver, eight parallel
joblib workers, and bounded Powell optimization. It uses the same seeded
source, COMSOL-fit lens, aperture, bores, scan heights, footprints, and time
bins. Its physical rejection and laser bins are hard, whereas the
differentiable fit optimizes smooth survival and observation weights. The
legacy target is therefore generated by the legacy hard model. The two
objective losses are not directly comparable; the runner also scores the
saved tensor fit on the legacy hard target for an output-level comparison.

The [initial 10k run](results/inverse-legacy-api-10000-mild-20260926.json)
used 40 Powell evaluations in 58.51 s after worker warmup and recovered
0.633 mm / 29,923 V. A [narrower 10k refinement](results/inverse-legacy-api-10000-refined-mild-20260926.json)
used 60 more evaluations in 85.83 s and reached 0.699 mm / 29,999 V, with an
exact match to its finite, hard-binned training trace. Both runs reached their
evaluation caps. The [million-particle legacy run](results/inverse-legacy-api-1000000-mild-20260926.json)
was instead started at 0.780 mm / 31,042 V, the **same 10k warm start as the
differentiable million-particle run** to rounding (0.0000135 mm and 0.021 V),
to compare their full-scale refinement.
It used 25 Powell objective calls with bounds 0.6–0.9 mm and 0.95–1.08 times
30 kV. Powell again stopped at its evaluation cap; the saved result uses the
best point actually evaluated.

| Million-particle result | Differentiable CUDA fit | Legacy SciPy CPU fit |
| --- | ---: | ---: |
| Full-scale optimizer work | 2 two-pass gradient updates | 25 Powell objective evaluations |
| Optimizer time | 443.83 s | 3,608.03 s |
| Core fit: target + initial + optimizer + final | 640.45 s | 4,039.06 s |
| Whole recorded run, including target and checks | 978.17 s | 4,504.02 s |
| Final source offset; truth 0.700 mm | 0.741 mm | 0.643 mm |
| Final lens voltage; truth 30,000 V | 29,906 V | 30,002 V |
| Relative hard-trace error on legacy target | 0.722% | 0.477% |

Thus the recorded differentiable run was **6.31× faster for the core fit**
and **8.13× faster for its optimizer phase**, while the legacy fit achieved the
smaller hard-trace error at its higher evaluation budget. The recovered
parameter errors are mixed: the tensor fit was closer in source height and
the legacy fit was closer in voltage. Neither full-scale optimizer reported
convergence. The deterministic legacy target has zero loss at the known truth,
but Powell stopped after one iteration at a nonzero loss and a source offset
0.057 mm below truth. The legacy fit's independent-seed hard-trace error was 0.478%;
the tensor run recorded an independent-seed *smooth*-trace error of 0.655%,
which should not be compared directly to that hard metric. At the truth
parameters, legacy and tensor hard-trace counts differed by only one count
across all 80 height/time bins, and their hard survivor counts both equaled
992,562. This checks that the hard target is effectively the same beamline
observable across solvers.

The whole-run totals include different additional checks (gradient preflight
and tensor hard validation versus legacy external-fit scoring), so their
4.60× ratio is descriptive of these recorded scripts, not the core fit ratio.
This comparison changes both optimizer (gradient-based versus Powell) and
propagation backend (CUDA tensor versus parallel CPU SciPy), so it does not
isolate the speed gain due to differentiability alone.

The million legacy run's median objective evaluation took 144.39 s; its
separate target, initial baseline, final fit, tensor-fit scoring, and held-out
validation took 141.99, 136.09, 152.95, 152.24, and 312.66 s respectively.
The recorded main-process peak resident memory was 0.72 GB; that figure does
not include eight worker processes. The record contains every evaluated
parameter pair, objective, timing, survivor count, environment, and Git state.
Reproduce it from the repository root with:

```powershell
python benchmarks/run_legacy_api_laser_fit.py --particles 1000000 `
  --chunk-size 10000 --workers 8 --severity mild --max-evaluations 25 `
  --initial-y-offset-mm 0.780013496154406 `
  --initial-voltage-ratio 1.0347493039929666 `
  --y-bounds-mm 0.6 0.9 --voltage-ratio-bounds 0.95 1.08 `
  --score-y-offset-mm 0.7405156560635974 `
  --score-voltage-ratio 0.9968818938470453 `
  --held-out-seed 20260927 --progress `
  --output benchmarks/results/inverse-legacy-api-million-local.json
```

## Dense versus hard-pruned propagation

The checked-in pruning measurements below are historical: they were collected
before event mode became the default and used integration-node-only finite
volume checks. Their timings should not be compared directly with the current
event-mode results above. Set `collision_detection="nodes"` to reproduce that
collision-check policy.

`run_pruning_benchmark.py` compares `differentiable.propagate_z` with
`differentiable.propagate_z_hard` on identical seeded inputs. It uses the
packaged TlF COMSOL-fit polynomial lens at 30 kV, a circular aperture at
0.10 m, an upstream transport bore of radius 4.2 mm from 0.12 to 0.22 m, a
finite lens bore of radius 22.225 mm from 0.25 to 0.75 m, and a 1.0 m endpoint.
The severe case uses an 8 mm transverse source sigma and 4.5 mm aperture; the
mild case uses a 1 mm source sigma and 18 mm aperture. The fitted
field is wrapped in the same `BoreLimitedForce` guard used by the differentiable
COMSOL example: outside the lens bore, RK intermediate force evaluation uses
the on-axis field and returns zero acceleration. This keeps off-bore states
inside the polynomial model's valid domain in the dense reference. The source
distributions and guard are recorded in the JSON.
Both paths use 128 RK4 steps, float64, two warmups, and five timed repeats by
default; CUDA calls are synchronized around each timed interval. The default
particle counts are 10,000, 100,000, and 1,000,000, with CPU and CUDA included
when available.

The JSON stores raw repeat timings, active counts after the aperture and bore,
survivor ID hashes, exact survivor mask/ID parity, endpoint errors on accepted
particles, retained output size, CUDA peak allocation, and environment/Git
metadata. Per-run failures and unavailable devices are stored as skips. The
reported speedup is the dense median divided by the hard-pruned median for that
specific case and device. This runner does not currently include a matched
legacy SciPy timing: SciPy's adaptive event integration has different solver
work and event localization, so its timings would not isolate the pruning
change. The existing `run_benchmarks.py` separately records the 8-worker
polynomial lens reference.

Run a local subset or save a full record with:

```powershell
python benchmarks/run_pruning_benchmark.py --particles 10000 100000 1000000 --devices cpu cuda `
  --output benchmarks/results/pruning-run.json
```

### Measured run

The results were collected on 2026-09-26 with seed 20260926, Windows 11,
Python 3.13.9, PyTorch 2.11.0+cu128, an NVIDIA RTX 5070 Ti, and a 16-logical-CPU
AMD processor. All cases used float64 and 128 RK4 steps. The 10k and 100k runs
used two warmups and five repeats; the million-particle runs used one warmup
and three repeats to keep the CPU run practical. CPU timings are dense/pruned
medians in seconds; the factor is dense divided by pruned. No chunking was
used. Every case had equal survivor IDs/masks, equal sampled active counts, and
zero endpoint error for accepted particles.

| Particles / attrition | Accepted / input | CPU dense / pruned (factor) | CUDA dense / pruned (factor) |
| --- | ---: | ---: | ---: |
| 10,000 severe | 1,271 / 10,000 | 0.96 / 0.32 s (3.01×) | 0.60 / 0.56 s (1.07×) |
| 10,000 mild | 9,971 / 10,000 | 0.95 / 1.01 s (0.94×) | 0.65 / 0.63 s (1.02×) |
| 100,000 severe | 12,127 / 100,000 | 3.90 / 1.10 s (3.53×) | 1.16 / 0.67 s (1.74×) |
| 100,000 mild | 99,615 / 100,000 | 3.97 / 3.96 s (1.00×) | 1.18 / 1.19 s (0.99×) |
| 1,000,000 severe | 120,422 / 1,000,000 | 44.21 / 5.16 s (8.57×) | 9.21 / 1.33 s (6.94×) |
| 1,000,000 mild | 996,222 / 1,000,000 | 44.66 / 46.67 s (0.96×) | 9.66 / 9.74 s (0.99×) |

For the severe cases, the early aperture rejected 8,466, 85,253, and 853,832
particles at 10k, 100k, and 1m; the finite bores then rejected 263, 2,620, and
25,746. Mild cases had no early aperture rejections; their transport bore
rejected 29, 385, and 3,778 particles. At one million particles, retained
result storage was 379.6 MB dense versus 117.0 MB pruned for severe attrition,
and 379.6 MB versus 314.0 MB for mild attrition. CUDA peak allocated memory
was also recorded per backend in the JSON; the million-particle mild pruned
case peaked at 2.38 GB, versus 0.70 GB for severe pruning, because almost all
particles remained active.

The CPU sees clear gains at high severe attrition, while the 1m mild case is
about 4% slower when pruning. CUDA is near a tie for mild attrition and gains
strongly for severe attrition at 100k and 1m.
These are measurements for this workload and machine. The 8-worker adaptive
SciPy path is not included in this comparison because its event localization
and adaptive step counts do not isolate the compaction effect; the existing
benchmark runner records that separate reference.

The consolidated checked-in record is
[pruning-windows-20260926.json](results/pruning-windows-20260926.json). Raw
records are [10k](results/pruning-10000.json), [100k](results/pruning-100000.json),
[1m severe](results/pruning-1000000-severe.json), and
[1m mild](results/pruning-1000000-mild.json). Read the raw timings and result
metadata alongside the summary; compaction can cost more than it saves when
few particles are rejected.

## Corrected fitted lens and integration candidates

The fitted COMSOL lens's axial profile is about 0.9998 at the mechanical lens
ends (0.25 and 0.75 m). Treating those ends as field cutoffs removes the fringe
field. `run_integrator_accuracy_benchmark.py` therefore records the field
cutoffs separately from the mechanical bore, along with the profile value and
its first and second derivatives at each cutoff. It benchmarks the historical
`fast` force and the corrected `full_potential` force separately; their
timings are **not** a like-for-like speed comparison because they calculate
different physics.
The field polynomial is evaluated 1 mm beyond the physical bore as a numerical
guard for RK stage states. The bore still rejects particles at its original
22.225 mm radius. An earlier trial that stopped the force exactly at that wall
produced millimetre-scale contact-location errors for a grazing ray at coarse
step counts because a stage just outside the wall saw zero force.

The runner compares exact-gravity dispatch with fixed-step RK4, RK45, and
DOP853 in the active field. A separate forced-RK4 baseline integrates even
gravity-only drift numerically. It stores raw CPU/CUDA forward and backward
timings, hardware and Git state, fine-RK4 state/time and gradient errors,
survivor IDs, collision records, and detector histograms. Near-wall inputs
exercise lens collision localization without the earlier aperture removing
them. The standalone adaptive-driver measurements do not include collisions.
For million-particle timings, the runner streams configurable chunks and
stores the chunk count and peak allocation.

In the [buffered tilted-lens convergence run](results/integrator-convergence-buffered-128-cpu-tilt-20260927.json),
the 32-step DOP853 case matched survivor IDs and had at most 24 μm contact
position error on the 64-ray near-wall subset against 512-step RK4. The
64-step RK4 case had at most 82 μm contact position error. DOP853 at 16
steps met the nominal-beam state/time and trace thresholds, but its near-wall
contact error was about 0.60 mm, so use more steps when contact coordinates
matter. On the matched 10,000-particle full-potential workload, recorded
[RK4 CPU/CUDA timings](results/integrator-throughput-rk4-10k-cpu-cuda-20260927.json)
and [DOP853 timings](results/integrator-throughput-dop853-10k-cpu-cuda-20260927.json)
show that 64-step RK4 was faster at this chunk size: CPU dense forward 2.29
versus 3.01 s; CUDA dense forward 2.91 versus 4.86 s. DOP853 gave the better
near-wall accuracy at those settings. These comparisons use the same force,
tilt, field span, precision, and particle source; their step counts differ to
compare useful accuracy levels.

Time-domain velocity Verlet and fourth-order Runge-Kutta-Nyström steps were
compared with time-domain RK4 at a common z plane, for a
[1,024-particle CPU run](results/rkn-integrators-cpu-1024-20260927.json) and a
[CUDA run](results/rkn-integrators-cuda-1024-20260927.json) with approximately
matched force-call counts. RKN4 and RK4 had essentially identical errors and
runtimes, and Verlet was less accurate and slower, so these integrators were
removed before 0.6.0.

A plate geometry with a hand-written backward pass was compared with
`PlateElectrodes` in PyTorch
([CPU/CUDA results](results/plate-electrodes-profile-20260927.json)). At 100,000
particles it lowered the peak CUDA allocation from 3.53 to 3.20 GB (9%) and changed
the time for forward and backward from 0.304 to 0.317 s. It was removed before
0.6.0; for input on the CPU, the compiled code needs far less memory.

### Million-particle corrected inverse fit

The initial [CUDA run with 8,192-particle chunks](results/inverse-full-potential-1000000-cuda-20260927.json)
and matching [CPU run](results/inverse-full-potential-1000000-cpu-20260927.json)
use one million seeded TlF trajectories, the full scalar-potential force,
a 0.05–0.95 m fringe-field region, the 1 mm field evaluation guard, exact
gravity transport outside that region, and 16 fixed DOP853 steps per metre.
It fits source vertical offset and voltage to a synthetic laser-height/time
trace. It starts near truth to measure a full-scale refinement; two Adam
updates are not an optimizer-convergence claim. A 1,024-particle finite
difference gradient preflight passed.

On the RTX 5070 Ti, the smooth-trace loss fell from 29.677 to 0.283 after
two updates. The fitted offset was 0.7413 mm versus 0.7000 mm truth, and the
voltage was 29,904.8 V versus 30,000 V. The independent-seed smooth-trace
relative error was 0.680%, and the fitted hard trace differed from its
same-model hard target by 0.738%. Truth hard survival was 992,728 of one
million particles. The optimizer's two-pass evaluations took 388.39 and
388.66 s; target generation plus initial/final predictions and those updates
took 1,142.67 s. The full run, including gradient, held-out, and hard checks,
took 1,661.31 s. Peak CUDA allocation was 3.33 GB. All raw configuration,
traces, timings, memory, hardware, and Git state are in the linked JSON.
The CPU run recovered the same parameters and final loss to numerical
precision. Its full runtime was 2,029.33 s and its two optimizer passes took
1,025.52 s, versus 777.04 s on CUDA. This is a 1.22× full-run CUDA speedup
and 1.32× optimizer-pass speedup on this hardware and chunk size.
The earlier legacy SciPy and `fast` tensor runs used a different force model,
so their fit times and losses do not isolate an integrator speedup here.

The 8,192-particle batch size was a conservative GPU-memory choice, not a
measured limit. A [16,384-particle pilot](results/inverse-full-potential-16384-preflight-cuda-20260927.json)
fit on the RTX 5070 Ti. Repeating the [same million-particle DOP853 fit with
16,384-particle chunks](results/inverse-full-potential-1000000-chunk16384-cuda-20260927.json)
cut full runtime from 1,661.31 to 920.95 s (1.80× faster), while the loss,
parameters, and held-out trace agreed to numerical precision. Peak CUDA
allocation/reservation rose from 3.33/3.50 GB to 6.58/7.62 GB. This is a
matched batch-size comparison within the corrected model. The earlier
[855.65 s `fast`-force run](results/inverse-gravity-1000000-mild-cuda-20260927.json)
also used 16,384-particle chunks, but its truncated field and transverse-only
force make its runtime a different-physics comparison.

A [16,384-particle RK4 pilot](results/inverse-full-potential-16384-rk4-preflight-cuda-20260927.json)
also fit, with less GPU headroom. In the matched
[million-particle RK4 run](results/inverse-full-potential-1000000-chunk16384-rk4-cuda-20260927.json),
64-step RK4 took 1,244.01 s versus 920.95 s for 16-step DOP853, with
9.15/10.55 GB versus 6.58/7.62 GB peak CUDA allocation/reservation. Both
used identical source, force, field span, aperture, bores, optimizer setup,
validation, and chunk size. Their synthetic truth traces differed by
3.01e-5 relative L2, both truth hard-survivor counts were 992,728, and the
fitted parameters and held-out trace errors were nearly identical. DOP853
is therefore faster at these step counts for this inverse workload. The
small-batch comparison above used 32 DOP853 steps, which gave more precise
near-wall contact positions but ran slower than 64-step RK4. For accurate
contact coordinates, choose steps from the buffered near-wall convergence
record rather than relying on the 16-step inverse-fit setting.

A [24,576-particle pilot](results/inverse-full-potential-24576-preflight-cuda-20260927.json)
also fit. In the [matched million-particle run](results/inverse-full-potential-1000000-chunk24576-cuda-20260927.json),
41 chunks took 653.31 s versus 920.95 s for 62 chunks at 16,384 particles
(1.41× faster). The configurations differed only in chunk size/count; fitted
parameters and traces agreed to floating-point precision. Peak CUDA
allocation/reservation was 10.04/10.54 GB. Whole-device monitoring recorded
14,954 of 16,303 MiB used at peak, leaving 1,042 MiB free. Thus 24,576 is
a measured faster option on this machine when GPU memory availability is
similar; the 16,384 default leaves more room for other GPU use. A 32,768
chunk was not tested and should not be inferred to fit from total card capacity.

### CPU chunk-size sweep

The [CPU sweep summary](results/inverse-full-potential-cpu-chunk-sweep-98304-20260927.json)
compares the same 98,304 seeded particles with one Adam update, full-potential
DOP853 at 16 steps, held-out and hard validation, and chunk sizes from 8,192
to 49,152. Each [raw record](results/inverse-full-potential-cpu-98304-chunk24576-preflight-20260927.json)
stores its configuration, timings, and peak process RSS. All five sizes gave
the same fit to floating-point precision.

| CPU particles per chunk | Total time | Optimizer pass | Peak RSS |
| ---: | ---: | ---: | ---: |
| 8,192 | 139.97 s | 51.23 s | 4.37 GB |
| 16,384 | 115.16 s | 43.61 s | 7.93 GB |
| 24,576 | 97.05 s | 34.32 s | 11.64 GB |
| 32,768 | 93.11 s | 33.50 s | 15.24 GB |
| 49,152 | 69.20 s | 26.92 s | 21.25 GB |

The 32,768 case saved only 2.4% of optimizer time relative to 24,576 while
using 3.6 GB more process memory. The 49,152 case was substantially faster,
peaking at 21.25 GB process RSS with 8.73 GiB minimum available system RAM
and no swap I/O. The machine had 64 GB installed but about 28.5 GiB
available when the sweep began. The 24,576 full run below matches the GPU
chunk size for a direct hardware comparison; 49,152 is the fastest tested
CPU size.

The matched [million-particle CPU run at 24,576](results/inverse-full-potential-1000000-chunk24576-cpu-20260927.json)
took 1,284.31 s, versus 653.31 s for [CUDA at the same chunk size](results/inverse-full-potential-1000000-chunk24576-cuda-20260927.json):
CUDA was 1.97× faster overall and 2.18× faster across the two optimizer
passes. The configurations, fitted parameters, held-out traces, and hard
survivor counts agreed to numerical precision. The gradient check passed.
CPU peak process RSS was 11.89 GB, minimum available system memory was
12.11 GiB, and monitoring recorded no swap I/O. Compared with the earlier
8,192-chunk CPU result (2,029.33 s), the larger chunk reduced full runtime
by 1.58× on this machine.

The [million-particle CPU run at 49,152](results/inverse-full-potential-1000000-chunk49152-cpu-20260927.json)
used 21 chunks and took 946.88 s, 1.36× faster than CPU at 24,576 and
2.14× faster than the earlier CPU run at 8,192. Its two optimizer passes
took 520.08 s, versus 655.61 s at 24,576. Fitted parameters, traces, and
hard-survivor counts again agreed to floating-point precision. Peak process
RSS was 21.92 GB; available system RAM stayed above 8.26 GiB, with no
swap I/O. CUDA at its fastest tested 24,576 chunk size took 653.31 s, so
it was 1.45× faster than this faster CPU configuration. The 24,576-to-24,576
comparison above isolates device choice; this last ratio compares the
fastest measured chunk size on each device.

### Fringe cutoff and adaptive driver checks

The [field-cutoff runner](compare_field_cutoffs.py) replays the same 10,000
seeded rays through four field spans with the same physical bore, 1 mm force
guard, full-potential force, and 32-step DOP853 integration. It stores separate
[smooth CPU](results/field-cutoffs-smooth-10k-cpu-20260927.json),
[smooth CUDA](results/field-cutoffs-smooth-10k-cuda-20260927.json),
[hard CPU](results/field-cutoffs-hard-10k-cpu-20260927.json), and
[hard CUDA](results/field-cutoffs-hard-10k-cuda-20260927.json) records.
Against the 0–1 m field reference, 0.05–0.95 m and 0.10–0.90 m changed the
smooth trace by less than 0.001%; 0.25–0.75 m changed it by 9.59%. The hard
trace changed by 12.18% at 0.25–0.75 m; all four spans retained 9,935 rays
in this source. The CPU and CUDA trace metrics agreed. At this small batch
size, CPU forward runs were faster than CUDA, consistent with launch overhead;
the million-particle inverse measurement above gives the full-scale comparison.

The [standalone adaptive-driver run](results/adaptive-driver-32-cpu-cuda-20260927.json)
uses a 16-ray accuracy subset (from a 32-ray fixed-step case), a tilted
full-potential field, rtol 1e-7, atol 1e-9, and a 128-step RK4 reference.
Adaptive RK45 accepted/rejected 48/20 steps and DOP853 32/16, identically
on CPU and CUDA. Maximum position differences from the reference were
3.01e-10 m and 1.19e-9 m. These timings include only the standalone field
driver: it has no hard-collision or pruning integration and is not a
production throughput claim. Its controller uses the worst per-trajectory
scaled RMS error when choosing a shared step.

### Near-wall collision location

[`run_collision_location_convergence.py`](run_collision_location_convergence.py)
compares event-localized contact states for RK4 and DOP853 against fine RK4
references. It uses a seeded outward-going beamlet with 3–5 mm initial radial
clearance, 0.9–2.2 m/s transverse speed, the 5 mrad tilted bore, and the
packaged full-potential TlF lens. The 512-ray fine reference had 108 interior
side-wall contacts and 28 bore entrance contacts. CPU RK4-16/32 and CUDA
RK4-32 mismatched collision IDs; RK4-64 and higher and every tested DOP853
step count preserved IDs. Interior maximum contact errors were
287 µm for RK4-64, 0.44 µm for RK4-128, 155 µm for DOP853-32, and 1.19 µm
for DOP853-64 on both devices. At these step counts, CPU timings were 0.65,
1.26, 0.72, and 1.33 s; CUDA timings were 2.02, 3.85, 2.19, and 4.13 s,
respectively. For this sample, RK4-128 and DOP853-64 meet a 25 µm maximum
position target for interior contacts. The CPU 2,048-to-4,096-step reference
refinement changed the maximum position by 0.023 µm overall; CUDA's
1,024-to-2,048-step refinement changed it by 0.046 µm. These differences
estimate reference sensitivity, not rigorous error bounds. Check step choice
against the application's own near-wall source.

The matched [10k CPU](results/collision-location-throughput-cpu-10k.json) and
[CUDA](results/collision-location-throughput-cuda-10k.json) throughput runs
used one warmup and three timed repeats for each method. RK4-128 had median
times of 3.30 s on CPU (3.284–3.306 s samples) and 4.19 s on CUDA
(4.114–4.285 s). DOP853-64 took 3.79 s on CPU (3.745–3.852 s) and 4.26 s
on CUDA (4.240–4.263 s). Both rejected 2,938 rays and their rejected particle
IDs matched exactly on each device. DOP853 was about 15% slower on this CPU
batch. The CUDA medians differed by about 2%, and their sample ranges overlap,
so there is no robust CUDA throughput ranking here. Rerun the one-metre CPU
pilot with the current API using
`python benchmarks/run_collision_location_convergence.py --device cpu --particles 128 --throughput-particles 10000 --throughput-cases-per-m rk4:128 dop853:64 --throughput-warmups 1 --steps-per-m 64 --reference-steps-per-m 256 512 --repeats 3 --integrators rk4 --output benchmarks/results/collision-location-throughput-cpu-10k-new.json`.
Use `--device cuda` and the CUDA output path for the GPU run. Raw convergence records are in
[`collision-location-convergence-cpu.json`](results/collision-location-convergence-cpu.json)
and [`collision-location-convergence-cuda.json`](results/collision-location-convergence-cuda.json).
The corresponding current-API CPU convergence command is
`python benchmarks/run_collision_location_convergence.py --device cpu --particles 512 --steps-per-m 16 32 64 128 256 --reference-steps-per-m 2048 4096 --repeats 3`.
For CUDA, use
`--device cuda --particles 512 --steps-per-m 32 64 128 --reference-steps-per-m 1024 2048 --repeats 1`.

### Matched 10k contact accuracy and detector-trace checks (2026-09-28)

The [CPU diagnostic](results/collision-location-accuracy-typical-interior_wall-10000-cpu-20260928.json)
contains the original typical-beam run without an entrance aperture (labeled
`typical_no_aperture`) and the interior-wall stress run. The separate
[matched CPU typical run](results/collision-location-accuracy-typical-aperture-10000-cpu-20260928.json)
uses the production 18 mm aperture at z=0.10 m and records the detector trace.
The [CUDA run](results/collision-location-accuracy-typical-interior_wall-10000-cuda-20260928.json)
contains the aperture-matched typical beam plus the aperture-disabled
interior-wall beam. All runs use 10,000 seeded rays, RK4 references at 2,048
and 4,096 steps computed on CPU, and one pass per candidate. CUDA candidates
are compared to the shared CPU reference. The short
[CPU trace replay](results/collision-location-trace-replay-typical-10000-cpu-20260928.json)
supplies summed-count fields for the matched typical CPU record.

For the 10,000-ray interior-wall sample, 2,938 rays contact the lens bore.
CPU and CUDA report identical hit counts and the same collision-ID mismatch
counts and samples against the shared CPU references; their contact-position
error statistics agree to floating-point roundoff. The 2,048-to-4,096
reference refinement changed the largest interior contact position by
0.00016 µm. Candidate contact errors below are measured for shared hit IDs of
the same collision kind; collision-ID disagreements are listed separately.

| Method | Collision-ID differences | Interior contact p99 error | Maximum |
| --- | ---: | ---: | ---: |
| RK4 / 32 | 15 | 5,967 µm | 18,076 µm |
| RK4 / 64 | 3 | 274 µm | 3,594 µm |
| RK4 / 128 | 0 | 0.409 µm | 2.619 µm |
| RK4 / 256 | 0 | 0.0010 µm | 0.0113 µm |
| DOP853 / 16 | 4 | 1,370 µm | 5,406 µm |
| DOP853 / 32 | 2 | 74.3 µm | 911 µm |
| DOP853 / 64 | 0 | 1.557 µm | 21.75 µm |
| DOP853 / 128 | 0 | 0.0025 µm | 0.0277 µm |

The typical beam produced 4,653 summed hard laser counts in the RK4/4096
reference trace, with all 10,000 particles detected. This trace uses the
existing inverse adapter's five scan heights at -3, -1.5, 0, 1.5, and 3 mm,
5–9 ms divided into 16 time bins, and a 4×1 mm footprint. DOP853/16 differed
by -2 total counts, with relative trace L1/L2 errors of 0.043%/0.207%; RK4/32
differed by -7 counts, with 0.279%/0.602% relative L1/L2 errors. The binned
trace was identical to the reference for RK4/64 and finer and DOP853/32 and
finer. These detector traces are discrete counts, so exact binned agreement
does not imply identical trajectories. The interior-wall sample's detector
trace is reported separately and may be sparse; relative errors are null when
the reference trace is zero.

Reproduce the matched CPU typical run with:

```powershell
python benchmarks/run_collision_location_convergence.py --particles 10000 `
  --cases rk4:32 rk4:64 rk4:128 rk4:256 dop853:16 dop853:32 dop853:64 dop853:128 `
  --integrators rk4 dop853 --sources typical `
  --reference-steps 2048 4096 --device cpu --reference-device cpu --repeats 1 `
  --output benchmarks/results/collision-location-accuracy-typical-aperture-10000-cpu-rerun.json
```

For the CUDA combined run, use `--sources typical interior_wall --device cuda`
and a CUDA-specific output file. The original CPU diagnostic used
`--sources typical interior_wall` before the runner enabled the typical-beam
entrance aperture; do not treat its typical-beam trace as the matched
production aperture case. All JSON records include the
CPU model, installed memory, CUDA device and memory, driver version, solver
settings, source and aperture definitions, detector-trace configuration, raw
single-pass elapsed times, collision IDs, and contact/trace error summaries.

### One disputed 100k near-wall collision

The [targeted diagnostic](results/collision-dispute-near-wall-100k-cpu-20260928.json)
replays the four 100k CPU near-wall cases from the throughput pilot in the same
8,192-particle chunks. Each reproduced collision count and `(particle ID,
rejection kind)` digest exactly. RK4/128, DOP853/64, and DOP853/128 all reject
28,890 particles; RK4/256 rejects 28,891. The only differing particle is ID
17,313.

RK4/256 places this particle's interior wall contact at z=0.494499391748 m,
with a lens-frame radius equal to the 22.225 mm bore radius. The single-particle
fine runs all detect the same collision: RK4/512, /1024, /2048, and /4096, and
DOP853/256 and /512. RK4/2048 and /4096 contact positions differ by 1.45 nm;
DOP853/512 is about 1.03 nm from RK4/4096. RK4/256 is about 106 nm from that
refined location. This is a real, very grazing contact that the three coarser
candidate settings miss in the 100k batch. The extra RK4/256 rejection is the
more accurate classification for this particle, not a false positive.

Reproduce the full-batch ID replay and single-particle refinements with:

```powershell
python benchmarks/run_collision_dispute_diagnostic.py --device cpu `
  --particles 100000 --chunk-size 8192 --seed 20260927 `
  --output benchmarks/results/collision-dispute-near-wall-100k-cpu-20260928.json
```

### Hard-propagation throughput campaign

[`run_hard_throughput_sweep.py`](run_hard_throughput_sweep.py) measures the
production hard propagator on the packaged full-potential TlF COMSOL lens,
gravity, 1 mm field guard, tilted mechanical bore, and event-localized
collisions. It records the entire propagation time across all chunks, then
performs a separate untimed validation pass that counts survivors and hashes
sorted `(input particle ID, rejection kind)` pairs. That digest lets the
accuracy and timing campaigns check collision parity. Typical rays use the
18 mm entrance aperture; the near-wall beamlet disables that aperture so its
interior-bore contacts remain observable. The force model is constructed once
per case and reused across warmups and timed repeats.

The campaign progressed from a broad screen to larger matched runs:

1. At 100,000 particles, run one warmup and one timed repeat for the accuracy
survivors at conservative CPU and CUDA chunk sizes. The initial broad set is
RK4 at 64/128/256 steps and DOP853 at 16/32/64/128; RK4/32 is omitted because
the existing near-wall accuracy run found collision-ID mismatches. The
Use `--integrator-steps` to retain the methods selected from the matched
accuracy results.
2. At 500,000 particles, compare 100,000-, 250,000-, and 500,000-particle
   chunks for RK4/128, RK4/256, and DOP853/64 on typical and near-wall sources.
   The separate signal screen runs RK4/64, DOP853/16, and DOP853/32 at a
   500,000-particle chunk on the typical source. Both completed screens use
   three timed repeats; the full-batch results are summarized below.
3. At one million particles, compare 500,000- and 1,000,000-particle chunks
   with three timed repeats. RK4/128 is included as the collision-ID parity
   anchor. The completed CPU/CUDA contact and signal results are summarized
   below; this is a two-chunk confirmation, not a full Cartesian sweep.

Total particle count and chunk size are explicit independent settings. Run
CPU and CUDA commands separately when their safe chunk ranges differ. For
example, the broad 100k CPU pilot is:

```powershell
python benchmarks/run_hard_throughput_sweep.py --particles 100000 `
  --chunk-sizes 8192 --integrator-steps rk4:64 rk4:128 rk4:256 `
  dop853:16 dop853:32 dop853:64 dop853:128 --devices cpu `
  --sources typical near_wall --warmups 1 --repeats 1 `
  --output benchmarks/results/hard-throughput-100k-cpu-pilot.json
```

Use the same settings with `--devices cuda` and a GPU-safe chunk size for a
matched pilot. The completed 500k sweeps below compare 100,000-, 250,000-,
and 500,000-particle chunks with three repeats. At 1m, CPU contact and signal
runs are fastest with 500,000-particle chunks. CUDA contact is fastest with a
1,000,000-particle chunk, while CUDA signal remains fastest at 500,000.

Each raw JSON captures the exact CPU model, system memory, CUDA device name and
memory, NVIDIA driver when available, Python/PyTorch/CUDA/NumPy versions,
PyTorch intra-op and inter-op thread counts, seed, source definition, force
model, precision, geometry, integrator, step count, chunk size, raw timing
samples, sampled process RSS peaks, CUDA allocated-memory peaks, and collision
ID digest. The runner leaves PyTorch's thread settings unchanged and records
them so all methods in a process use the same configuration. CPU RSS sampling
uses `psutil` when installed; it also records minimum system-available memory
and swap I/O during each timed pass. CUDA memory reports PyTorch allocated
memory and does not include driver/context reservations.

Each completed source/device/integrator/chunk case is saved to an atomic
`<output>.checkpoint.json` file. If interrupted, rerun the identical command
with `--resume`; the runner checks settings and relevant code hashes before
skipping completed cases. It removes the checkpoint after writing the final
result JSON.

### Matched 100k CPU/CUDA chunk-size screen (2026-09-28/29)

The matched [CPU record](results/hard-throughput-100k-cpu-chunks-20260928.json)
and [CUDA record](results/hard-throughput-100k-cuda-chunks-20260929.json)
cover typical and near-wall sources, RK4/128 and /256, DOP853/64 and /128, and
chunk sizes 16,384, 32,768, 65,536, and 100,000. These are one-warmup,
one-repeat screening measurements, so the times are a shortlist rather than a
multi-repeat performance estimate. For every source and method, 100,000 was
the fastest tested chunk on both devices. The raw medians below are seconds in
the chunk order listed above.

| Source | Method | CPU seconds | CUDA seconds |
| --- | --- | --- | --- |
| Typical | RK4/128 | 27.449 / 25.033 / 17.344 / 14.010 | 26.034 / 14.797 / 8.095 / 4.730 |
| Typical | RK4/256 | 53.847 / 49.358 / 33.310 / 26.714 | 48.489 / 27.429 / 14.981 / 8.930 |
| Typical | DOP853/64 | 34.206 / 31.482 / 22.836 / 19.157 | 27.358 / 16.293 / 9.276 / 5.350 |
| Typical | DOP853/128 | 64.356 / 60.829 / 43.929 / 38.892 | 52.426 / 31.823 / 17.152 / 10.541 |
| Near-wall | RK4/128 | 24.154 / 21.381 / 15.470 / 11.793 | 29.420 / 16.789 / 9.320 / 5.137 |
| Near-wall | RK4/256 | 49.411 / 41.254 / 29.655 / 23.214 | 57.084 / 33.779 / 18.406 / 10.206 |
| Near-wall | DOP853/64 | 28.515 / 25.590 / 18.839 / 15.149 | 29.650 / 17.550 / 9.595 / 5.540 |
| Near-wall | DOP853/128 | 55.446 / 49.781 / 38.326 / 31.277 | 57.886 / 34.619 / 19.225 / 10.780 |

All 32 CUDA rows have the same collision digest and counts as their CPU
counterparts; digests and counts also remain unchanged across chunks for each
source and method. The CUDA run's
`collision_id_parity_to_rk4_128` flag is false for near-wall RK4/256 because it
finds one additional collision, particle ID 17,313. The
[targeted diagnostic](results/collision-dispute-near-wall-100k-cpu-20260928.json)
verified this as a real grazing bore contact with refined single-particle
integrations; the RK4/256 result is the more accurate classification, not a
false positive. The CUDA RK4/256 collision digest matches the CPU RK4/256
digest at every chunk size.

Reproduce the matched screens with these PowerShell commands:

```powershell
.venv\Scripts\python.exe -u benchmarks\run_hard_throughput_sweep.py --particles 100000 --chunk-sizes 16384 32768 65536 100000 --integrator-steps rk4:128 rk4:256 dop853:64 dop853:128 --devices cpu --sources typical near_wall --warmups 1 --repeats 1 --output benchmarks\results\hard-throughput-100k-cpu-chunks-20260928.json
```

```powershell
.venv\Scripts\python.exe -u benchmarks\run_hard_throughput_sweep.py --particles 100000 --chunk-sizes 16384 32768 65536 100000 --integrator-steps rk4:128 rk4:256 dop853:64 dop853:128 --devices cuda --sources typical near_wall --warmups 1 --repeats 1 --output benchmarks\results\hard-throughput-100k-cuda-chunks-20260929.json
```

### Fast detector-signal settings at 100k (2026-09-29)

The supplemental [CPU](results/hard-throughput-100k-cpu-signal-chunks-20260929.json)
and [CUDA](results/hard-throughput-100k-cuda-signal-chunks-20260929.json)
records time the typical beam with its entrance aperture at two larger chunks.
They use the same force, bore, precision, hard event detection, seed, one warmup,
and one timed repeat as the screen above. All 100,000 source rays survived in
these runs, and collision digests matched across chunks and devices.

| Method | CPU 65,536 | CPU 100,000 | CUDA 65,536 | CUDA 100,000 |
| --- | ---: | ---: | ---: | ---: |
| RK4/64 | 9.687 s | 7.840 s | 3.677 s | 2.187 s |
| DOP853/16 | 7.465 s | 6.327 s | 2.503 s | 1.535 s |
| DOP853/32 | 13.147 s | 10.936 s | 4.672 s | 2.758 s |

The separate 10k aperture-matched accuracy run found an identical hard binned
laser trace for RK4/64 and DOP853/32 versus RK4/4096. DOP853/16 was faster,
but its trace differed by two summed counts out of 4,653 (0.043% relative L1).
These are one-repeat timing screens, and their typical source has no contacts;
the near-wall accuracy results above govern collision-sensitive use.

Reproduce either record with the corresponding device and output path:

```powershell
.venv\Scripts\python.exe -u benchmarks\run_hard_throughput_sweep.py --particles 100000 --chunk-sizes 65536 100000 --integrator-steps rk4:64 dop853:16 dop853:32 --devices cpu --sources typical --warmups 1 --repeats 1 --output benchmarks\results\hard-throughput-100k-cpu-signal-chunks-20260929.json
```

### 500k CPU/CUDA contact and signal sweeps (2026-09-29)

The completed 500,000-particle contact sweep is recorded in the [CPU JSON](results/hard-throughput-500k-cpu-contact-20260929.json)
and [CUDA JSON](results/hard-throughput-500k-cuda-contact-20260929.json).
Each tested 100,000-, 250,000-, and 500,000-particle chunks for RK4/128,
RK4/256, and DOP853/64, on both typical and near-wall sources. A separate
full-batch detector-signal sweep is in the [CPU JSON](results/hard-throughput-500k-cpu-signal-20260929.json)
and [CUDA JSON](results/hard-throughput-500k-cuda-signal-20260929.json); it
tested RK4/64, DOP853/16, and DOP853/32 with the typical source and a
500,000-particle chunk. All runs use float64, seed 20260927, one warmup, and
three timed repeats. The timing covers hard propagation across chunks and
excludes source generation, force-model construction, and the separate
collision-ID validation pass. Times below are the full 500,000-particle
single-chunk medians; ranges show the minimum and maximum of the three raw
timed samples. Each row below compares **500,000 total particles in one
500,000-particle chunk** on both devices. CPU/CUDA divides the matched CPU
median by the CUDA median.

| Contact source | Method | CPU, 500k chunk (s; range) | CUDA, 500k chunk (s; range) | CPU/CUDA |
| --- | --- | ---: | ---: | ---: |
| Typical | RK4/128 | 70.702 (70.533–70.872) | 11.638 (11.555–11.687) | 6.08× |
| Typical | RK4/256 | 139.621 (138.492–140.205) | 22.727 (22.700–22.816) | 6.14× |
| Typical | DOP853/64 | 98.368 (98.089–98.514) | 15.662 (15.640–15.751) | 6.28× |
| Near-wall | RK4/128 | 55.914 (55.515–56.227) | 10.747 (10.685–10.956) | 5.20× |
| Near-wall | RK4/256 | 109.663 (109.435–110.316) | 21.132 (21.067–21.284) | 5.19× |
| Near-wall | DOP853/64 | 77.127 (75.750–77.310) | 13.213 (13.192–13.483) | 5.84× |

The 500,000-particle chunk was the fastest of the three tested chunk sizes for
every contact source, method, and device. Relative to the 100,000-particle
chunk, its speedup ranged from 1.07–1.20× on CPU and 1.71–2.43× on CUDA.
The near-wall DOP853/64 validation rejected one fewer particle than RK4/128
(143,401 versus 143,402; 356,599 versus 356,598 survivors) on both devices.
Use the method-specific collision-accuracy results above when selecting a
setting for contact-sensitive work.

The signal times also use one 500k chunk on both devices.

| Signal method | CPU, 500k chunk (s; range) | CUDA, 500k chunk (s; range) | CPU/CUDA |
| --- | ---: | ---: | ---: |
| RK4/64 | 36.539 (36.400–36.734) | 5.948 (5.938–6.023) | 6.14× |
| DOP853/16 | 29.394 (29.094–29.571) | 4.653 (4.627–4.660) | 6.32× |
| DOP853/32 | 52.593 (52.211–53.130) | 8.203 (8.186–8.245) | 6.41× |

In the separate 10,000-particle accuracy sample, DOP853/16 differed from the
RK4/4096 reference by two summed trace counts. RK4/64 and DOP853/32 matched
that sample's binned trace exactly. These discrete trace results distinguish
the signal settings' accuracy; the 500k timings themselves do not measure
trace agreement.

The host was a Ryzen 7 9800X3D with 61.6 GiB system RAM and an RTX 5070 Ti
with 16 GiB VRAM. At a 500,000-particle chunk, the largest sampled process RSS
was about 2.33 GiB, and the largest reported PyTorch CUDA allocation was about
1.48 GiB. RSS is sampled process memory, not an OS-wide peak; CUDA allocation
does not include the CUDA context or driver reservations. These memory figures
are specific to this hardware, software, precision, and workload.

Reproduce the contact screens with the same command shape, choosing the device
and matching output file:

```powershell
.venv\Scripts\python.exe -u benchmarks\run_hard_throughput_sweep.py --particles 500000 --chunk-sizes 100000 250000 500000 --integrator-steps rk4:128 rk4:256 dop853:64 --devices cpu --sources typical near_wall --warmups 1 --repeats 3 --output benchmarks\results\hard-throughput-500k-cpu-contact-20260929.json
```

Use `--devices cuda` and the CUDA JSON path for the paired GPU run. For the
signal screen, use `--chunk-sizes 500000 --integrator-steps rk4:64 dop853:16
dop853:32 --sources typical`, with `--devices cpu` or `--devices cuda` and the
corresponding signal JSON path.

### One-million CPU/CUDA contact and signal sweeps (2026-09-29)

The completed contact runs are in the [CPU JSON](results/hard-throughput-1m-cpu-contact-20260929.json)
and [CUDA JSON](results/hard-throughput-1m-cuda-contact-20260929.json). They
use the near-wall source and test 500,000- and 1,000,000-particle chunks for
RK4/128, RK4/256, and DOP853/64. The signal runs are in the [CPU JSON](results/hard-throughput-1m-cpu-signal-20260929.json)
and [CUDA JSON](results/hard-throughput-1m-cuda-signal-20260929.json); they
use the typical source and test the same two chunk sizes for RK4/64,
DOP853/16, and DOP853/32. Every run uses float64, seed 20260927, one warmup,
and three timed repeats. Timings cover full hard propagation across all
chunks; source generation, force-model construction, and the separate
collision-ID validation pass are excluded. Values are medians and ranges of
the three timed samples, in seconds.

![Million-particle throughput versus chunk size](figures/throughput_1000000.png)

*One million launched particles, float64, full-potential lens and hard
collisions; points are medians of three timed repeats. Each axis distinguishes
the 500k and 1m chunk settings tested on both CPU and CUDA.*

| Contact source | Device | Method | 500k chunk median (range) | 1m chunk median (range) | Fastest tested chunk |
| --- | --- | --- | ---: | ---: | ---: |
| Near-wall | CPU | RK4/128 | 113.570 (113.393–115.059) | 129.218 (128.123–131.119) | 500k |
| Near-wall | CPU | RK4/256 | 222.798 (220.866–222.872) | 254.453 (254.190–255.472) | 500k |
| Near-wall | CPU | DOP853/64 | 155.176 (154.965–157.109) | 180.984 (179.641–182.109) | 500k |
| Near-wall | CUDA | RK4/128 | 21.201 (21.197–21.523) | 20.013 (19.971–20.095) | 1m |
| Near-wall | CUDA | RK4/256 | 42.095 (41.853–42.371) | 39.561 (39.388–40.191) | 1m |
| Near-wall | CUDA | DOP853/64 | 26.657 (26.622–26.715) | 26.195 (26.108–26.213) | 1m |

| Signal source | Device | Method | 500k chunk median (range) | 1m chunk median (range) | Fastest tested chunk |
| --- | --- | --- | ---: | ---: | ---: |
| Typical | CPU | RK4/64 | 73.084 (73.003–73.234) | 87.276 (86.670–91.281) | 500k |
| Typical | CPU | DOP853/16 | 60.253 (60.024–60.302) | 69.966 (69.462–70.882) | 500k |
| Typical | CPU | DOP853/32 | 108.974 (108.357–109.707) | 124.383 (124.273–127.264) | 500k |
| Typical | CUDA | RK4/64 | 11.998 (11.908–12.079) | 12.364 (12.333–12.432) | 500k |
| Typical | CUDA | DOP853/16 | 9.266 (9.232–9.421) | 9.678 (9.671–9.710) | 500k |
| Typical | CUDA | DOP853/32 | 16.412 (16.399–16.532) | 17.145 (17.144–17.162) | 500k |

For CPU contact, the 500k chunk was fastest in the 500k-particle campaign and
again at 1m total particles. For CUDA contact, 500k was fastest in the earlier
500k-particle sweep, but at 1m total particles the 1m chunk is faster for all
three methods. CUDA signal remains faster with the 500k chunk at 1m, so the
contact result does not carry over to the signal workload.

The practical device comparison below uses the **fastest tested chunk on each
device** for the same one-million-particle workload. Times are full-run medians
in seconds, including CPU-to-GPU chunk copies for CUDA.

| Workload | Method | CPU time / chunk | CUDA time / chunk | CPU/CUDA |
| --- | --- | ---: | ---: | ---: |
| Near-wall contact | RK4/128 | 113.570 s / 500k | 20.013 s / 1m | 5.68× |
| Near-wall contact | RK4/256 | 222.798 s / 500k | 39.561 s / 1m | 5.63× |
| Near-wall contact | DOP853/64 | 155.176 s / 500k | 26.195 s / 1m | 5.92× |
| Typical signal | RK4/64 | 73.084 s / 500k | 11.998 s / 500k | 6.09× |
| Typical signal | DOP853/16 | 60.253 s / 500k | 9.266 s / 500k | 6.50× |
| Typical signal | DOP853/32 | 108.974 s / 500k | 16.412 s / 500k | 6.64× |

CPU-to-CUDA speedups at each of the two tested chunk sizes are the CPU median
divided by the CUDA median for the same method and source:

| Workload | Method | 500k chunk CPU/CUDA | 1m chunk CPU/CUDA |
| --- | --- | ---: | ---: |
| Near-wall contact | RK4/128 | 5.36× | 6.46× |
| Near-wall contact | RK4/256 | 5.29× | 6.43× |
| Near-wall contact | DOP853/64 | 5.82× | 6.91× |
| Typical signal | RK4/64 | 6.09× | 7.06× |
| Typical signal | DOP853/16 | 6.50× | 7.23× |
| Typical signal | DOP853/32 | 6.64× | 7.25× |

RK4/128 and RK4/256 agree on near-wall collision IDs on both devices. Near-wall
DOP853/64 reports two fewer collision IDs than RK4/128 (287,367 versus
287,369), with two additional survivors. The [targeted CUDA diagnostic](results/collision-dispute-near-wall-1m-cuda-20260929.json)
shows that IDs 229958 and 662589 are true bore-wall contacts: RK4/128, RK4/256,
and each fine single-particle check (RK4/512–4096 and DOP853/256–512) detected
them; DOP853/64 missed both in the batch. The fine checks covered only these
two disputed IDs, not the full particle batch.

![Production solver accuracy and throughput](figures/production_tradeoff_1000000.png)

*Accuracy uses separate 10,000-ray samples against a 4,096-step RK4 reference;
throughput uses one-million-ray full hard-forward runs. Red crosses flag
collision-ID disagreements, including two fine-confirmed DOP853/64 grazing
misses. CPU: Ryzen 7 9800X3D; GPU: RTX 5070 Ti.*

The host was a Ryzen 7 9800X3D with 61.6 GiB system RAM and an RTX 5070 Ti
with 16 GiB VRAM. Across these four records, the largest sampled process RSS
was about 4.0 GiB, the largest PyTorch CUDA allocation was about 3.0 GiB, and
minimum sampled system-available memory was 18.9 GiB. No swap I/O was recorded
in any timed sample. RSS is sampled process memory, not an OS-wide peak;
PyTorch CUDA allocation excludes CUDA context and driver reservations. These
memory observations are specific to this hardware, software, precision, and
workload.

Reproduce the four runs from the repository root with these PowerShell
commands:

```powershell
.venv\Scripts\python.exe -u benchmarks\run_hard_throughput_sweep.py --particles 1000000 --chunk-sizes 500000 1000000 --integrator-steps rk4:128 rk4:256 dop853:64 --devices cpu --sources near_wall --warmups 1 --repeats 3 --output benchmarks\results\hard-throughput-1m-cpu-contact-20260929.json
.venv\Scripts\python.exe -u benchmarks\run_hard_throughput_sweep.py --particles 1000000 --chunk-sizes 500000 1000000 --integrator-steps rk4:128 rk4:256 dop853:64 --devices cuda --sources near_wall --warmups 1 --repeats 3 --output benchmarks\results\hard-throughput-1m-cuda-contact-20260929.json
.venv\Scripts\python.exe -u benchmarks\run_hard_throughput_sweep.py --particles 1000000 --chunk-sizes 500000 1000000 --integrator-steps rk4:64 dop853:16 dop853:32 --devices cpu --sources typical --warmups 1 --repeats 3 --output benchmarks\results\hard-throughput-1m-cpu-signal-20260929.json
.venv\Scripts\python.exe -u benchmarks\run_hard_throughput_sweep.py --particles 1000000 --chunk-sizes 500000 1000000 --integrator-steps rk4:64 dop853:16 dop853:32 --devices cuda --sources typical --warmups 1 --repeats 3 --output benchmarks\results\hard-throughput-1m-cuda-signal-20260929.json
```

The [plot runner](plot_solver_tradeoffs.py) combines the saved accuracy,
throughput, and inverse-fit JSON records into PNG and SVG figures in
`benchmarks/figures/`. Its manifest records input SHA-256 hashes. The figure
footers identify the Ryzen 7 9800X3D CPU, 61.6 GiB reported system RAM,
RTX 5070 Ti GPU, 15.9 GiB reported VRAM, PyTorch version, and NVIDIA driver.
