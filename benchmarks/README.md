# Propagation benchmarks

`run_benchmarks.py` benchmarks the analytic NumPy drift reference and, when
available, `centrex_trajectories.differentiable.propagate_z` on CPU and optional
CUDA. It records forward and forward-plus-backward timings, a multiple-plane
crossing workload, numerical accuracy, retained input/output sizes, CUDA peak
allocation, seeds, environment, and Git revision/dirty paths. The harmonic case
runs the repository's vectorized NumPy RK4 and PyTorch `HarmonicForce` at
matching precision and step count, and checks both against the closed-form
solution. Timings include per-repeat samples as well as summary statistics.

The runner compares the existing SciPy RK45 per-particle ODE with the batched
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

Use `--particles`, `--steps`, `--collision-substeps`, `--warmups`, and
`--repeats` to select another timing workload. Keep the recorded configuration
and machine metadata with each result; these measurements describe the tested
workload and do not imply a universal event-mode overhead.

### Measured run

Runs were collected on Windows 11, Python 3.13.9, NumPy 2.2.6, PyTorch
2.11.0+cu128, an NVIDIA RTX 5070 Ti, and a 16-logical-CPU AMD processor. Each
used float64, 128 RK4 steps, and eight event probes per step. The 10k run used
two warmups and three repeats; 100k and 1m used one warmup and two repeats.
All mild/severe CPU/CUDA pairs had identical node/event survivor IDs.

| Particles | Attrition | Survivors | CPU nodes / events | CUDA nodes / events |
| ---: | --- | ---: | ---: | ---: |
| 10,000 | Severe | 1,271 | 0.301 / 0.515 s (1.71×) | 0.624 / 1.430 s (2.29×) |
| 10,000 | Mild | 9,971 | 0.987 / 1.555 s (1.58×) | 0.616 / 1.270 s (2.06×) |
| 100,000 | Severe | 12,127 | 1.091 / 1.688 s (1.55×) | 0.679 / 1.453 s (2.14×) |
| 100,000 | Mild | 99,615 | 3.977 / 5.631 s (1.42×) | 1.279 / 2.178 s (1.70×) |
| 1,000,000 | Severe | 120,422 | 4.936 / 7.141 s (1.45×) | 1.341 / 2.406 s (1.79×) |
| 1,000,000 | Mild | 996,222 | 45.839 / 70.690 s (1.54×) | 8.661 / 12.427 s (1.43×) |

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

Reproduce the measured million-particle run from the repository root:

```powershell
python Examples/inverse/production_scale_laser_fit.py --particles 1000000 `
  --chunk-size 16384 --steps 128 --iterations 2 --device cuda `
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
The JSON records the runtime environment and Git state alongside trace arrays
and fit results.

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
  --particles 1000000 --chunk-size 16384 --steps 128 --iterations 2 `
  --device cuda --severity mild --learning-rate 0.02 `
  --initial-y-offset-mm 0.78 --initial-voltage-ratio 1.03475 `
  --gradient-check-particles 1024 --held-out-seed 20260927 `
  --hard-validation `
  --output benchmarks/results/inverse-gravity-1000000-mild-cuda-local.json
```

### Legacy API inverse-fit comparison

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

`benchmark_rkn_integrators.py` evaluates time-domain velocity Verlet and
fourth-order RKN against time-domain RK4 at a common z plane. The
[1,024-particle CPU run](results/rkn-integrators-cpu-1024-20260927.json) and
[CUDA run](results/rkn-integrators-cuda-1024-20260927.json) used approximately
matched force-call counts and a 2,048-step z-domain RK4 reference. RKN4 and
time-domain RK4 had essentially identical errors and runtimes. Verlet was
less accurate and slower at matched force calls in both runs, so these
candidates are not wired into the production propagator. The single fine
reference is a comparative probe, not an independently certified error bound.

`profile_plate_electrodes.py` compares the default plate margin with an
opt-in recomputing first-order backward in `MemoryLightPlateElectrodes`. The
[CPU/CUDA results](results/plate-electrodes-profile-20260927.json) include
10,000 and 100,000-particle direct-margin and full-propagation cases. At
100,000 particles, full-propagation saved autograd tensor storage fell from
3.95 to 2.35 GB (41%) and peak CUDA allocation from 3.53 to 3.20 GB (9%).
CUDA forward plus backward changed from 0.304 to 0.317 s in that run;
timings varied across runs, so this is a memory option rather than a measured
speedup. Its custom backward supports first-order inverse gradients; use the
default `PlateElectrodes` if higher-order derivatives are needed.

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
so there is no robust CUDA throughput ranking here. Reproduce the CPU pilot with
`python benchmarks/run_collision_location_convergence.py --device cpu --particles 128 --throughput-particles 10000 --throughput-cases rk4:128 dop853:64 --throughput-warmups 1 --steps 64 --reference-steps 256 512 --repeats 3 --integrators rk4 --output benchmarks/results/collision-location-throughput-cpu-10k.json`.
Use `--device cuda` and the CUDA output path for the GPU run. Raw convergence records are in
[`collision-location-convergence-cpu.json`](results/collision-location-convergence-cpu.json)
and [`collision-location-convergence-cuda.json`](results/collision-location-convergence-cuda.json).
Reproduce the saved CPU convergence run with
`python benchmarks/run_collision_location_convergence.py --device cpu --particles 512 --steps 16 32 64 128 256 --reference-steps 2048 4096 --repeats 3`.
The saved CUDA convergence run used
`--device cuda --particles 512 --steps 32 64 128 --reference-steps 1024 2048 --repeats 1`.
