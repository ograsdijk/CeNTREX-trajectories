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
