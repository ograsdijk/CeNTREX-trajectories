[![Python versions on PyPI](https://img.shields.io/pypi/pyversions/centrex-trajectories.svg)](https://pypi.python.org/pypi/centrex-trajectories/)
[![CeNTREX-trajectories version on PyPI](https://img.shields.io/pypi/v/centrex-trajectories.svg "CeNTREX-trajectories on PyPI")](https://pypi.python.org/pypi/centrex-trajectories/)


# CeNTREX-trajectories
Code for simulating CeNTREX trajectories

## Installation
```
pip install centrex-trajectories
```
There are packages for Python 3.11 and later on Windows, Linux and Macs with Apple
silicon. This installs PyTorch. For an NVIDIA GPU, first install a CUDA build of PyTorch with the
[PyTorch installation selector](https://pytorch.org/get-started/locally/) and check
`torch.cuda.is_available()`.

Version 0.6.0 removed the NumPy/SciPy API (`Section`, `propagate_trajectories`,
`Coordinates` and related classes). Its last release is 0.4.2:
```
pip install "centrex-trajectories>=0.4.2,<0.5"
```
See the [migration notes](https://github.com/ograsdijk/CeNTREX-trajectories/blob/main/MIGRATION.md) for the replacement of each class.

## Working example
Molecules leave the source and pass the cryostat apertures under gravity:
```python
import torch
from centrex_trajectories.differentiable import CircularAperture, Gravity, propagate_z_hard
from centrex_trajectories.source_generation import sample_normal

in_to_m = 0.0254
n = 100_000

# Columns are x, y, z [m], vx, vy, vz [m/s]
state = torch.zeros(n, 6, dtype=torch.float64)
state[:, :2] = sample_normal((n, 2), std=1.5e-3)
state[:, 3:5] = sample_normal((n, 2), std=39.4)
state[:, 5] = sample_normal(n, mean=184.0, std=16.0)

result = propagate_z_hard(
    state,
    6.75 * in_to_m,
    forces=(Gravity(),),
    apertures=(
        CircularAperture(1.75 * in_to_m, 0.5 * in_to_m),
        CircularAperture(3.25 * in_to_m, 0.5 * in_to_m),
        CircularAperture(6.0 * in_to_m, 2.0 * in_to_m),
    ),
)
print(len(result.final_state), "of", n, "molecules pass")
```

## Propagation

A batch of states is propagated in SI units. Each
row is `[x, y, z, vx, vy, vz]`; the batch must start at one `z` plane and move
forward (`vz > 0`). `propagate_z_hard` drops particles that hit something.
`propagate_z` keeps all particles and returns a state and arrival time at the final
plane, stable particle IDs, and hard and smooth aperture survival. Request
intermediate planes with `z_save` or every integration step with `record_path=True`.
All parameters can be tensors with gradients:

```python
import torch
from centrex_trajectories.differentiable import (
    CircularAperture, Gravity, HarmonicForce, Segment, propagate_z,
)

state = torch.tensor(
    [[0.001, 0.0, 0.0, 0.0, 0.0, 180.0]], dtype=torch.float64
)
strength = torch.tensor(10.0, dtype=torch.float64, requires_grad=True)
result = propagate_z(
    state,
    1.0,
    forces=(Gravity(), Segment(0.2, 0.8, HarmonicForce((strength, strength, 0.0)))),
    apertures=(CircularAperture(z=0.9, radius=0.01),),
    z_save=(0.8,),
)
loss = result.final_state[:, 0].square().mean() * result.smooth_survival.mean()
loss.backward()
print(result.final_time, strength.grad)
```

For inverse modeling, construct source and component parameters as PyTorch
tensors, compute an observable from the returned states/times/smooth survival,
and backpropagate through that observable. Hard aperture pass/fail is provided
for evaluation; its discontinuity does not provide useful gradients. Gravity
must be supplied explicitly, usually as a global `Gravity()` force. Regions
with only gravity use an exact constant-acceleration trajectory; regions with
position-dependent forces use fixed longitudinal `rk4`, `rk45`, or `dop853`
steps selected by `integrator=`. Check convergence by increasing
`steps_per_m`; the higher-order methods cost more force evaluations per step.
Numerical intervals use `ceil(interval_length_m * steps_per_m)` steps, so a
long exact drift does not change the EQL step size. With `rk45` or `dop853`,
`rtol=1e-8` (and `atol`, default 1e-9 m) selects adaptive steps instead,
including all aperture and wall checks. The batch shares one step size, set by
its least accurate particle. Prefer them for a lens: for a fitted lens with its
bore, `integrator="rk45", rtol=1e-7` took 45 ms for a loss and its gradient with
10,000 particles, with position errors up to 0.01 µm. `rk4` with 128 steps/m took
71 ms with errors up to 1.4 µm, and 1% error in the gradient by the steepness of
the field. Compare settings once for your own beamline. Custom forces implement
`acceleration(time, state) -> tensor[N, 3]` in m/s² and must use tensor
operations to retain gradients. `Examples/inverse/fit_source_and_beamline.py`
shows a complete synthetic fit. Experiment-specific detector models belong in
the caller or an example.

For a fitted EQL and its physical bore, `FittedPolynomialLens` packages the
field and bore as one component. Put it, apertures and transport bores in an
`Assembly` to shift or tilt them together, then pass the assembly through
`components=`. See
[`aligned_eql_assembly.py`](https://github.com/ograsdijk/CeNTREX-trajectories/blob/main/Examples/differentiable/aligned_eql_assembly.py)
for a complete TlF example. `Alignment` applies x/y offsets and tilts about x
and y to lenses, bores, plates, and circular and rectangular apertures. The
opening of a tilted aperture must lie within the propagation range, so place
`z_stop` behind it.

### Compiled code for the CPU

Both propagators also have a compiled implementation in Rust. By default
(`backend="auto"`) it is used for input on the CPU if all forces, apertures and
volumes are built-in ones; otherwise PyTorch is used. Both give the same result to
about 1e-7 m. `result.integration_report.backend` says which one ran. Times of
`propagate_z_hard` for a lens with its bore and a pair of plates over 1.5 m, in
double precision (8-core Ryzen 7 9800X3D, RTX 5070 Ti):

| particles | compiled, CPU | PyTorch, CPU | PyTorch, GPU |
|---:|---:|---:|---:|
| 1,000 | 0.002 s | 0.32 s | 0.9 s |
| 20,000 | 0.024 s | 1.3 s | |
| 200,000 | 0.24 s | | 1.4 s |
| 1,000,000 | 1.2 s | | 4.1 s |

`propagate_z` keeps its gradients: `loss.backward()` and `torch.autograd.grad` work
as before, for every number of the built-in elements, the planes and the source.
Times for a loss and its gradient by five parameters, behind a tilted lens with
its bore over 1.5 m:

| particles | compiled, CPU | PyTorch, CPU | PyTorch, GPU |
|---:|---:|---:|---:|
| 1,000 | 0.009 s | 1.6 s | 3.6 s |
| 10,000 | 0.07 s | 5.4 s | 4.0 s |
| 100,000 | 0.7 s | | |

The compiled code does not store the steps for `backward()` but repeats them, so
memory does not limit the number of particles. It has first derivatives in reverse
mode only. The gradients of several losses (`is_grads_batched=True`, or a Jacobian
with `vectorize=True`) are computed one after the other. For second derivatives (`create_graph=True`) pass `backend="torch"`;
`torch.func` transforms, forward-mode derivatives, and gradients through
`propagate_z_hard` use PyTorch by themselves.

Use `backend="rust"` to require it, also for input on a GPU: the calculation then
runs on the CPU and the result returns to the GPU. It raises an error if something
is not supported, such as a custom force. `backend="torch"` always uses PyTorch.
It uses all processors unless `torch.set_num_threads` asks for fewer than half of
them; `RAYON_NUM_THREADS` sets the number directly.

Installing from a source checkout (`uv sync` or `pip install -e .`) compiles this
code and needs [Rust](https://rustup.rs). Repeat it after changing files in `rust/`.

### Reports, schedules and sources

Every propagation result has `integration_report`: call
`result.integration_report.to_markdown()` to see the exact and numerical
intervals, active forces, step counts, actual `dz` and collision checks. Use
`to_dict()` when saving a run. During inverse fitting, pass
`step_schedule=reference.integration_report.step_schedule` to reuse interval
step counts as differentiable boundaries move within their original ordering.
Rebuild the schedule when a parameter crosses a boundary-ordering cell.

Initial states can be sampled directly on the compute device with
`centrex_trajectories.source_generation.sample_normal` and `sample_uniform`.
These functions accept an optional device-local `torch.Generator` and tensor
distribution parameters, so gradients can pass through a reparameterized
source distribution. The source model in
[`Examples/inverse/source_generation.py`](https://github.com/ograsdijk/CeNTREX-trajectories/blob/main/Examples/inverse/source_generation.py)
shows how to combine these primitives into six-component particle states.
Use a NumPy source when reproducing older runs: a Torch generator uses
a different random stream even with the same seed. On the CPU the samples are
drawn on all PyTorch threads and do not depend on the number of threads. A CPU
and a GPU give different samples for the same seed.
`Examples/inverse/production_scale_laser_fit.py` selects the NumPy path by
default; pass `--source-generator torch --device cuda` to create and retain its
source tensor on the GPU. The run JSON records the selected generator, source
device, and source creation/staging time. The
[`benchmark report`](https://github.com/ograsdijk/CeNTREX-trajectories/blob/main/benchmarks/README.md) compares CPU and CUDA transport,
inverse-fit timing, accuracy, and chunk-size effects, with raw run records and
figures.

`StarkQuadrupole` implements the ideal TlF Stark lens with the packaged
potential curve. `MagneticHexapole.from_geometry(...)` takes the strength of the magnet
material as `remanence` in tesla (default 1) and other multipole orders as `n`. `ElectricQuadrupole` is a simpler effective linear force.
`PolynomialElectrostaticLens` implements a factorized polynomial field: a
unit-voltage 2D potential polynomial times an optional axial profile. The fit to
the COMSOL model of the lens is `centrex_trajectories.lens_data.lens_coeffs_default`.
The default `force_model="fast"` uses only the transverse field;
`"full"` adds the axial field but omits
the second derivative of the axial profile.
`force_model="full_potential"` derives the Stark force from the fitted scalar
potential and includes both axial electric field and the profile's first and
second derivatives, so longitudinal velocity can change through the lens.
A tensor-native
`DoubleRichardsProfile` supports the axial fit used in the COMSOL lens example.
This is the repository's **fitted COMSOL model**,
not a reader for arbitrary 3D field grids.

Finite-length `Bore`, `TiltedBore`, `PlateElectrodes` and `TiltedPlateElectrodes` geometry can be passed in
`volumes=(...)`. With constant acceleration, event mode finds exact first
contacts for these built-in volumes, including a bore-wall crossing under
gravity. `TiltedBore` rotates the physical cylindrical side wall around the
lab x and y axes; its ends are open. `PlateElectrodes(..., gap_axis="y")` places
the plates above and below the beam instead of left and right. Use `LensFrameSegment(force, field_region)` to
activate a fitted field in the same tilted coordinates. Its field region can
extend through fringe fields beyond the mechanical bore, which is passed as
a separate volume. The fitted axial profile remains appreciable at the
mechanical lens endpoints in the supplied COMSOL example, so using those
endpoints as field cutoffs truncates the fringe force.
For numerical steps that straddle the bore wall, keep the field evaluation
guard slightly wider than the physical bore; the production inverse example
uses a 1 mm guard and still rejects at the mechanical radius.
`LensFrameSegment` uses a hard validity boundary. When fitting its cutoff or
tilt, check gradients against small parameter perturbations and refine
`steps_per_m`, especially if the fitted force is still appreciable at the cutoff.
The bore's minimum clearance is exact; plate clearance uses boundary
crossings and interior samples for its smooth survival weight. Regions with
other forces or custom volumes use probes within each numerical step.
`RectangularApertureFinite(z, width_x, width_y, plate_width_x, plate_width_y)`
models a thin rectangular hole in a plate with finite outer dimensions. A
particle passes through the hole or around either outer edge. Its hole and
plate widths can be differentiable tensors.
`collision_detection="nodes"` selects the former node-only behavior;
`collision_substeps` changes probe resolution for the numerical/custom fallback.
That fallback locates detected crossings on a cubic interpolation and can
miss an excursion entirely between probes, except at the edges of plates and
the ends of tilted bores, which get their own probes. Check its collision results as
`steps_per_m` and `collision_substeps` increase. The field and
geometry remain separate components, so fitting lens voltage does not
implicitly change bore size. With PyTorch, large gradient graphs
retain integration intermediates, so use smaller
particle batches for inverse loops than for forward-only scans.

For precise contact coordinates in the fitted TlF lens, the [near-wall
convergence benchmark](https://github.com/ograsdijk/CeNTREX-trajectories/blob/main/benchmarks/README.md#near-wall-collision-location)
found that `rk4` with 128 steps and `dop853` with 64 steps both preserved
collision IDs and kept the largest interior-wall position error below 2 µm
on its 512-ray stress sample. `dop853` with 16 steps preserved those IDs but
had millimetre-scale contact error. The 16-step inverse setting is intended
for scan-trace fitting; choose contact settings by rerunning convergence on
the near-wall trajectories and geometry relevant to the application.

For physical forward counts, use `propagate_z_hard`. It removes particles at
aperture planes and after volume crossing checks, so later forces run
on the surviving batch. Its `final_state` and `final_time` contain survivors
only; `hard_survival`, rejection kind/index/z, and source IDs retain the input
order. Rejected particles also retain `rejection_state` and `rejection_time`
at their detected first crossing; survivors have NaNs in those fields.
`rejection_counts()` lists the losses by element name, and
`rejection_elements()` gives the name for every particle; set the names with
`name=` on an aperture, volume, lens or `Assembly`.
`sampled_states`, `sampled_times`, and `sampled_source_indices` are
ragged tuples containing survivors at each requested plane. For custom geometry
or changing forces, event-probe resolution still needs checking.
Use dense `propagate_z` for inverse objectives that need smooth survival
weights. Its `sampled_hard_survival` and `sampled_smooth_survival` describe
cumulative acceptance at each sampled plane, so an earlier observation is not
discarded by a later obstacle.

Named physical elements can bind a force span and collision geometry together:

```python
from centrex_trajectories.beamline_elements import Beamline, BeamlineElement
from centrex_trajectories.differentiable import Bore, propagate_z_hard

beamline = Beamline([
    BeamlineElement(
        "lens", force=lens, start=lens_start, stop=lens_stop,
        geometry=Bore(0.0, 0.0, lens_start, lens_stop, bore_radius),
    ),
])
compiled = beamline.compile()
result = propagate_z_hard(
    source, detector_z, forces=compiled.forces,
    apertures=compiled.apertures, volumes=compiled.volumes,
)
```

`compiled.rejection_records(result)` lists each lost particle with the name of
the element that stopped it and the contact point. If you pass other apertures or
volumes too, put them after the compiled ones. Force and volume spans must agree unless
`allow_span_mismatch=True` is set on the element. Low-level global forces such
as gravity can still be passed alongside compiled forces.

A `Beamline` can also be passed directly as `components=(beamline,)`; its
element names then appear in `rejection_counts()`.

### Plotting a beamline

`plot_beamline` draws walls, field regions and trajectories against z. It takes
the same element arguments as the propagators and needs Matplotlib
(`pip install "centrex-trajectories[plot]"`):

```python
from centrex_trajectories import plot_beamline

elements = dict(forces=forces, apertures=apertures, volumes=volumes)
result = propagate_z_hard(source, detector_z, z_save=planes, **elements)
print(result.rejection_counts())
plot_beamline(**elements, result=result, axis="y")
```

### Particles that a force stops

Lens fields are fits that hold only near the beam. If a force makes `vz` of a
particle nonpositive or its state nonfinite, that particle counts as lost and
the rest of the batch continues. This also holds for constant accelerations.
`propagate_z` marks it in `result.diverged`; `propagate_z_hard` uses rejection
kind 3. A `RuntimeWarning` gives the number that had not already hit a wall.

### Laser scan observation example

[`Examples/inverse/laser_scan_adapter.py`](https://github.com/ograsdijk/CeNTREX-trajectories/blob/main/Examples/inverse/laser_scan_adapter.py)
turns crossing states and arrival times at a laser plane into one time trace per
scan height. It accepts a shared `[N, 6]` crossing batch or scan-specific
`[H, N, 6]` batches. Supply scan heights in metres, time-bin edges in seconds,
full rectangular footprint widths in metres, and optional hard or smooth
particle survival weights. The output contains `traces[H, B]` and their
time-integrated counts `integrated[H]`.

```python
import torch
from centrex_trajectories.differentiable import propagate_z
from Examples.inverse.laser_scan_adapter import laser_height_traces

source_y = torch.tensor(0.0003, dtype=torch.float64, requires_grad=True)
state = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 180.0]], dtype=torch.float64)
state[:, 1] = state[:, 1] + source_y
result = propagate_z(state, 1.0)
scan = laser_height_traces(
    result.final_state,
    result.final_time,
    torch.tensor([-0.002, 0.0, 0.002], dtype=torch.float64),
    torch.linspace(0.0, 0.02, 101, dtype=torch.float64),
    footprint_width_x=0.004,
    footprint_width_y=0.001,
    survival_weight=result.smooth_survival,
    smooth=True,
)
measured_traces = torch.zeros_like(scan["traces"])  # replace with observations
loss = (scan["traces"] - measured_traces).square().mean()
loss.backward()
print(source_y.grad)
```

The hard mode counts particles inside the footprint and assigns each arrival
to one half-open time bin. The smooth mode uses soft footprint edges and smooth
time-bin probabilities so gradients reach source, beamline, and observation
parameters. The adapter models geometric counts only; detector response,
background, normalization, and molecule-light interaction can be composed by
the caller when needed. It is an example outside the simulator package so those
choices do not become assumptions of the propagation API.
`laser_height_traces_from_result` accepts a propagation result and an explicit
`physical_survival="hard"` or `"smooth"`. It selects acceptance at the
chosen `plane_index` and maps any source particle weights through hard
compaction. Set `smooth=True` for differentiable laser footprint and time-bin
edges. [`chunked_laser_fit.py`](https://github.com/ograsdijk/CeNTREX-trajectories/blob/main/Examples/inverse/chunked_laser_fit.py) shows a
two-pass additive trace loss that recomputes one deterministic particle chunk
at a time to limit inverse-model memory use.
[`production_scale_laser_fit.py`](https://github.com/ograsdijk/CeNTREX-trajectories/blob/main/Examples/inverse/production_scale_laser_fit.py)
uses that method on the million-particle COMSOL-fit beamline with a synthetic
laser height/time trace. It defaults to the corrected full-potential force,
a separate fringe-field region, and fixed-step DOP853; flags retain the
historical `fast` force and select other integrators or lens tilt. It fits source vertical offset and lens voltage, then
checks an independent source seed and hard-pruned counts. The measured run,
including gradient checks, timings, and memory, is recorded in the
[inverse benchmark results](https://github.com/ograsdijk/CeNTREX-trajectories/blob/main/benchmarks/README.md#million-particle-synthetic-inverse-fit).
The [corrected full-potential rerun](https://github.com/ograsdijk/CeNTREX-trajectories/blob/main/benchmarks/README.md#million-particle-corrected-inverse-fit)
records the new field and integration settings separately from the historical
`fast` benchmark.
The [comparison with the old API](https://github.com/ograsdijk/CeNTREX-trajectories/blob/main/benchmarks/README.md#legacy-api-inverse-fit-comparison)
records an eight-worker SciPy Powell fit on the same synthetic beamline,
including million-particle timing and hard-trace validation.

**Planned inverse uncertainty work:** after converging the fit, propagate laser
scan-height calibration errors through the fitted optimum to report how the
recovered source and lens parameters shift. Support both a shared height offset
and correlated per-height errors, and validate the local sensitivities against
small height perturbations followed by refits. Record timing and memory for the
million-particle calculation. The current inverse benchmark does not report
parameter uncertainties.

### Ported propagation examples

The [differentiable example index](https://github.com/ograsdijk/CeNTREX-trajectories/blob/main/Examples/differentiable/README.md) links
runnable tensor examples for an ideal Stark lens, the fitted COMSOL polynomial
lens, the CeNTREX voltage scan, and an aligned EQL assembly. The beamline,
optimization, lens, and surrogate notebooks also use the differentiable
propagation API. Their saved outputs are historical until the notebooks are
rerun; see the note at the top of each notebook.

## Benchmarks

Run `python benchmarks/run_benchmarks.py --output benchmarks/results/run.json`
from the repository root. The runner records seeded workload settings, numerical
error, forward and backward timings, memory, hardware, dependency versions, and
Git state. See [benchmark instructions](https://github.com/ograsdijk/CeNTREX-trajectories/blob/main/benchmarks/README.md) for comparisons
and larger workloads. Report a speedup only when the stored runs use equivalent
outputs, precision, and acceptable numerical error.
The [pruning benchmark](https://github.com/ograsdijk/CeNTREX-trajectories/blob/main/benchmarks/README.md#dense-versus-hard-pruned-propagation)
stores dense versus hard-pruned CPU/CUDA timings, survivor parity, and memory
for 10,000 to 1,000,000 particles under severe and mild collision loss.
