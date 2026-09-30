[![Python versions on PyPI](https://img.shields.io/pypi/pyversions/centrex-trajectories.svg)](https://pypi.python.org/pypi/centrex-trajectories/)
[![CeNTREX-TlF version on PyPI](https://img.shields.io/pypi/v/centrex-trajectories.svg "CeNTREX-TlF on PyPI")](https://pypi.python.org/pypi/centrex-trajectories/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)


# CeNTREX-trajectories
Code for simulating CeNTREX trajectories

## Installation
Clone repo and install with `pip` or directly install from GitHub with:  
```
pip install git+https://github.com/ograsdijk/CeNTREX-trajectories
```

## Sections
The beamline is split into sections specified with `Section`, which can be used as follows:
```Python
fourK = Section(
    name="4K shield",
    objects=[CircularAperture(x=0, y=0, z=5e-3, r=5e-3)],
    start=0,
    stop=10e-2,
    save_collisions=False,
    propagation_type=PropagationType.ballistic,
)
sections = [fourK]
```
This defines a section called `4K shield`, which runs from `z = 0 m -> 10e-2 m`. Collisions aren't
saved, the `propagation_type` is ballistic and it contains a single circular aperture centered around
the z axis with a radius of 5 mm.

## Collision objects
Currently two type of apertures are defined for collisions:
* `CircularAperture(x: float,y: float,r: float)`
* `RectangularAperture(x: float,y: float,wx: float,wy: float)`

Custom collision objects can be defined; apertures should inherit from `Aperture`, and each custom
collision object should have two functions:
* `check_in_bounds(start: float, stop: float)` which returns a boolean specifying whether the object fully resides inside the section
* `get_acceptance(coordinates: Coordinates)` which returns a boolean arrays specifiying which trajectories make it through the aperture

## Propagation types
There is support for ballistic and ODE solver trajectories, which is specified on a per section basis through `Section.propagation_type`
* `PropagationType.ballistic` assumes a constant velocity and constant gravitational acceleration
* `PropagationType.ode` needs a defined force function in the section and uses `scipy.integrate.solve_ivp` to calculate the trajectory

## Working example
```Python
import numpy as np
from centrex_trajectories import (
    Coordinates,
    Velocities,
    Force,
    PropagationType,
    propagate_trajectories,
    PropagationOptions,
)

from centrex_trajectories.beamline_objects import CircularAperture, Section
from centrex_trajectories.particles import TlF

in_to_m = 0.0254

fourK = Section(
    name="4K shield",
    objects=[CircularAperture(x=0, y=0, z=1.75 * in_to_m, r=1 / 2 * in_to_m)],
    start=0,
    stop=2 * in_to_m,
    save_collisions=False,
    propagation_type=PropagationType.ballistic,
)
fourtyK = Section(
    name="40K shield",
    objects=[
        CircularAperture(x=0, y=0, z=fourK.stop + 1.25 * in_to_m, r=1 / 2 * in_to_m)
    ],
    start=fourK.stop,
    stop=fourK.stop + 1.5 * in_to_m,
    save_collisions=False,
    propagation_type=PropagationType.ballistic,
)
bbexit = Section(
    name="Beamsource Exit",
    objects=[CircularAperture(0, 0, fourtyK.stop + 2.5 * in_to_m, 2 * in_to_m)],
    start=fourtyK.stop,
    stop=fourtyK.stop + 3.25 * in_to_m,
    save_collisions=False,
    propagation_type=PropagationType.ballistic,
)

sections = [fourK, fourtyK, bbexit]

n_trajectories = 100_000
coordinates_init = Coordinates(
    x=np.random.randn(n_trajectories) * 1.5e-3,
    y=np.random.randn(n_trajectories) * 1.5e-3,
    z=np.zeros(n_trajectories),
)
velocities_init = Velocities(
    vx=np.random.randn(n_trajectories) * 39.4,
    vy=np.random.randn(n_trajectories) * 39.4,
    vz=np.random.randn(n_trajectories) * 16 + 184,
)

options = PropagationOptions(n_cores=6, verbose=False)
particle = TlF()
gravity = Force(0, -9.81*particle.mass, 0)

section_data, trajectories = propagate_trajectories(
    sections,
    coordinates_init,
    velocities_init,
    particle,
    force=gravity,
    options=options,
)

```

## Differentiable propagation (0.5.0)

The optional tensor backend propagates a dense batch of states in SI units. Each
row is `[x, y, z, vx, vy, vz]`; the batch must start at one `z` plane and move
forward (`vz > 0`). It returns a state and arrival time at the requested final
plane, stable particle IDs, and hard and smooth aperture survival. Request
intermediate planes with `z_save` or every integration step with `record_path=True`.
The ordinary NumPy/SciPy API above remains available as a reference path.
See [migration notes](MIGRATION.md) for the 0.4.x to 0.5.0 API differences.

Install the optional backend with `pip install centrex-trajectories[differentiable]`.
For CUDA on Windows, install a compatible PyTorch CUDA wheel using the official
[PyTorch installation selector](https://pytorch.org/get-started/locally/) and
check `torch.cuda.is_available()`. The base package does not require PyTorch.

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
steps selected by `integrator=`. Check convergence by increasing `n_steps`;
the higher-order methods cost more force evaluations per step. The separate
`adaptive_integrators.integrate_adaptive_z` API supports adaptive RK45 and
DOP853 for field-only studies, but does not yet apply aperture or volume
rejection. Custom forces implement
`acceleration(time, state) -> tensor[N, 3]` in m/s² and must use tensor
operations to retain gradients. `Examples/inverse/fit_source_and_beamline.py`
shows a complete synthetic fit. Experiment-specific detector models belong in
the caller or an example.

Initial states can be sampled directly on the compute device with
`centrex_trajectories.source_generation.sample_normal` and `sample_uniform`.
These functions accept an optional device-local `torch.Generator` and tensor
distribution parameters, so gradients can pass through a reparameterized
source distribution. The source model in
[`Examples/inverse/source_generation.py`](Examples/inverse/source_generation.py)
shows how to combine these primitives into six-component particle states.
Use the NumPy source path when reproducing older runs: a Torch generator uses
a different random stream even with the same seed.
`Examples/inverse/production_scale_laser_fit.py` selects the NumPy path by
default; pass `--source-generator torch --device cuda` to create and retain its
source tensor on the GPU. The run JSON records the selected generator, source
device, and source creation/staging time. The
[`benchmark report`](benchmarks/README.md) compares CPU and CUDA transport,
inverse-fit timing, accuracy, and chunk-size effects, with raw run records and
figures.

`StarkQuadrupole` implements the existing ideal TlF Stark lens with its packaged
potential curve; `MagneticHexapole.from_legacy(...)` maps the current ideal
hexapole model. `ElectricQuadrupole` is a simpler effective linear force.
`PolynomialElectrostaticLens` implements the factorized polynomial field used
by `ElectrostaticLensPolynomial`: a unit-voltage 2D potential polynomial times
an optional axial profile. Its default `legacy_force="fast"` follows the force
used in legacy trajectory propagation; `"full"` follows the legacy `force()`
method, including that method's approximate axial gradient.
`force_model="full_potential"` derives the Stark force from the fitted scalar
potential and includes both axial electric field and the profile's first and
second derivatives, so longitudinal velocity can change through the lens.
A tensor-native
`DoubleRichardsProfile` supports the axial fit used in the COMSOL lens example.
`PolynomialElectrostaticLens.from_legacy(...)` copies transverse and Stark
coefficients from an existing lens; pass a tensor-native axial profile when the
legacy profile uses NumPy. This is the repository's **fitted COMSOL model**,
not a reader for arbitrary 3D field grids.

Finite-length `Bore`, `TiltedBore`, and `PlateElectrodes` collision geometry can be passed in
`volumes=(...)`. With constant acceleration, event mode finds exact first
contacts for these built-in volumes, including a bore-wall crossing under
gravity. `TiltedBore` rotates the physical cylindrical side wall around the
lab x axis; its ends are open. Use `LensFrameSegment(force, field_region)` to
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
`n_steps`, especially if the fitted force is still appreciable at the cutoff.
The bore's minimum clearance is exact; plate clearance uses boundary
crossings and interior samples for its smooth survival weight. Regions with
other forces or custom volumes use probes within each numerical step.
`RectangularApertureFinite(z, width_x, width_y, plate_width_x, plate_width_y)`
models a thin rectangular hole in a plate with finite outer dimensions. A
particle passes through the hole or around either outer edge. Its hole and
plate widths can be differentiable tensors. The legacy class required both
outer coordinates to be beyond the plate bounds; the tensor class uses the
correct either-edge rule.
`collision_detection="nodes"` selects the former node-only behavior;
`collision_substeps` changes probe resolution for the numerical/custom fallback.
That fallback locates detected crossings on a cubic interpolation and can
miss an excursion entirely between probes. Check its collision results as
`n_steps` and `collision_substeps` increase. The field and
geometry remain separate components, so fitting lens voltage does not
implicitly change bore size. The tensor `Bore(x, y, start, stop, radius)` takes two axial endpoints;
the legacy `Bore` instead takes a start `z` and `length`. Large gradient graphs
retain integration intermediates, so use smaller
particle batches for inverse loops than for forward-only scans.

For precise contact coordinates in the fitted TlF lens, the [near-wall
convergence benchmark](benchmarks/README.md#near-wall-collision-location)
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

`compiled.rejection_records(result)` resolves collision indices to element
names for inspection. Force and volume spans must agree unless
`allow_span_mismatch=True` is set on the element. Low-level global forces such
as gravity can still be passed alongside compiled forces.

### Laser scan observation example

[`Examples/inverse/laser_scan_adapter.py`](Examples/inverse/laser_scan_adapter.py)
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
edges. [`chunked_laser_fit.py`](Examples/inverse/chunked_laser_fit.py) shows a
two-pass additive trace loss that recomputes one deterministic particle chunk
at a time to limit inverse-model memory use.
[`production_scale_laser_fit.py`](Examples/inverse/production_scale_laser_fit.py)
uses that method on the million-particle COMSOL-fit beamline with a synthetic
laser height/time trace. It defaults to the corrected full-potential force,
a separate fringe-field region, and fixed-step DOP853; flags retain the
historical `fast` force and select other integrators or lens tilt. It fits source vertical offset and lens voltage, then
checks an independent source seed and hard-pruned counts. The measured run,
including gradient checks, timings, and memory, is recorded in the
[inverse benchmark results](benchmarks/README.md#million-particle-synthetic-inverse-fit).
The [corrected full-potential rerun](benchmarks/README.md#million-particle-corrected-inverse-fit)
records the new field and integration settings separately from the historical
`fast` benchmark.
The [legacy API fit comparison](benchmarks/README.md#legacy-api-inverse-fit-comparison)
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

The [differentiable example index](Examples/differentiable/README.md) links
runnable tensor ports of an ideal Stark lens, the fitted COMSOL polynomial lens,
and the CeNTREX voltage scan. It also records their differences from the legacy
notebooks and the workflows that still use the original API.

## Benchmarks

Run `python benchmarks/run_benchmarks.py --output benchmarks/results/run.json`
from the repository root. The runner records seeded workload settings, numerical
error, forward and backward timings, memory, hardware, dependency versions, and
Git state. See [benchmark instructions](benchmarks/README.md) for comparisons
and larger workloads. Report a speedup only when the stored runs use equivalent
outputs, precision, and acceptable numerical error.
The [pruning benchmark](benchmarks/README.md#dense-versus-hard-pruned-propagation)
stores dense versus hard-pruned CPU/CUDA timings, survivor parity, and memory
for 10,000 to 1,000,000 particles under severe and mild collision loss.
