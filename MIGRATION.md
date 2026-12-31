# Moving to 0.6.0

The last version on PyPI before 0.6.0 is 0.4.2. Version 0.5.0 was only available
from the repository; its changes are listed under
[0.4.x to 0.5.0](#earlier-migration-04x-to-050) and also apply when moving from 0.4.x.

## The NumPy/SciPy API is removed

Use `centrex-trajectories>=0.4.2,<0.5` for code that needs it. Results of the
tensor API are checked against 0.4.2 in `tests/test_reference_0_4_2.py`.

| Old API | Tensor API |
|---|---|
| `Coordinates`, `Velocities` | one tensor `[particles, 6]` with `x, y, z, vx, vy, vz` |
| `Section`, `propagate_trajectories` | `propagate_z_hard(state, z_stop, forces=, apertures=, volumes=)` |
| `Force(0, -9.81 * mass, 0)` | `Gravity((0.0, -9.81, 0.0))`, an acceleration |
| `CircularAperture(x, y, z, r)` | `CircularAperture(z, radius, (x, y))` |
| `RectangularAperture(x, y, z, wx, wy)` | `RectangularAperture(z, wx, wy, (x, y))` |
| `RectangularApertureFinite(x, y, z, wx, wy, wxp, wyp)` | `RectangularApertureFinite(z, wx, wy, wxp, wyp, (x, y))` |
| `Bore(x, y, z, length, radius)` | `Bore(x, y, z, z + length, radius)` in `volumes=` |
| `PlateElectrodes(x, y, z, length, width, separation)` | `PlateElectrodes(x, y, z, z + length, width, separation)` in `volumes=`; `gap_axis="y"` for plates above and below the beam |
| `ElectrostaticQuadrupoleLens` | `Segment(start, stop, StarkQuadrupole(V, R, mass))` |
| `ElectrostaticLensPolynomial` | `Segment(start, stop, PolynomialElectrostaticLens(V, lens_coeffs_default, mass))` or `FittedPolynomialLens` |
| `MagnetostaticHexapoleLens` | `Segment(start, stop, MagneticHexapole.from_geometry(...))` |
| `LinearSection` with `spring_constant=k` | `Segment(start, stop, HarmonicForce(k / mass))` |
| `generate_random_coordinates_*`, `generate_random_velocities_*` | `source_generation.sample_normal`, `sample_uniform` |
| `plot_beamline` | `plot_beamline(forces=, apertures=, volumes=, result=)`, with the `plot` extra |

- A lens no longer brings its own bore or gravity. Pass the bore in `volumes=` and
  gravity in `forces=`.
- `lens_coeffs_default` moved to `centrex_trajectories.lens_data`.
  `fit_stark_potential`, `richards` and `double_richards_symmetric` stay in
  `centrex_trajectories.utils`.
- The `from_legacy` methods are gone, because the lens classes they converted are gone.
- PyTorch is a normal dependency. SciPy, numba, joblib and matplotlib are not installed any more.

## Step density and assemblies

The tensor propagation API now uses `steps_per_m` in place of `n_steps`.
Numerical resolution is selected independently for each active-force interval:
`ceil(interval_length_m * steps_per_m)`. Gravity-only and other declared
constant-acceleration intervals use an exact trajectory. This avoids changing
EQL resolution when a long drift is added downstream.
For a fitted polynomial EQL, use `FittedPolynomialLens` and pass it directly
or inside `Assembly(components=(...), alignment=Alignment(...))` through
`components=`. The component includes a separate physical bore, while the
field radius can include a numerical guard. Group an entrance aperture and
transport bore in the same assembly for a shared x/y offset and tilt about x
and y.

Both `propagate_z` and `propagate_z_hard` return an `integration_report`. Call
`to_markdown()` to inspect exact and numerical intervals, or `to_dict()` to
save run metadata. Pass `step_schedule=reference.integration_report.step_schedule`
when fitting continuous geometry parameters within a fixed interval ordering;
rebuild it after boundaries change order. The example scripts and notebooks
now use the tensor propagation API. The [new benchmark validation](benchmarks/README.md#current-api-one-million-particles-1-m-versus-10-m-2026-09-30)
records CPU/CUDA timing and confirms unchanged EQL steps for 1 m and 10 m
endpoints.

## Earlier migration: 0.4.x to 0.5.0

Version
0.5.0 kept the NumPy/SciPy `propagate_trajectories` entry point. It corrects ODE start-time handling and checks thin apertures at their actual
planes, so simulations that used ODE sections with apertures can change results.
Validate those predictions against your data before reusing saved outputs.

The new `centrex_trajectories.differentiable` module is a PyTorch API. It uses one floating tensor of shape `[particles, 6]` with columns
`[x, y, z, vx, vy, vz]` rather than `Coordinates` and `Velocities`. Its
`propagate_z` result retains particle order and IDs, final state and time, hard
and smooth survival, and requested plane samples. It does not return the legacy
`(section_data, Trajectories)` pair.

In the tensor API, custom forces return **acceleration** in m/s² from
`acceleration(time, state)`, not a `Force` in newtons. A `Segment(start, stop,
force)` limits a force to one longitudinal interval. Apertures are checked at
their own planes. The default output omits internal RK steps; set `z_save` for
specific planes or `record_path=True` for all steps. The fixed-step solver
requires a common starting z plane and positive longitudinal velocity. Refine
`steps_per_m` (`n_steps` in 0.5.0) to check numerical convergence for each use case.

Pass `Gravity()` as a global force for physical beamline runs; the tensor API
does not add it implicitly. Intervals containing only gravity (or no force)
now use exact constant-acceleration propagation to their next requested plane.
Intervals with a position-dependent force use RK4 unless `integrator=` selects
another method. Under constant
acceleration, built-in `Bore` and `PlateElectrodes` volumes use exact first-hit
events in the default `"events"` mode. The `"nodes"` mode and custom-volume
fallback retain their former sampling behavior. Saved `z_save` planes and hard
rejection time/state remain available in both paths.

The tensor `RectangularApertureFinite` represents a zero-thickness rectangular
hole in a plate with finite outer x/y dimensions. It accepts particles outside
either outer edge. The legacy class only accepted particles outside both x
and y bounds simultaneously, so switching to the tensor class can increase
transmission for paths that go around one side of the plate.

Finite-volume collisions now default to `collision_detection="events"` in both
tensor propagation functions. For changing forces and custom geometry, this
probes within each RK4 step and can change
survival counts compared with earlier 0.5.0 runs that checked nodes only. Use
`collision_detection="nodes"` to reproduce those runs. Increase `steps_per_m` or
`collision_substeps` to check fallback event resolution; a crossing entirely
between probes can still be missed. Hard-pruned results also include source-ordered
`rejection_state` and `rejection_time`, with NaNs for survivors.

For inverse modeling, define trainable tensors for source or component
parameters, compute your observable from the result, and call `.backward()` on
its loss. Use smooth survival for transmission objectives; hard pass/fail
survival has a discontinuous boundary and is intended for evaluation.

For input on the CPU, `propagate_z` runs compiled code if all elements are built-in
ones. Its gradients are first derivatives in reverse mode. A call with
`create_graph=True` raises an error that asks for `propagate_z(..., backend="torch")`.

See [the quick example](README.md#propagation) and
[`Examples/inverse/fit_source_and_beamline.py`](Examples/inverse/fit_source_and_beamline.py).


## Corrections that change results

- Lenses in `float32` gave positions wrong by up to several millimetres, because
  the Stark coefficients are too small for that precision. They now agree with
  `float64` to better than 0.1 µm. Tilted apertures in `float32` let some
  particles pass that they should stop.
- Wall checks between integration steps also find short contacts at the ends of
  tilted bores and the edges of plates. In a test beam close to the wall this
  added 17 losses to about 68,000 survivors.
- `PlateElectrodes` with a small constant acceleration along z could miss
  particles that hit the front of a plate.
- A particle that a force stops or sends to infinity counts as lost, with a
  `RuntimeWarning`. Before, it raised an error for the whole batch.
- Aperture sizes must be positive. An element wholly outside the propagation range
  raises an error, and so does a tilted aperture whose opening extends beyond it.
- `StarkQuadrupole` gives the same force for either sign of the voltage.
- `TlF()` and `BaF()` now have the masses of the isotopes 205Tl and 137Ba with 19F.
  The earlier values were 0.30% and 0.63% too high. Choose another isotope with
  `TlF(isotope=203)`, or pass `mass=` to reproduce older results.
- `PolynomialElectrostaticLens` in `"full"` mode had the wrong sign in its
  fringe-field term. `"fast"` and `"full_potential"` are unchanged.
- `MagneticHexapole.from_geometry` with `n` other than 3 now uses the force of that
  multipole instead of a hexapole.
- `DoubleRichardsProfile` returned NaN for its derivatives far outside the lens
  (0.3 m in `float32`, 2.4 m in `float64` for the default steepness), so a field
  segment that long lost all particles, with a warning.
- A subclass of a built-in volume with its own `signed_margin` was checked against
  the wall of the built-in shape between planes.
- `smooth_survival` could be close to 1 for particles that hit a `TiltedBore` where
  they cross one of its ends. `hard_survival` was not affected.
- The gradient of `propagate_z` by the tilt or position of a tilted aperture could
  be wrong where the crossing lay within 0.01% of the end of an integration step.
- A tilted aperture in a `BeamlineElement` or `Beamline` was treated as a solid
  volume and stopped too many particles: 2% of the survivors at 0.3 rad and 23% at
  0.8 rad in a test beam. Passed directly or in an `Assembly` it was correct.
- With `float32` particles, an element that ends at `z_stop` or starts at the source
  plane could be refused as outside the propagation range.
- `CompiledBeamline.rejection_records` failed for particles that a force stopped, and
  failed or gave wrong names if other elements were passed as well.
- NaN sizes or positions of built-in geometry, a nonfinite `z_stop` and nonfinite
  initial states raise an error. A bore with a NaN radius let every particle pass.
- An aperture in `volumes`, or a volume in `apertures`, raises a `TypeError`.
- The modules `rkn_integrators` and `plate_electrodes_profile`
  (`MemoryLightPlateElectrodes`) of 0.5.0 were removed. Use the integrators of
  `propagate_z` and `PlateElectrodes`.
