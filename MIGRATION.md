# Moving from 0.4.x to 0.5.0

The NumPy/SciPy `propagate_trajectories` entry point remains available. Version
0.5.0 corrects ODE start-time handling and checks thin apertures at their actual
planes, so simulations that used ODE sections with apertures can change results.
Validate those predictions against your data before reusing saved outputs.

The new `centrex_trajectories.differentiable` module is a separate, optional
PyTorch API. It uses one floating tensor of shape `[particles, 6]` with columns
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
`n_steps` to check numerical convergence for each use case.

Pass `Gravity()` as a global force for physical beamline runs; the tensor API
does not add it implicitly. Intervals containing only gravity (or no force)
now use exact constant-acceleration propagation to their next requested plane.
Intervals with a position-dependent force still use RK4. Under constant
acceleration, built-in `Bore` and `PlateElectrodes` volumes use exact first-hit
events in the default `"events"` mode. The `"nodes"` mode and custom-volume
fallback retain their former sampling behavior. Saved `z_save` planes and hard
rejection time/state remain available in both paths.

For a legacy polynomial electrostatic lens, use
`PolynomialElectrostaticLens.from_legacy(lens, mass=...)` with a tensor-native
axial profile if the original profile uses NumPy. The default `legacy_force`
setting matches the fast scalar force used by legacy ODE propagation;
`legacy_force="full"` follows the direct `force()` method. Pass physical bore or
plate boundaries separately through `volumes=(Bore(...), ...)`. Volume
collisions are sampled along the path, so refine `n_steps` near walls. The tensor
`Bore` accepts `start` and `stop` endpoints, while the legacy `Bore` accepts
`z` and `length`.

The tensor `RectangularApertureFinite` represents a zero-thickness rectangular
hole in a plate with finite outer x/y dimensions. It accepts particles outside
either outer edge. The legacy class only accepted particles outside both x
and y bounds simultaneously, so switching to the tensor class can increase
transmission for paths that go around one side of the plate.

Finite-volume collisions now default to `collision_detection="events"` in both
tensor propagation functions. For changing forces and custom geometry, this
probes within each RK4 step and can change
survival counts compared with earlier 0.5.0 runs that checked nodes only. Use
`collision_detection="nodes"` to reproduce those runs. Increase `n_steps` or
`collision_substeps` to check fallback event resolution; a crossing entirely
between probes can still be missed. Hard-pruned results also include source-ordered
`rejection_state` and `rejection_time`, with NaNs for survivors.

For inverse modeling, define trainable tensors for source or component
parameters, compute your observable from the result, and call `.backward()` on
its loss. Use smooth survival for transmission objectives; hard pass/fail
survival has a discontinuous boundary and is intended for evaluation. Install
the optional `differentiable` extra and select an appropriate PyTorch CUDA wheel
separately if using an NVIDIA GPU.

See [the quick example](README.md#differentiable-propagation-050) and
[`Examples/inverse/fit_source_and_beamline.py`](Examples/inverse/fit_source_and_beamline.py).
