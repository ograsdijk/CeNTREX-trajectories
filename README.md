[![Python versions on PyPI](https://img.shields.io/pypi/pyversions/centrex-trajectories.svg)](https://pypi.python.org/pypi/centrex-trajectories/)
[![CeNTREX-trajectories version on PyPI](https://img.shields.io/pypi/v/centrex-trajectories.svg "CeNTREX-trajectories on PyPI")](https://pypi.python.org/pypi/centrex-trajectories/)


# CeNTREX-trajectories
Code for simulating CeNTREX trajectories

## Installation
Install from PyPI (Python 3.11 to 3.14):
```
pip install centrex-trajectories
```

## Changes in 0.4.2
Final release of this API, with fixes for ODE sections:
* `CircularAperture`, `RectangularAperture` and `RectangularApertureFinite` are checked where the particle crosses the aperture plane. In 0.4.1 an aperture inside an ODE section raised an `AssertionError`, and one exactly at the section entrance rejected every particle.
* Vectorized ODE sections append their statistics instead of replacing those of earlier sections, count collisions correctly, and accept one start time per particle.
* `PlateElectrodes` work inside ODE sections; before, every particle was rejected. The plates are treated as solid between their ends, so particles can also hit the front and side edges. Ballistic sections still only check the inner faces.
* When no particles are left, the remaining sections report zero trajectories and a throughput of 0 instead of raising an error.
* An ODE section can be the first section of a beamline.
* Particles that do not move towards the end of an ODE section raise a `ValueError`.

Particle masses:
* `TlF` and `BaF` take an `isotope`, for example `TlF(isotope=203)` or `BaF(isotope=138)`. The defaults are 205Tl and 137Ba; the stable isotopes of both are available. This sets the mass only: the Stark potential of the lenses is the same for all isotopes.
* The default `force` is gravity for the given particle. Before, it always used the TlF mass, so BaF fell 43% too fast unless `force` was passed.
* The masses are now those of the isotopes, including 19F. The earlier values were 0.30% and 0.63% too high. Trajectories in lenses change slightly; pass `TlF(mass=3.730446e-25)` or `BaF(mass=2.6052e-25)` to reproduce older results.

Other fixes:
* `z_save` positions at a section end could turn trajectories into NaN, and positions inside an ODE section could stop the run. ODE sections still do not save extra states at `z_save`.
* A `Bore` only acts between its own ends in ODE, vectorized and linear sections. Before, its start and end were ignored there. In an ODE section, particles that enter outside the bore are now always rejected; 0.4.1 missed those whose z was rounded to just below the entrance, so collision counts per section can change.
* Linear sections find short grazing contacts with a `Bore`, and accept thin apertures.
* Ballistic `PlateElectrodes` find hits caused by a transverse force.
* `RectangularApertureFinite` lets particles pass beside the plate on any side. Before, they had to clear it in both x and y.
* `MagnetostaticHexapoleLens` has a `remanence` argument for the strength of the magnet material in tesla. The default of 1 T is the value that was fixed before.
* `MagnetostaticHexapoleLens` sections run again, and `n` other than 3 now gives the field and force of that multipole. Before, the field shape and force were always those of a hexapole. The `n=1` field strength was about half of what it should be.
* Vectorized ODE sections end at the section end when a force acts along z. Before, they used the initial velocity to set the flight time, so particles stopped before or beyond it. Particles turned around by the force are counted as lost.
* Vectorized sections with objects other than a `Bore` raise a clear error. The bore is only checked at the `n_steps` fixed steps, so use enough steps to resolve short bores and grazing hits.
* Linear sections with a force that slows particles along z use the right exit time when looking for `Bore` hits.
* ODE sections find particles that briefly leave a `Bore` and come back within one solver step. This limits the step size, so `Bore` sections take somewhat longer.
* ODE sections of zero length, such as a lens in a scan over its length, are treated as free flight instead of raising an error.
* Newer versions of numba are allowed, which adds support for Python 3.14.
* `from centrex_trajectories import *` works.
* Several example notebooks passed `Gravity(0, -9.81, 0)`. `Gravity` is a force in newtons, so it has to be `Gravity(0, -9.81 * particle.mass, 0)`; without the mass, every particle is thrown off course. These and other errors in the examples are fixed.
* `plot_beamline` scales correctly for apertures at negative positions and for beamlines without apertures.
* `ElectrostaticLensPolynomial.force` had the wrong sign in its fringe-field term. This affects vectorized sections and direct calls. Normal ODE sections use `force_fast_scalar`, which neglects the axial fringe field and is unchanged.

## Sections
The beamline is split into sections specified with `Section`, which can be used as follows:
```Python
fourK = Section(
    name="4K shield",
    objects=[CircularAperture(x=0, y=0, z=5e-2, r=5e-3)],
    start=0,
    stop=10e-2,
    save_collisions=False,
    propagation_type=PropagationType.ballistic,
)
sections = [fourK]
```
This defines a section called `4K shield`, which runs from `z = 0 m -> 10e-2 m`. Collisions aren't
saved, the `propagation_type` is ballistic and it contains a single circular aperture at `z = 5e-2 m`,
centered around the z axis with a radius of 5 mm.

## Collision objects
The following objects are defined for collisions:
* `CircularAperture(x: float, y: float, z: float, r: float)`
* `RectangularAperture(x: float, y: float, z: float, wx: float, wy: float)`
* `RectangularApertureFinite(x: float, y: float, z: float, wx: float, wy: float, wxp: float, wyp: float)`
* `PlateElectrodes(x: float, y: float, z: float, length: float, width: float, separation: float)`
* `Bore(x: float, y: float, z: float, length: float, radius: float)`

Custom collision objects can be defined; they should inherit from `BeamlineObject`, and need these functions:
* `check_in_bounds(start: float, stop: float)` which returns a boolean specifying whether the object fully resides inside the section
* `get_acceptance(start: Coordinates, stop: Coordinates, vels: Velocities, acceleration: Acceleration)` which returns a boolean array specifying which trajectories make it through the object; `stop` and `vels` are the values at the object
* `collision_event_function(x: float, y: float, z: float)`, only needed in ODE sections, which goes from negative to positive when a particle hits the object

## Propagation types
There is support for ballistic and ODE solver trajectories, which is specified on a per section basis through `Section.propagation_type`
* `PropagationType.ballistic` assumes a constant acceleration, such as gravity
* `PropagationType.ode` needs a defined force function in the section and uses `scipy.integrate.solve_ivp` to calculate the trajectory
* `PropagationType.ode_vectorized` needs a defined force function as well, and propagates all particles together with a fixed number of steps
* `PropagationType.linear` is used by `LinearSection`, for a linear restoring force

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