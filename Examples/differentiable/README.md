# Differentiable propagation examples

Run these scripts from the repository root after installing the package. Forward counts use `propagate_z_hard` to remove
collided particles during the run. The ideal-lens example also uses dense
`propagate_z` for a smooth voltage gradient. The older notebook examples have
also been ported to the differentiable propagation API.

| Script | Related notebook or script | What it covers |
| --- | --- | --- |
| [`ideal_stark_lens.py`](ideal_stark_lens.py) | `Examples/EQL test.ipynb` | Ideal TlF quadrupole, source aperture, finite bore, detector crossing, and a voltage gradient. |
| [`comsol_polynomial_lens.py`](comsol_polynomial_lens.py) | `Examples/CeNTREX lens test extended beamline comsol field.ipynb` | Fitted 7×7 COMSOL transverse polynomial, double-Richards axial profile, beamline apertures, finite bore, and stage survival. |
| [`beamline_voltage_scan.py`](beamline_voltage_scan.py) | `Examples/CeNTREX_beamline.py` | Gaussian source, shields and apertures, ideal quadrupole, gravity, and a 0–30 kV scan with a no-lens reference. |
| [`aligned_eql_assembly.py`](aligned_eql_assembly.py) | Packaged COMSOL fit | One EQL component groups its fitted field and mechanical bore; an assembly applies a shared offset and tilt to the EQL, aperture, and transport bore, then prints the executed integration report. |

For a quick CPU run:

```powershell
python Examples/differentiable/ideal_stark_lens.py --device cpu
python Examples/differentiable/comsol_polynomial_lens.py --device cpu
python Examples/differentiable/beamline_voltage_scan.py --device cpu --voltage-points 4
python Examples/differentiable/aligned_eql_assembly.py --device cpu --particles 256
```

The scripts run on the CPU by default, with the compiled code where it applies.
Each accepts `--device cuda` when CUDA is available. Use `--help` for
particle counts, step densities, and seeds. Increase `--steps-per-m` to check
lens and bore convergence. The original beamline scan used millions of particles per repeat;
the quick defaults often have zero detector survivors and therefore cannot
estimate voltage gain. The COMSOL notebook likewise used a much larger batch,
so its quick port reports acceptance at each aperture even when the final
detector has zero counts.

The COMSOL script ports the **fitted polynomial field used for propagation** in
that notebook. It does not import an arbitrary raw 3D COMSOL grid. The notebook
also computes an mF=0 Stark fit using a separate Hamiltonian package; the
standalone script uses the repository's shipped TlF Stark polynomial because
those separately calculated fit coefficients are not stored with the example.
The voltage-scan port documents two other model choices in its source: a
dimensionally invalid legacy aperture radius is interpreted as 3.5 inches,
and a finite lens bore is included, so its survival counts need not match the
earlier saved results exactly.

The extended-beamline variants, Bayesian optimization notebooks, surrogate
pipeline, and raw COMSOL field-analysis notebook now use the same propagation
API. Notebook outputs saved before the port are marked as historical and need
to be regenerated before comparing numerical results. The separate
[`inverse`](../inverse/) examples demonstrate fitting a source and force
parameter and producing generic laser-height traces.
