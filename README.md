# ion-orbit

## Running with current XGC output

The electrostatic tokamak workflow reads the standard files produced by XGC1
and XGCa. The triangle lookup is constructed locally from the original mesh.

Required inputs are `xgc.mesh.bp`, `xgc.equil.bp`, `xgc.bfield.bp` and
`xgc.units.bp`. When either electric-field factor is enabled, supply
`xgc.grad_rz.bp` and the selected 2D or 3D potential output. Use an XGC
build that retains gradient-matrix output.

Copy the repository's example `parameters.py` into your case directory and
edit it for the orbit resolution, surface, temperature scale,
gyroaveraging and electric-field factors. Ion mass, charge and the XGC time
step default to the values in `xgc.units.bp`. Set an explicit value to
override one of them.

Run from the desired orbit output directory. On Perlmutter, run the following command.

```bash
srun python /path/to/ion-orbit/main.py ./parameters.py --xgc xgc1 \
  --input-dir /path/to/xgc-run --pot-step 3000 --gpu-mode gpu
```

The parameter file is a required first argument (relative or absolute path).
A missing file aborts startup. The repository example is never selected
automatically, and no `PYTHONPATH` changes are needed.

For a surface scan, pass the same case file from each output directory.
Use `--surf-psin 0.992` to select the target normalized flux (0 < psi_N <= 1)
and `--Ti 400` to set the velocity-grid temperature scale in eV. Each option
defaults to its value in the case file. The case file's `configure()` parses
these options. To keep your existing settings, copy just that function from
the current example into your shared `parameters.py`. The `surf_psin` and `Ti`
attributes in `orbit.bp` record the requested values. The initialization log
also shows the mesh surface selected for that run.

Repeat `--pot-step` or configure `pot_steps=range(...)` to time-average the
reference potential. Numbered diagnostic files and the staged `xgc.3d.bp`
format are both supported. The toroidal mean is taken for XGC1.

With neither option set, the default is global step 3000. Use
`--pot-file other/xgc.3d.00100.bp` for an exact single-step file, including
a pre-averaged potential. Relative paths start at `--input-dir`. Use either
a file or global steps. An explicit command-line selection overrides the
configuration. Multi-step BP files require step selection. The `orbit.bp`
attributes record the resolved `pot_file` or ordered JSON list `pot_files`,
and `pot_steps` when known.

The generated `orbit.bp` includes the scaled nodal reference potentials and
mesh coordinates for orbit-flux. Its `bad_orb` vector matches the final
integration flags in `bad.txt`, in the same order as `steps_orb`. A value of
one indicates an integration problem. The physical loss classification is
reported separately in `lost.txt` when enabled.

### Optional exterior paths

Set `save_exterior=True` in the case file or pass `--save-exterior` with the
updated example configuration. This requires `bp_write=True` and
`determine_loss=True`. The default is off. Enabled runs add matching
`orbit_id` and actual `mesh_psin` attributes to `orbit.bp` and write
`orbit_exterior.bp` beside it. Keep the two files together.

For confined orbits, the saved forward path runs from the nominal surface
exit to the first detected reentry. For lost orbits, it runs to the last
valid state before field exit. Both use the accepted loss-detection pass,
including timestep retries. Lost orbits also
run backward from the nominal beginning for at most `max_step*nsteps` RK4
substeps at `-dt_xgc/nsteps`. Only forward loss detection contributes to
`lost.txt` and the exterior part of `tau.txt`. Field exit denotes the solver's
loss criterion, not a resolved wall intersection.

Index `start`, `steps`, `stop` and signed duration `tau` [s] by
`[(imu*nPphi+iPphi)*nH+iH, direction]`, forward 0 and backward 1.
Zero steps means absent. Stop codes are 0 for reentry, 1 for field exit
and -1 for the backward step limit. Read `trajectory[start:start+steps, :]`
for R [m], Z [m] and parallel velocity [m/s] in integration order.
Each branch retains at most `nt` states sampled from the solver's scratch
history every `nsteps` substeps, downsampled for long paths, plus the final
valid state within that cap. Sample spacing can vary.

The existing surface Fourier filter acts on
the entrance-surface Hamiltonian as before.

Use Python 3.10 or later, NumPy, SciPy, mpi4py and ADIOS2 2.10 or later.
Install CuPy for the GPU path. For a CUDA 13 environment use
`cupy-cuda13x` with a compatible CUDA driver and toolkit. On Perlmutter build
mpi4py against the loaded Cray MPICH programming environment. MPI-enabled
ADIOS2 is preferable for large orbit sets.

Use `--gpu-mode cpu` for a CPU run or `--gpu-mode auto` to select CUDA when
available on all ranks. A first run without `time.txt` uses equal orbit
partitions.

For flux-aligned gradient rows (`basis=0`), the conversion to R and Z uses
`bp_sign` from `xgc.equil.bp`. This preserves XGC's direction of increasing
psi when the poloidal field is reversed. Cylindrical rows (`basis=1`) use
the original derivatives directly.

## Integration progress

GPU progress is printed only for two-point integration and, when enabled,
loss detection. Each rank reports its node, GPU identifier and percentage
of local candidates processed in that stage. Each update is flushed after
a magnetic-moment batch finishes. A long batch can leave the percentage
unchanged for some time. Ranks also report when they finish integration
and start waiting for the others.

## Tests

```bash
python -m unittest discover -s tests
```

The BP integration test requires ADIOS2. The numerical mesh and reference
potential tests only require NumPy.
