# SpinToolkit_py test suite

Regression tests for the `spintoolkit` container image. Point the runner at a new image tag;
everything must stay green. Correctness is judged mostly by analytic results, cross-method
agreement, sum rules and numpy rather than stored numbers. The suite targets the 1.7.0 API and fails on 1.6.2.

## Running

Everything runs inside the container (podman, else docker). The default image is the short name
`spintoolkit:<tag>`; tag the pulled image that way (GETTING_STARTED) or pass the full ghcr name:

```bash
bash run_all_tests.sh                        # image the docs advertise (spintoolkit:1.7.0)
bash run_all_tests.sh spintoolkit:1.7.1      # check a new image build
bash run_all_tests.sh test_lsw test_mc       # a subset
SPINTOOLKIT_IMAGE=localhost/spintoolkit:1.7.0 bash run_all_tests.sh
ENGINE=docker OMP_NUM_THREADS=2 bash run_all_tests.sh
```

`run_tests.py` runs each `test_*.py` in its own subprocess, so a crash in one module (an abort
or segfault) is reported as `CRASH` and the others still run. It exits non-zero on any failure.
`run_all_tests.sh` uses 2 OpenMP threads unless `OMP_NUM_THREADS` is set.
The suite takes about ten seconds.

## CI

`.github/workflows/tests.yml` runs the suite on pushes to `main` against the image the setup
instructions name. `doc_image_tag.sh` reads that tag from README, GETTING_STARTED and
CONTAINER_REF, and fails if they disagree (listing each `file:line`), name a non-release tag, or leave a
container command's image untagged; CI also fails when the image's `__version__` is not that tag. Release
order: publish the image, bump the tag in those files, then push.

## What each file checks

| file | checks |
|------|--------|
| `test_bindings.py` | result types (fields, positional unpacking, pickling), `orders`/`sigma`/`eta` validation, `DOS_LSW`/`DOS_GLSW` arguments and per-n bands, keyword-only and integer-strict arguments, model lifecycle (`simplify`, `finalize_parameters`), views vs copies |
| `test_linear_algebra.py` | `solve`, `eig_*`, `chol`, `svd`, `kron`, `Vec*`/`Mat*` vs numpy |
| `test_spin_operators.py` | spin matrices (SU(2) algebra), Stevens `O_2^0`, Cartesian↔spherical |
| `test_rotation.py` | `Mat3_rotation` vs Rodrigues and Euler ZYZ |
| `test_lattice.py` | neighbor counts, bond shells, coordinate round-trips, projector, units, `fourier_spin`, `k_map`, `vis` figures |
| `test_crystal.py` | space groups and settings, Wyckoff and site symmetry in the input frame, symprec invariance, species labels, invalid input |
| `test_energy.py` | `energy_dipole`/`energy_SUN` gradients vs finite differences along the sphere |
| `test_model.py` | g tensors and `magnetization`, Zeeman sign, `apply_g` scaling of DSSF (LSW and GLSW) and SSSF, `*_sym(bond=)` vs explicit bonds and the analytic energy, `simplify(tol=)` on a weak bond |
| `test_lsw.py` | analytic FM and Néel dispersions, 120° energy and folded bands, Goldstone modes, DSSF sum rule, Bogoliubov (para-unitary, zero modes), dispersion order, a bond to a site's own periodic image |
| `test_glsw.py` | S=½ GLSW equals LSW (collinear and 120°); FM handedness; value-pinned spin-1 ferroquadrupolar; finite-T detailed balance on a two-sublattice DM ferromagnet whose bands and residues differ at ±k (both solvers) |
| `test_continuum.py` | LSW vs GLSW 2- and 3-particle continua (easy-axis chain), budget convergence, reproducibility, orders add, no FM continuum, thermal 0-order |
| `test_mc.py` | annealing trends, `specific_heat_bootstrap`, `sync_energy`, Metropolis `sigma` and `tune_metropolis_step_size` |
| `test_dynamics.py` | precession phase and 4th-order convergence (RK4, Adams; RK4's exact step polynomial), conserved energy/\|s\|/S^z, damped relaxation, thermal sampling (gBAOAB, Heun) vs the Langevin function |
| `test_neutron.py` | `MagneticFormFactor` (tabulated ⟨j0⟩, ⟨j2⟩), `INS_intensity` projector (axis-aligned and oblique k, orthorhombic and triclinic cells), form factor and units, NaN at k = 0 |

`_sptk_test_utils.py` holds the numpy converters, the PASS/FAIL reporter and an fd-level stdout
suppressor. `square_M.toml` (2-site Néel cell) and `triangular_K.toml` (3-site 120° cell) are
lattice files for the spin-wave tests.

## Conventions used

- `add_2spin_XYZ(J=Vec3(Jx, Jy, Jz))` adds `Σ_a J_a S_i^a S_j^a`; with equal components, J < 0 is ferromagnetic.
- `optimize_spins_*` return the classical energy per site.
- `add_zeeman(b=)` adds `-b·m` with `m = -g S`; the default g is the identity.
- Broadening is `sigma = FWHM/2.35482` (Gaussian) or `eta` (Lorentzian), at most one, finite and
  ≥ 1e-16. Without either, a one-magnon `DSSF_*` returns the dispersion alone (a continuum order
  raises), `DOS_*` the band edges and `SSSF` the discrete Fourier transform.
- `orders={1: True}` is the one-magnon weight; keys 2, 3, 0 take an integration budget ≥ 10000;
  `{}` or `{1: False}` is the dispersion alone. The DOS takes `n=2|3` and `maxeval ≥ 10000`.
- `dynamics` needs one `seeds_local` entry per OpenMP thread.

## Not covered

Converged continua (the suite runs at the 10000 budget floor and 10×), the time-domain
`DSSF_LSW` overload, dense k-grids and powder averages, and Ctrl-C interruption.
