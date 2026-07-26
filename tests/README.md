# SpinToolkit_py test suite

Regression / sanity tests for the `spintoolkit` container image. The `spintoolkit_py` library
is a pre-compiled black box, so these tests are the way to confirm that a **new image version
has not silently broken behavior**: point the runner at a new tag and everything must stay green.

Pass/fail is decided by **analytic results, cross-method agreement, and sum rules** — not by
brittle stored "golden" numbers. The `linear_algebra` module is checked directly against numpy.

> **Fix-forward locks — expected failures on the released 1.6.2.** Some checks assert behavior
> that only exists in the *next* image build; they FAIL on 1.6.2 and PASS once the fix ships (bump
> the default tag below to the fixed image when it is released). Running the suite against 1.6.2 is
> therefore expected to report failures — that is the gate working, not a regression in the suite.
> The current locks are:
> - `test_linear_algebra` — the *"solve\* with a MATRIX right-hand side"* checks (overload-dispatch
>   bug in 1.6.1/1.6.2: a `Matrix` right-hand side raises `TypeError: … has no len()`). **6 checks.**
> - `test_energy` — `energy_dipole`/`energy_SUN` gradients, the `lattice(verbose=…)` flag, and
>   `release_free_memory()` (all new API in the next build).
> - `test_lattice` — the `lattice(verbose=…)` cell-printout flag.
> - `test_crystal` — space-group-honoring, input-cell-frame Wyckoff/site-symmetry, and the
>   reject-invalid-input-with-**exceptions** hardening. On 1.6.2 the invalid-input path still
>   `assert()`s, so this module **aborts** (reported as `CRASH(sig 6)`); the driver isolates each
>   module in its own process (see below), so that abort is contained and the other modules still run.

## Running

Everything runs *inside* the container. From this directory (or the repo root):

```bash
bash run_all_tests.sh                        # default image spintoolkit:1.6.2, all tests
bash run_all_tests.sh spintoolkit:1.7.0      # regression-check a NEW image build
bash run_all_tests.sh spintoolkit:1.6.2 test_linear_algebra test_lsw   # run a subset
SPINTOOLKIT_IMAGE=localhost/spintoolkit:1.6.2 bash run_all_tests.sh     # tag via env var
ENGINE=docker bash run_all_tests.sh          # force the engine (default: podman, else docker)
```

`run_all_tests.sh` autodetects `podman`/`docker`, mounts this folder as `/work`, and runs
`run_tests.py` in the container. `run_tests.py` runs **each `test_*.py` in its own subprocess**,
so a hard crash in one module (a C++ `assert`/`abort` or segfault, which a broken or older image
can trigger and which Python cannot catch) is contained and reported as `CRASH`, while the other
modules still run and a summary is still produced. It exits non-zero if any check fails or any
module crashes (suitable for CI). The whole suite runs in a couple of seconds.

To run one file interactively inside a container shell:

```bash
docker run --rm -v ${PWD}:/work:z -w /work spintoolkit:1.6.2 python3 test_linear_algebra.py
```

## What each file checks

| file | module | how correctness is judged |
|------|--------|---------------------------|
| `test_linear_algebra.py` | `solve`/`eig_sym`/`eig_gen`/`chol`/`svd`/`kron`, `Vec*`/`Mat*` | elementwise vs **numpy** (sign/gauge-ambiguous results checked by reconstruction/residual) |
| `test_spin_operators.py` | `spin_matrices`, `stevens_matrices`, `spin_cart2spherical` | SU(2) algebra (`[Sx,Sy]=iSz`, `S²=S(S+1)`), `O₂⁰=3Sz²−S(S+1)`, vs numpy spin matrices |
| `test_rotation.py` | `Mat3_rotation` | axis-angle vs Rodrigues, Euler-ZYZ vs `Rz Ry Rz`, `R vᵢ=v_f`, round-trips |
| `test_lattice.py` | `lattice`, `units`, `fourier_spin`, `lattice_angle2basis` | neighbor counts / shell lengths, coordinate round-trips, projector identities, unit constants, `verbose=` cell-printout flag |
| `test_crystal.py` | `Crystal` symmetry | requested space group honored (incl. magnetic-only sublattice, origin/axis settings), Wyckoff/site-symmetry in the **input-cell frame** (Pmmn `m..` vs `.m.`), symprec scale-invariance, invalid input rejected with exceptions |
| `test_energy.py` | `energy_dipole` / `energy_SUN` gradients | analytic gradient vs **central finite difference** (dipole Cartesian; SU(N) Wirtinger), optional-gradient default, `release_free_memory()` |
| `test_lsw.py` | LSW (dipole) | **analytic** FM / square-Néel / triangular-120° dispersions & energies, Goldstone modes, per-site DSSF sum rule, Bogoliubov `ω(k)=ω(−k)` |
| `test_glsw.py` | GLSW (SU(N)) | **cross-method**: S=½ ⇒ GLSW≡LSW (collinear **and** non-collinear 120°); value-pinned spin-1 ferroquadrupolar |
| `test_mc.py` | `mc_dipole`/`mc_Ising`, `specific_heat_bootstrap` | energy-trend / ground-state-approach (stochastic → seeded trend checks) |

Shared helpers live in `_sptk_test_utils.py` (numpy↔SpinToolkit converters, a PASS/FAIL
reporter with per-section crash isolation, an fd-level stdout suppressor, and the coupling-loop
helper). The `run_tests.py` driver discovers every `test_*.py`, aggregates, and reports.

`square_M.toml` (2-site Néel cell, used by `test_lsw.py`/`test_glsw.py`) and `triangular_K.toml`
(3-site 120° cell, used by the non-collinear tests in `test_lsw.py`/`test_glsw.py`) are
magnetic-cell definitions for the spin-wave tests.

## Conventions baked in (see the SpinToolkit docs)

- `add_2spin_XYZ` adds `+J Sᵢ·Sⱼ` → **J<0 is ferromagnetic, J>0 antiferromagnetic**.
- `optimize_spins_*` return the **classical energy density E/L** (spin magnitude S folded in).
- The Colpa regularizer `epsilon` shifts each mode up by ~ε (linear near a gapped point, ~√ε at
  a gapless one), so dispersion tolerances sit a little above ε.
- Gaussian broadening uses `sigma_or_eta = FWHM/2.35482`; `DSSF_GLSW` takes **no `R`** argument.

## Scope

Covered: linear algebra, spin operators, rotations, lattice geometry/units, crystal symmetry
analysis, classical energy gradients, LSW, GLSW, and Monte Carlo — the fast core, meant to run on
every commit / image bump.

**Not** covered (slow and/or route-off-box, out of scope for a quick gate): classical EOM
spin dynamics (the time-domain `DSSF_LSW` overload), multi-magnon continua (`maxeval` 1e5–1e7),
dense k-grids / powder averages, and the RPA/SSE modes.
