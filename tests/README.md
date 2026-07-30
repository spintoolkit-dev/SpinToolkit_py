# SpinToolkit_py test suite

Regression / sanity tests for the `spintoolkit` container image. The `spintoolkit_py` library
is a pre-compiled black box, so these tests are the way to confirm that a **new image version
has not silently broken behavior**: point the runner at a new tag and everything must stay green.

Pass/fail is decided by **analytic results, cross-method agreement, and sum rules** — not by
brittle stored "golden" numbers. The `linear_algebra` module is checked directly against numpy.

> **API baseline — this suite targets the post-1.6.2 API and does not run on 1.6.2.** The
> bindings were rebuilt on nanobind and several signatures changed with it, so the suite is
> written against the current build (`spintoolkit:1.7.0.dev`, shipped as `spintoolkit:latest`)
> and will fail wholesale against the released 1.6.2 — that is a version mismatch, not a
> regression. What moved:
> - `spintoolkit_py.__version__` now exists. Its **absence** is how you detect 1.6.2 or older:
>   `getattr(sptk, "__version__", None)`.
> - `DSSF_*`/`DOS_*` take `orders={n: …}` instead of `eval_1magnon=`/`maxeval_n…=`, and
>   `eta=`/`sigma=` instead of `broadening=`/`sigma_or_eta=`.
> - `DSSF_*`/`DOS_*`/`SSSF` return the named `DSSFResult`/`DOSResult`/`SSSFResult` (which still
>   unpack positionally) instead of bare tuples.
> - `simplify`, `build_mc_list`, `optimize_spins_*`, `change_beta`, `change_dump_dir` and
>   `SymOP.transform` are keyword-only; `k_cut.add_k*`/`jump_k` take `k=` (was `k_new=`).
> - Integer arguments refuse a float, and `optimize_spins_*` default to `algorithm=9`.
> - `release_free_memory()` is **gone**. It existed only between 1.6.2 and 1.7.0, never shipped in
>   a release, and described the appetite of an integrator the library no longer uses.
>
> `test_bindings.py` pins this contract, including fix-forward guards that the *old* spellings
> stay rejected rather than silently ignored.
>
> The image also moved to Ubuntu 26.04 along the way, which brings Python 3.14 and **NumPy 2**;
> `scipy` is no longer present (it was only ever a transitive dependency, and nothing here uses
> it). The suite binds `np.trapezoid`/`np.trapz` at import rather than picking a side of that
> rename — see `trapezoid` in `_sptk_test_utils.py`.

## Running

Everything runs *inside* the container. From this directory (or the repo root):

```bash
bash run_all_tests.sh                        # default image spintoolkit:latest, all tests
bash run_all_tests.sh spintoolkit:1.7.0      # regression-check a NEW image build
bash run_all_tests.sh spintoolkit:latest test_linear_algebra test_lsw   # run a subset
SPINTOOLKIT_IMAGE=localhost/spintoolkit:latest bash run_all_tests.sh    # tag via env var
ENGINE=docker bash run_all_tests.sh          # force the engine (default: podman, else docker)
```

`run_all_tests.sh` autodetects `podman`/`docker`, mounts this folder as `/work`, and runs
`run_tests.py` in the container. `run_tests.py` runs **each `test_*.py` in its own subprocess**,
so a hard crash in one module (a C++ `assert`/`abort` or segfault, which a broken or older image
can trigger and which Python cannot catch) is contained and reported as `CRASH`, while the other
modules still run and a summary is still produced. It exits non-zero if any check fails or any
module crashes (suitable for CI). The whole suite runs in a few seconds.

## CI

`.github/workflows/tests.yml` runs the same suite on GitHub Actions against the image the setup
instructions advertise — not against a local dev build — so a green build means *what is on
`main` works with the image a new user actually downloads*. The tag is not written in the
workflow; it is read from the instruction files:

```bash
bash tests/doc_image_tag.sh    # -> the one tag README/GETTING_STARTED/CONTAINER_REF agree on
```

That script fails, with `file:line`, if those three disagree or advertise a non-release tag, so
docs-vs-code drift is a red build rather than something a reader discovers as a `TypeError`. It
is worth running by hand when bumping a release.

The workflow runs on pushes to `main` and on demand; it needs no credentials (the ghcr package is
public). It follows the project's release order — **publish the image, bump the tag in the
instruction files, then push** — so a red build means either the advertised image is not out yet
or something checked in genuinely broke. Do the tag bump in the *same* push that merges a branch
targeting a new image, or `main` goes red until it lands. It does *not* execute the tutorials; the suite never
imports them, so a green build is not a statement about them.

To run one file interactively inside a container shell:

```bash
docker run --rm -v ${PWD}:/work:z -w /work spintoolkit:latest python3 test_linear_algebra.py
```

## What each file checks

| file | module | how correctness is judged |
|------|--------|---------------------------|
| `test_bindings.py` | the Python-facing binding contract | `__version__` ⇄ banner, named result types (field ⇄ documented position, pickle round-trip), `orders`/`eta`/`sigma` validation incl. the `orders[0]`-at-`T=0` warning, keyword-only rule, integer strictness, view-vs-copy and chaining semantics |
| `test_linear_algebra.py` | `solve`/`eig_sym`/`eig_gen`/`chol`/`svd`/`kron`, `Vec*`/`Mat*` | elementwise vs **numpy** (sign/gauge-ambiguous results checked by reconstruction/residual) |
| `test_spin_operators.py` | `spin_matrices`, `stevens_matrices`, `spin_cart2spherical` | SU(2) algebra (`[Sx,Sy]=iSz`, `S²=S(S+1)`), `O₂⁰=3Sz²−S(S+1)`, vs numpy spin matrices |
| `test_rotation.py` | `Mat3_rotation` | axis-angle vs Rodrigues, Euler-ZYZ vs `Rz Ry Rz`, `R vᵢ=v_f`, round-trips |
| `test_lattice.py` | `lattice`, `units`, `fourier_spin`, `lattice_angle2basis` | neighbor counts / shell lengths, coordinate round-trips, projector identities, unit constants, `verbose=` cell-printout flag |
| `test_crystal.py` | `Crystal` symmetry | requested space group honored (incl. magnetic-only sublattice, origin/axis settings), Wyckoff/site-symmetry in the **input-cell frame** (Pmmn `m..` vs `.m.`), symprec scale-invariance, invalid input rejected with exceptions |
| `test_energy.py` | `energy_dipole` / `energy_SUN` gradients | analytic gradient vs **central finite difference** (dipole Cartesian; SU(N) Wirtinger), optional-gradient default |
| `test_continuum.py` | the sampled integrals behind `orders={2\|3\|0: budget}` | **cross-method**: at S=½ the LSW and GLSW continua are one integral sampled twice, and must agree — more tightly at a bigger budget; bit-for-bit reproducibility; a ferromagnet has no multi-particle weight; the 0-order term is thermal |
| `test_lsw.py` | LSW (dipole) | **analytic** FM / square-Néel / triangular-120° dispersions & energies, Goldstone modes, per-site DSSF sum rule, Bogoliubov `ω(k)=ω(−k)` |
| `test_glsw.py` | GLSW (SU(N)) | **cross-method**: S=½ ⇒ GLSW≡LSW (collinear **and** non-collinear 120°); value-pinned spin-1 ferroquadrupolar |
| `test_mc.py` | `mc_dipole`/`mc_Ising`, `specific_heat_bootstrap` | energy-trend / ground-state-approach (stochastic → seeded trend checks) |

Shared helpers live in `_sptk_test_utils.py` (numpy↔SpinToolkit converters, a PASS/FAIL
reporter with per-section crash isolation, an fd-level stdout suppressor **and** capturer — the
library's stream is bound at import time, so `redirect_stdout` misses it — and the coupling-loop
helper). The `run_tests.py` driver discovers every `test_*.py`, aggregates, and reports.

`square_M.toml` (2-site Néel cell, used by `test_lsw.py`/`test_glsw.py`) and `triangular_K.toml`
(3-site 120° cell, used by the non-collinear tests in `test_lsw.py`/`test_glsw.py`, and by
`test_bindings.py` for a result whose components are all different) are magnetic-cell definitions
for the spin-wave tests.

## Conventions baked in (see the SpinToolkit docs)

- `add_2spin_XYZ` adds `+J Sᵢ·Sⱼ` → **J<0 is ferromagnetic, J>0 antiferromagnetic**.
- `optimize_spins_*` return the **classical energy density E/L** (spin magnitude S folded in).
- The Colpa regularizer `epsilon` shifts each mode up by ~ε (linear near a gapped point, ~√ε at
  a gapless one), so dispersion tolerances sit a little above ε.
- Broadening is `sigma=FWHM/2.35482` (Gaussian) or `eta=` (Lorentzian) — at most one, and
  omitting both returns the dispersion / band edges with no structure factor at all.
- `orders={1: True}` is the 1-magnon weight; keys 2/3/0 take an integration budget ≥ 10000. An
  empty `orders` is refused — `{1: False}` is the explicit "dispersion alone" spelling. The DOS
  takes exactly one of `{2: …}` / `{3: …}` (each continuum has its own band edges).
- `orders[0]` (the thermal 0-magnon/0-boson continuum) carries no weight at `T=0`; the library
  warns on stdout and leaves it out rather than raising, so one `orders` dict survives a
  temperature sweep through zero.
- `DSSF_GLSW` takes **no `R`** argument.

## Scope

Covered: the binding contract, linear algebra, spin operators, rotations, lattice geometry/units,
crystal symmetry analysis, classical energy gradients, LSW, GLSW, the multi-particle continua, and
Monte Carlo — the fast core, meant to run on every commit / image bump.

**Not** covered (slow and/or route-off-box, out of scope for a quick gate): classical EOM
spin dynamics (the time-domain `DSSF_LSW` overload), *converged* multi-magnon continua
(`test_continuum.py` runs at the 10000 budget floor and 10× it — enough to show the sampler
converges, not the 1e5–1e7 a figure needs), dense k-grids / powder averages, and the RPA/SSE
modes. Also not covered: Ctrl-C interruption of a long call and
re-initializing the extension in one process, both of which need a dedicated subprocess harness.
