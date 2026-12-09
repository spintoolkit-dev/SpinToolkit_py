# Changelog

## **SpinToolkit 1.7**

- v1.7.0 (12/04/2026)

    - **BREAKING**: Rename the package `spintoolkit_py` to `spintoolkit`.
    - **BREAKING**: More arguments are keyword-only, e.g. `model_spin(S=, mode=, lattice=)`, `optimize_spins_*(total_seeds=)`, `simplify()`, `change_dump_dir(dump_dir=)`, `SymOP.transform(r=)`.
    - **BREAKING**: `lattice` takes the superlattice matrix `basis_A=` (was `l=`; `l=[4,4]` → `basis_A=[[4,0],[0,4]]`) and can be built from a `Crystal` (`crystal=`). Lattice TOML files list the magnetic cell as one `cells` list (was `[[subN]]` blocks). `k_cut` takes `basis_a=` (was `lattice=`; pass `latt.basis_a`).
    - **BREAKING**: The bond offset `r̃ij` is now `r̃j - r̃i` everywhere (was `r̃i - r̃j`), so e.g. `all_bonds_on_lattice` returns the negated offset. `add_*` still take `rtilde_i`/`rtilde_j`: to rebuild an enumerated bond, pass its `r̃ij` as `rtilde_j` with `rtilde_i` zero.
    - **BREAKING**: The frequency-domain `DSSF_LSW`/`DSSF_GLSW` select spectra with `orders={n: ...}` (was `eval_1magnon`/`eval_1boson` and `maxeval_*`). `DOS_LSW`/`DOS_GLSW` take `n=`, `maxeval=`. Broadening in these and `SSSF` is `sigma=` (Gaussian) or `eta=` (Lorentzian) (was `broadening=`, `sigma_or_eta=`). `epsilon` is removed here and from `generate_*_mat`.
    - **BREAKING**: The frequency-domain `DSSF_*`, `DOS_*` and `SSSF` return `DSSFResult`, `DOSResult` and `SSSFResult`, which still unpack positionally. `SSSF` takes `model=` (was `lattice=`) and measures `S s_i` (or the moment), so with `apply_g=False` or g = 1 it is S² times the 1.6.2 value for unit `s`.
    - **BREAKING**: `finalize_parameters()` replaces `build_mc_list()` (after the optional `simplify()`) and is required before optimizing, energies, MC and `init_LSW`/`init_GLSW`. It freezes the Hamiltonian.
    - **BREAKING**: `add_zeeman(b=)` adds `-b·m` with `m = -g S` (was `h=`, adding `-h·S`; with the default g = 1, use `b = -h`). `add_dipolar` applies the assigned g tensors itself: `cal_dipolar_D` no longer takes `g`, so assign the old scalar g per site with `assign_gtensor(g=g·I, site=i)`. `add_dipolar` drops `use_fourier` and gains `demag=`. `spins_magnetization` → `model.magnetization(s=, apply_g=False)`.
    - **BREAKING**: At S = 1/2, which has no rank-2 terms, `add_site_Amatrix`, `add_site_Dvector` and dipole-mode `add_biquadratic` raise.
    - **BREAKING**: Renamed `k_cut.add_k`/`add_k_single`/`add_k_discrete`/`jump_k` → `add_segment`/`add_point`/`add_segment_discrete`/`move_to`, which take `k=` (was `k_new=`; the discrete one takes `basis_A=`, was `l=`); `min_len`/`max_len` → `min_dist`/`max_dist`; `mc_base.change_beta(beta)` → `change_temperature(T=1/beta)`; `Mat3.is_rotation_mat` → `is_special_orthogonal`; Stevens `O[m]` → `O(m=)`; `Crystal.position_index(r=)` takes a `Vec3`.
    - **BREAKING**: Removed `model_spin.E_shift`, `units.vacuum_permeability`, `Crystal(name=)` and the `SiteSymmetry()` constructor. `Crystal(types=)` takes strings.
    - **BREAKING**: Removed the immature RPA mode and `set_RPA_random` temporarily in this release.
    - `optimize_spins_*` default to `algorithm=9`. `is_orthogonal`/`is_unitary` default to `atol=1e-7` (was 1e-12).
    - New: site g tensors (`assign_gtensor`, `gtensor`, `magnetization`; `apply_g=` in `DSSF_*` and `SSSF`, default `True`).
    - New: symmetry-propagated terms (`add_*_sym(bond=)`, `assign_gtensor_sym`, `lattice.detect_crystal`, `lattice.all_symmetry_related_*`), `add_2spin_O2matrix`.
    - New: `dynamics` (LL, stochastic LL and Langevin integrators); `mc_*.sync_energy`; Metropolis `sigma=`/`p_fresh=` and `tune_metropolis_step_size` (dipole and SU(N)).
    - New: `INS_intensity`, `MagneticFormFactor`, `vis.plot_lattice`, `vis.plot_crystal`.

## **SpinToolkit 1.6**

- v1.6.2 (04/13/2026)

    - Enable biquadratic interactions in LSW (dipole mode).
    - Return the rotation matrices in `init_GLSW`.
    - Various minor improvements.

- v1.6.1 (03/29/2026)

    - Implement `all_bonds_for_site` and `all_bonds_on_lattice` member functions for `lattice` class.
    - Include `jupyter-nbconvert` in image.
    - No longer copy `lattice` folder to image.
    - Various minor improvements.

- v1.6.0 (02/03/2026)

    - **BREAKING**: Multiply prefactor 1/2π in the definition of DSSF to be more consistent with classical inelastic neutron scattering textbooks.
    - **BREAKING**: Change type of `basis_a` and `pos_sub` in `Crystal` class to be more consistent with `lattice` class.
    - Include linear equation solver for self-adjoint matrices. 
    - Various minor improvements.

## **SpinToolkit 1.5**

- v1.5.1 (01/12/2026)

    - Improve numerical stability of Stevens matrices generation.

- v1.5.0 (01/07/2026)

    - **BREAKING**: Rename `coor2supercell0` to `r2superlattice`.
    - **BREAKING**: Rename `k2superBZ` to `k2superlattice`.
    - **BREAKING**: Change key `Mi` to `rtilde_i`, and `Mj` to `rtilde_j` in `add_2spin_Jmatrix`, `add_2spin_XYZ`, `add_2spin_DM`, `add_biquadratic`.
    - **BREAKING**: Change key `k_tilde` to `ktilde` in `generate_lsw_mat` and `generate_glsw_mat`.
    - **BREAKING**: Change key `Hmat` to `H_ktilde` in `Bogoliubov`.

## **SpinToolkit 1.4**

- v1.4.2 (01/02/2026)

    Initial release of Docker image.
