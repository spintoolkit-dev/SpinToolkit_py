"""Generalized linear spin wave (GLSW, SU(N) mode).

Three checks:
  1. Cross-method identity (collinear): for S=1/2 (N=2), GLSW must reproduce the LSW magnon
     dispersion exactly (same Hilbert space) -- the strongest cross-check between the two solvers.
  2. Cross-method identity (NON-collinear): the same identity on a 120-degree triangular AFM,
     which exercises the non-collinear local-frame rotations that no other test hits.
  3. Spin-1 ferroquadrupolar triangular (bilinear-biquadratic): a genuinely GLSW regime that the
     dipolar LSW cannot describe -- value-pinned energy and K-point band.
"""
import sys

import numpy as np
import spintoolkit_py as sptk

from _sptk_test_utils import Checker, add_xyz_shell, suppress_stdout

EPS = 1e-4
BROAD = 0.05 / 2.35482


def lsw_disp(model, R, k):
    out = sptk.DSSF_LSW(model=model, R=R, T=0.0, k=k, omega_list=[0.0, 1.0],
                        eval_1magnon=True, maxeval_2magnon=0, maxeval_3magnon=0, maxeval_0magnon=0,
                        broadening="Gaussian", sigma_or_eta=BROAD, epsilon=EPS)
    return np.sort(np.array(out[0])), out


def glsw_disp(model, k):
    out = sptk.DSSF_GLSW(model=model, T=0.0, k=k, omega_list=[0.0, 1.0],
                         eval_1boson=True, maxeval_2boson=0, maxeval_3boson=0, maxeval_0boson=0,
                         broadening="Gaussian", sigma_or_eta=BROAD, epsilon=EPS)
    return np.sort(np.array(out[0])), out


def add_biquad_shell(model, latt, offsets, K, sub_src=0, sub_dst=0):
    for site_i in range(latt.total_sites()):
        coor_i, sub_i = latt.site2coor(site=site_i)
        if sub_i != sub_src:
            continue
        _, rti = latt.r2superlattice(coor=coor_i)
        for off in offsets:
            coor_j = [coor_i[d] + off[d] for d in range(len(off))]
            _, rtj = latt.r2superlattice(coor=coor_j)
            site_j = latt.coor2site(coor=coor_j, sub=sub_dst)
            model.add_biquadratic(K=K, site_i=site_i, site_j=site_j, rtilde_i=rti, rtilde_j=rtj)


def test_glsw_equals_lsw(chk):
    chk.section("S=1/2 square-lattice AFM: GLSW (N=2) == LSW dispersion")
    S, J = 0.5, 1.0
    off = [(1, 0), (0, 1)]
    with suppress_stdout():
        latt = sptk.lattice(filename="square_M.toml")
        # LSW
        ml = sptk.model_spin(S=S, mode="dipole", lattice=latt, verbose=False)
        add_xyz_shell(ml, latt, off, sptk.Vec3(J, J, J))
        ml.simplify(False).build_mc_list(False)
        s_min, el = ml.optimize_spins_dipole(30)
        R = ml.init_LSW(s_min=s_min)
        # GLSW
        mg = sptk.model_spin(S=S, mode="SU(N)", lattice=latt, verbose=False)
        add_xyz_shell(mg, latt, off, sptk.Vec3(J, J, J))
        mg.simplify(False).build_mc_list(False)
        Z_min, eg = mg.optimize_spins_SUN(30)
        mg.init_GLSW(Z_min=Z_min)

    chk.close("GLSW e_min == LSW e_min", eg, el, atol=1e-8)
    for k in ([0.5, 0.0], [0.25, 0.0], [0.1, 0.3], [0.25, 0.25]):
        dl, _ = lsw_disp(ml, R, k)
        dg, out_g = glsw_disp(mg, k)
        chk.true(f"GLSW returns 10-tuple at k={k}", len(out_g) == 10)
        # N=2 => same Hilbert space => bands agree to ~machine precision (measured ~1e-15)
        chk.close(f"GLSW bands == LSW at k={k}", dg, dl, atol=1e-6)
        # intensity (Sxx+Syy+Szz) non-negative
        inten = np.array(out_g[1]) + np.array(out_g[2]) + np.array(out_g[3])
        chk.true(f"GLSW intensity >= 0 at k={k}", np.all(inten >= -1e-9))


def test_glsw_equals_lsw_noncollinear(chk):
    chk.section("S=1/2 triangular 120-degree AFM: GLSW == LSW on a NON-COLLINEAR cell")
    S, J = 0.5, 1.0
    off = [(1, 0), (0, 1), (1, 1)]
    with suppress_stdout():
        latt = sptk.lattice(filename="triangular_K.toml")  # 3-site K-point (120-deg) magnetic cell
        ml = sptk.model_spin(S=S, mode="dipole", lattice=latt, verbose=False)
        add_xyz_shell(ml, latt, off, sptk.Vec3(J, J, J))
        ml.simplify(False).build_mc_list(False)
        s_min, el = ml.optimize_spins_dipole(60)
        R = ml.init_LSW(s_min=s_min)
        mg = sptk.model_spin(S=S, mode="SU(N)", lattice=latt, verbose=False)
        add_xyz_shell(mg, latt, off, sptk.Vec3(J, J, J))
        mg.simplify(False).build_mc_list(False)
        Z_min, eg = mg.optimize_spins_SUN(60)
        mg.init_GLSW(Z_min=Z_min)

    # 120-degree order exercises the non-collinear local-frame rotations (Mat3_rotation in LSW,
    # SU(N) frames in GLSW) -- a code path no other test hits. Both must still agree.
    chk.close("e_min == -(3/2) J S^2 = -0.375 (classical 120-deg)", el, -1.5 * J * S * S, atol=1e-6)
    chk.close("GLSW e_min == LSW e_min", eg, el, atol=1e-8)
    for k in ([1.0 / 3, 1.0 / 3], [0.5, 0.0], [0.2, 0.1], [0.0, 0.0]):
        dl, _ = lsw_disp(ml, R, k)
        dg, _ = glsw_disp(mg, k)
        chk.close(f"GLSW bands == LSW at k={k}", dg, dl, atol=1e-6)


def test_ferroquadrupolar(chk):
    chk.section("Spin-1 ferroquadrupolar triangular (bilinear-biquadratic): sanity")
    theta = -0.375 * np.pi
    J, K = float(np.cos(theta)), float(np.sin(theta))
    off = [(1, 0), (0, 1), (1, 1)]
    with suppress_stdout():
        latt = sptk.lattice(name="triangular", l=[1, 1])
        model = sptk.model_spin(S=1.0, mode="SU(N)", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, off, sptk.Vec3(J, J, J))
        add_biquad_shell(model, latt, off, K)
        model.simplify(False).build_mc_list(False)
        Z_min, e_min = model.optimize_spins_SUN(40)
        model.init_GLSW(Z_min=Z_min)

    chk.true("e_min is finite", np.isfinite(e_min))
    # value-pinned so a regression in the biquadratic/GLSW path is caught (deterministic,
    # director-orientation-independent -> reseed-invariant across image rebuilds).
    chk.close("FQ e_min pinned (-5.54328)", e_min, -5.54328, atol=2e-3)
    for k in ([0.0, 0.0], [1.0 / 3, 1.0 / 3], [0.5, 0.0]):
        disp, out = glsw_disp(model, k)
        chk.true(f"FQ disp{k} real & >= 0", np.all(np.isfinite(disp)) and disp.min() >= -1e-6)
    dK, _ = glsw_disp(model, [1.0 / 3, 1.0 / 3])
    chk.close("FQ band at K pinned (1.9887)", dK[0], 1.9887, atol=5e-3)


def main():
    chk = Checker("glsw")
    for fn in (test_glsw_equals_lsw, test_glsw_equals_lsw_noncollinear, test_ferroquadrupolar):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
