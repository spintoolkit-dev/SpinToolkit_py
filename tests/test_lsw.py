"""Linear spin wave (LSW, dipole mode): analytic dispersions, ground-state energy,
Goldstone modes, the per-site DSSF sum rule, and a Bogoliubov (Colpa) diagonalization check.

Convention: ``add_2spin_XYZ`` adds ``+J S_i.S_j``, so J<0 is ferromagnetic and J>0 is
antiferromagnetic.  ``optimize_spins_dipole`` returns the classical energy density E/L (spin
magnitude S folded in).  The Colpa regularizer ``epsilon`` shifts each mode up by ~epsilon for
ordinary modes but by ~sqrt(epsilon) at a Bogoliubov zero mode (Goldstone at the ordering
wavevector), so dispersion tolerances sit above epsilon, and Goldstone tolerances above
sqrt(epsilon).
"""
import sys

import numpy as np
import spintoolkit_py as sptk

from _sptk_test_utils import Checker, add_xyz_shell, suppress_stdout

EPS = 1e-4
BROAD = 0.05 / 2.35482


def lsw_disp(model, R, k, epsilon=EPS):
    """1-magnon dispersion (sorted) at momentum k (r.l.u.)."""
    out = sptk.DSSF_LSW(model=model, R=R, T=0.0, k=k, omega_list=[0.0, 1.0],
                        eval_1magnon=True, maxeval_2magnon=0, maxeval_3magnon=0, maxeval_0magnon=0,
                        broadening="Gaussian", sigma_or_eta=BROAD, epsilon=epsilon)
    return np.sort(np.array(out[0]))


def test_fm_chain(chk):
    chk.section("Ferromagnetic Heisenberg chain (S=1/2, J=-1): exact LSW")
    S, J = 0.5, -1.0
    with suppress_stdout():
        latt = sptk.lattice(name="chain", l=[1])
        model = sptk.model_spin(S=S, mode="dipole", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(1,)], sptk.Vec3(J, J, J))
        model.simplify(False).build_mc_list(False)
        s_min, e_min = model.optimize_spins_dipole(20)
        R = model.init_LSW(s_min=s_min)

    # classical FM energy per site = J S^2 (one bond per site, n_i.n_j = +1)
    chk.close("e_min = J S^2 = -0.25", e_min, J * S * S, atol=1e-8)
    # exact magnon dispersion omega(k) = 2|J|S (1 - cos 2pi k) = 1 - cos 2pi k
    for kx in (0.0, 0.1, 0.25, 0.5, 0.75):
        disp = lsw_disp(model, R, [kx])
        analytic = 2 * abs(J) * S * (1 - np.cos(2 * np.pi * kx))
        chk.close(f"disp(k={kx}) = 1-cos(2pi k)", disp[0], analytic, atol=5e-4)
        chk.true(f"disp(k={kx}) >= 0", disp[0] >= -1e-9)
    # Goldstone at k=0: for the FM the regularizer shift is linear (measured exactly epsilon=1e-4)
    chk.true("Goldstone disp(0) < 1e-3", lsw_disp(model, R, [0.0])[0] < 1e-3)


def test_fm_chain_sum_rule(chk):
    chk.section("Easy-axis FM chain: per-site DSSF sum rule (1/N_k) sum_k int dw Tr S = S")
    S = 0.5
    with suppress_stdout():
        latt = sptk.lattice(name="chain", l=[1])
        model = sptk.model_spin(S=S, mode="dipole", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(1,)], sptk.Vec3(-0.5, -0.5, -1.0))  # easy-axis-z FM (gapped)
        model.simplify(False).build_mc_list(False)
        s_min, e_min = model.optimize_spins_dipole(20)
        R = model.init_LSW(s_min=s_min)

    omega = np.linspace(0.0, 4.0, 800)
    nk = 24
    total = 0.0
    for i in range(nk):
        k = [i / nk]
        out = sptk.DSSF_LSW(model=model, R=R, T=0.0, k=k, omega_list=omega.tolist(),
                            eval_1magnon=True, maxeval_2magnon=0, maxeval_3magnon=0, maxeval_0magnon=0,
                            broadening="Gaussian", sigma_or_eta=BROAD, epsilon=EPS)
        tr = np.array(out[1]) + np.array(out[2]) + np.array(out[3])
        total += np.trapz(tr, omega)
    sum_rule = total / nk
    chk.close("sum rule = S = 0.5", sum_rule, S, atol=0.01)


def test_square_afm(chk):
    chk.section("Square-lattice Neel AFM (S=1/2, J=1): omega = 4 J S sqrt(1-gamma^2)")
    S, J = 0.5, 1.0
    with suppress_stdout():
        latt = sptk.lattice(filename="square_M.toml")
        model = sptk.model_spin(S=S, mode="dipole", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(1, 0), (0, 1)], sptk.Vec3(J, J, J))
        model.simplify(False).build_mc_list(False)
        s_min, e_min = model.optimize_spins_dipole(30)
        R = model.init_LSW(s_min=s_min)

    # classical Neel energy per site = -(z/2) J S^2 = -2 J S^2 = -0.5
    chk.close("e_min = -(z/2) J S^2 = -0.5", e_min, -2 * J * S * S, atol=1e-8)

    def gamma(kx, ky):
        return 0.5 * (np.cos(2 * np.pi * kx) + np.cos(2 * np.pi * ky))

    for kx, ky in [(0.5, 0.0), (0.25, 0.0), (0.1, 0.3), (0.25, 0.25)]:
        disp = lsw_disp(model, R, [kx, ky])
        analytic = 4 * J * S * np.sqrt(max(0.0, 1 - gamma(kx, ky) ** 2))
        chk.close(f"disp({kx},{ky}) = 4JS sqrt(1-g^2)", disp.min(), analytic, atol=3e-3)
        chk.true(f"disp({kx},{ky}) >= 0", disp.min() >= -1e-9)
    # Goldstone at Gamma and at M = (0.5,0.5) (ordering wavevector folds them to zero).
    # At a gapless AFM point the Colpa regularizer shifts omega by ~2*sqrt(epsilon) = 0.02
    # (measured), not the linear ~epsilon of the FM; 0.03 is well below the ~2 bandwidth.
    chk.true("Goldstone at Gamma (< 0.03)", lsw_disp(model, R, [0.0, 0.0]).min() < 0.03)
    chk.true("Goldstone at M(0.5,0.5) (< 0.03)", lsw_disp(model, R, [0.5, 0.5]).min() < 0.03)


def test_triangular_120_afm(chk):
    chk.section("Triangular 120-degree AFM (S=1/2, J=1): NON-collinear, K-point magnetic cell")
    S, J = 0.5, 1.0
    with suppress_stdout():
        latt = sptk.lattice(filename="triangular_K.toml")  # 3-site K-point cell for 120-deg order
        model = sptk.model_spin(S=S, mode="dipole", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(1, 0), (0, 1), (1, 1)], sptk.Vec3(J, J, J))
        model.simplify(False).build_mc_list(False)
        s_min, e_min = model.optimize_spins_dipole(60)
        R = model.init_LSW(s_min=s_min)

    # classical 120-deg energy per site = (z/2) J S^2 cos(120) = 3 J S^2 (-1/2) = -(3/2) J S^2 = -0.375
    chk.close("e_min = -(3/2) J S^2 = -0.375", e_min, -1.5 * J * S * S, atol=1e-6)
    # Goldstone at the ordering wavevector K=(1/3,1/3) and at Gamma (measured shift ~0.015)
    chk.true("Goldstone at K(1/3,1/3) (< 0.03)", lsw_disp(model, R, [1.0 / 3, 1.0 / 3]).min() < 0.03)
    chk.true("Goldstone at Gamma (< 0.03)", lsw_disp(model, R, [0.0, 0.0]).min() < 0.03)
    for k in ([0.5, 0.0], [0.2, 0.1]):
        disp = lsw_disp(model, R, k)
        chk.true(f"disp{k} has 3 bands, all >= 0", disp.size == 3 and disp.min() >= -1e-9)


def test_honeycomb_xxz(chk):
    chk.section("Honeycomb easy-plane XXZ (S=1/2, J=1, Delta=0.8): e_min = -0.375")
    S, J, Delta = 0.5, 1.0, 0.8
    with suppress_stdout():
        latt = sptk.lattice(name="honeycomb", l=[1, 1])
        model = sptk.model_spin(S=S, mode="dipole", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(0, 0), (-1, 0), (-1, -1)],
                      sptk.Vec3(J, J, Delta * J), sub_src=0, sub_dst=1)
        model.simplify(False).build_mc_list(False)
        s_min, e_min = model.optimize_spins_dipole(30)
        R = model.init_LSW(s_min=s_min)
    # in-plane Neel: E/site = -(z/2) J S^2 (in-plane exchange, Delta<1 -> in-plane order) = -0.375
    chk.close("e_min = -(z/2) J S^2 = -0.375", e_min, -1.5 * J * S * S, atol=1e-6)
    # a couple of generic k just need to be real, non-negative dispersions
    for k in ([0.2, 0.1], [1.0 / 3, 1.0 / 3]):
        disp = lsw_disp(model, R, k)
        chk.true(f"honeycomb disp{k} >= 0", disp.min() >= -1e-6)


def test_bogoliubov(chk):
    chk.section("Bogoliubov (Colpa): bands >= 0, match DSSF disp; omega(k)==omega(-k) here")
    S, J = 0.5, 1.0
    with suppress_stdout():
        latt = sptk.lattice(filename="square_M.toml")
        model = sptk.model_spin(S=S, mode="dipole", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(1, 0), (0, 1)], sptk.Vec3(J, J, J))
        model.simplify(False).build_mc_list(False)
        s_min, e_min = model.optimize_spins_dipole(30)
        R = model.init_LSW(s_min=s_min)

    k = [0.2, 0.1]
    K, ktilde = latt.k2superlattice(k=k)
    Hk = sptk.generate_lsw_mat(model=model, ktilde=ktilde, R=R, epsilon=EPS)
    bog = sptk.Bogoliubov(Hk)
    disp_k = np.sort(np.array(bog[0]))
    disp_mk = np.sort(np.array(bog[1]))
    chk.true("Bogoliubov returns 6 objects", len(bog) == 6)
    # NOTE: omega(k)=omega(-k) is NOT a general property -- the para-(Colpa) transform is
    # non-unitary, and for orders that break inversion (chiral / skyrmion / field-canted) the
    # two branches genuinely differ. It holds here only because this square Neel AFM is
    # inversion-symmetric; the code returns disp_k and disp_mk separately precisely so the
    # asymmetric cases can be represented.
    chk.close("omega(k) == omega(-k) for this inversion-symmetric model", disp_k, disp_mk, atol=1e-8)
    chk.true("Bogoliubov disp >= 0", disp_k.min() >= -1e-9)
    # matches the DSSF-reported dispersion
    chk.close("Bogoliubov disp matches DSSF disp", disp_k, lsw_disp(model, R, k), atol=1e-6)


def main():
    chk = Checker("lsw")
    for fn in (test_fm_chain, test_fm_chain_sum_rule, test_square_afm,
               test_triangular_120_afm, test_honeycomb_xxz, test_bogoliubov):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
