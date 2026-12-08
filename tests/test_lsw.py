"""Linear spin wave (LSW, dipole mode): analytic dispersions, ground-state energy,
Goldstone modes, the per-site DSSF sum rule, and a Bogoliubov (Colpa) diagonalization check.

Convention: ``add_2spin_XYZ`` adds ``+J S_i.S_j``, so J<0 is ferromagnetic and J>0 is
antiferromagnetic.  ``optimize_spins_dipole`` returns the classical energy density E/L (spin
magnitude S folded in).  ``Bogoliubov`` deflates exact zero modes instead of regularizing, so
dispersions match the analytic forms to rounding and Goldstone modes are zero (measured 4e-16);
the tolerances below are 1e-8.
"""
import sys

import numpy as np
import spintoolkit as sptk

from _sptk_test_utils import Checker, add_xyz_shell, suppress_stdout, to_MatrixZ, to_np, trapezoid

SIGMA = 0.05 / 2.35482   # Gaussian width from a 0.05 FWHM


BAD_DISP = []  # momenta whose dispersion was not finite and ascending (as documented)


def check_disp(res, k):
    d = np.array(res.disp)
    if d.size == 0 or not np.all(np.isfinite(d)) or np.any(np.diff(d) < 0):
        BAD_DISP.append(k)
    return d


def lsw_disp(model, R, k):
    """1-magnon dispersion at momentum k (r.l.u.)."""
    return check_disp(sptk.DSSF_LSW(model=model, R=R, T=0.0, k=k, omega_list=[0.0, 1.0],
                                    orders={1: True}, sigma=SIGMA), k)


def test_fm_chain(chk):
    chk.section("Ferromagnetic Heisenberg chain (S=1/2, J=-1): exact LSW")
    S, J = 0.5, -1.0
    with suppress_stdout():
        latt = sptk.lattice(name="chain", basis_A=[[1]])
        model = sptk.model_spin(S=S, mode="dipole", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(1,)], sptk.Vec3(J, J, J))
        model.simplify(verbose=False).finalize_parameters(verbose=False)
        s_min, e_min = model.optimize_spins_dipole(total_seeds=20)
        R = model.init_LSW(s_min=s_min)

    # classical FM energy per site = J S^2 (one bond per site, n_i.n_j = +1)
    chk.close("e_min = J S^2 = -0.25", e_min, J * S * S, atol=1e-8)
    # exact magnon dispersion omega(k) = 2|J|S (1 - cos 2pi k) = 1 - cos 2pi k
    for kx in (0.0, 0.1, 0.25, 0.5, 0.75):
        disp = lsw_disp(model, R, [kx])
        analytic = 2 * abs(J) * S * (1 - np.cos(2 * np.pi * kx))
        chk.close(f"disp(k={kx}) = 1-cos(2pi k), one band", disp, [analytic], atol=1e-8)
        chk.true(f"disp(k={kx}) >= 0", disp[0] >= -1e-9)
    chk.true("Goldstone disp(0) == 0", abs(lsw_disp(model, R, [0.0])[0]) < 1e-8)


def test_fm_chain_sum_rule(chk):
    chk.section("Easy-axis FM chain: per-site DSSF sum rule (1/N_k) sum_k int dw Tr S = S")
    S = 0.5
    with suppress_stdout():
        # a two-site magnetic cell: per-cell normalization would give 2S, per-site gives S
        latt = sptk.lattice(name="chain", basis_A=[[2]])
        model = sptk.model_spin(S=S, mode="dipole", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(1,)], sptk.Vec3(-0.5, -0.5, -1.0))  # easy-axis-z FM (gapped)
        model.simplify(verbose=False).finalize_parameters(verbose=False)
        s_min, e_min = model.optimize_spins_dipole(total_seeds=20)
        R = model.init_LSW(s_min=s_min)

    omega = np.linspace(0.0, 4.0, 800)
    nk = 24
    total = 0.0
    for i in range(nk):
        k = [i / nk]
        res = sptk.DSSF_LSW(model=model, R=R, T=0.0, k=k, omega_list=omega.tolist(),
                            orders={1: True}, sigma=SIGMA)
        check_disp(res, k)
        tr = np.array(res.Sxx) + np.array(res.Syy) + np.array(res.Szz)
        total += trapezoid(tr, omega)
    sum_rule = total / nk
    chk.close("sum rule = S = 0.5", sum_rule, S, atol=0.01)


def test_square_afm(chk):
    chk.section("Square-lattice Neel AFM (S=1/2, J=1): omega = 4 J S sqrt(1-gamma^2)")
    S, J = 0.5, 1.0
    with suppress_stdout():
        latt = sptk.lattice(filename="square_M.toml")
        model = sptk.model_spin(S=S, mode="dipole", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(1, 0), (0, 1)], sptk.Vec3(J, J, J))
        model.simplify(verbose=False).finalize_parameters(verbose=False)
        s_min, e_min = model.optimize_spins_dipole(total_seeds=30)
        R = model.init_LSW(s_min=s_min)

    # classical Neel energy per site = -(z/2) J S^2 = -2 J S^2 = -0.5
    chk.close("e_min = -(z/2) J S^2 = -0.5", e_min, -2 * J * S * S, atol=1e-8)

    def gamma(kx, ky):
        return 0.5 * (np.cos(2 * np.pi * kx) + np.cos(2 * np.pi * ky))

    for kx, ky in [(0.5, 0.0), (0.25, 0.0), (0.1, 0.3), (0.25, 0.25)]:
        disp = lsw_disp(model, R, [kx, ky])
        analytic = 4 * J * S * np.sqrt(max(0.0, 1 - gamma(kx, ky) ** 2))
        # the 2-site cell folds k and k+M, and 1-g^2 is the same at both: two equal bands
        chk.close(f"disp({kx},{ky}) = 4JS sqrt(1-g^2), both bands", disp, [analytic, analytic], atol=1e-8)
        chk.true(f"disp({kx},{ky}) >= 0", disp.min() >= -1e-9)
    # Goldstone at Gamma and at M = (0.5,0.5) (the ordering wavevector folds them to zero)
    chk.close("both bands are Goldstone modes at Gamma", lsw_disp(model, R, [0.0, 0.0]), [0.0, 0.0], atol=1e-8)
    chk.close("both bands are Goldstone modes at M(0.5,0.5)", lsw_disp(model, R, [0.5, 0.5]), [0.0, 0.0], atol=1e-8)
    # just off Gamma the linear Goldstone branch is still exact
    chk.close("disp(0.01,0) = 4JS sqrt(1-g^2) near Gamma", lsw_disp(model, R, [0.01, 0.0]).min(),
              4 * J * S * np.sqrt(1 - gamma(0.01, 0.0) ** 2), atol=1e-8)


def test_triangular_120_afm(chk):
    chk.section("Triangular 120-degree AFM (S=1/2, J=1): NON-collinear, K-point magnetic cell")
    S, J = 0.5, 1.0
    with suppress_stdout():
        latt = sptk.lattice(filename="triangular_K.toml")  # 3-site K-point cell for 120-deg order
        model = sptk.model_spin(S=S, mode="dipole", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(1, 0), (0, 1), (1, 1)], sptk.Vec3(J, J, J))
        model.simplify(verbose=False).finalize_parameters(verbose=False)
        s_min, e_min = model.optimize_spins_dipole(total_seeds=60)
        R = model.init_LSW(s_min=s_min)

    # classical 120-deg energy per site = (z/2) J S^2 cos(120) = 3 J S^2 (-1/2) = -(3/2) J S^2 = -0.375
    chk.close("e_min = -(3/2) J S^2 = -0.375", e_min, -1.5 * J * S * S, atol=1e-6)
    # three Goldstone modes (Gamma and +-K of the crystal zone) all fold onto Gamma of the magnetic cell
    for k in ([1.0 / 3, 1.0 / 3], [0.0, 0.0]):
        d = lsw_disp(model, R, k)
        chk.true(f"all three bands are Goldstone modes at k={k}", d.size == 3 and np.max(np.abs(d)) < 1e-8)
    # away from Gamma: the crystal-zone band 3JS sqrt((1 - g)(1 + 2g)), g(q) = [cos 2pi q1 + cos 2pi q2 +
    # cos 2pi(q1 + q2)]/3, folded from q, q + Q and q - Q with Q = (1/3, 1/3); at (1/2, 0): 1, sqrt(10)/2, sqrt(10)/2
    def band(q):
        g = (np.cos(2 * np.pi * q[0]) + np.cos(2 * np.pi * q[1]) + np.cos(2 * np.pi * (q[0] + q[1]))) / 3
        return 3 * J * S * np.sqrt(max(0.0, (1 - g) * (1 + 2 * g)))

    for k in ([0.5, 0.0], [0.2, 0.1]):
        folded = sorted(band([k[0] + n / 3, k[1] + n / 3]) for n in (0, 1, -1))
        chk.close(f"disp{k} = the folded crystal-zone bands {np.round(folded, 4).tolist()}", np.sort(lsw_disp(model, R, k)),
                  folded, atol=1e-8)


def test_honeycomb_xxz(chk):
    chk.section("Honeycomb easy-plane XXZ (S=1/2, J=1, Delta=0.8): e_min = -0.375")
    S, J, Delta = 0.5, 1.0, 0.8
    with suppress_stdout():
        latt = sptk.lattice(name="honeycomb", basis_A=[[1, 0], [0, 1]])
        model = sptk.model_spin(S=S, mode="dipole", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(0, 0), (-1, 0), (-1, -1)],
                      sptk.Vec3(J, J, Delta * J), sub_src=0, sub_dst=1)
        model.simplify(verbose=False).finalize_parameters(verbose=False)
        s_min, e_min = model.optimize_spins_dipole(total_seeds=30)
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
        model.simplify(verbose=False).finalize_parameters(verbose=False)
        s_min, e_min = model.optimize_spins_dipole(total_seeds=30)
        R = model.init_LSW(s_min=s_min)

    k = [0.2, 0.1]
    K, ktilde = latt.k2superlattice(k=k)
    Hk = sptk.generate_lsw_mat(model=model, ktilde=ktilde, R=R)
    bog = sptk.Bogoliubov(Hk)
    disp_k = np.sort(np.array(bog[0]))
    disp_mk = np.sort(np.array(bog[1]))
    chk.true("Bogoliubov returns 6 objects", len(bog) == 6)
    # Inversion symmetry makes omega(k) = omega(-k) here; when it is broken the two may differ,
    # which is why disp_k and disp_mk are returned separately.
    chk.close("omega(k) == omega(-k) for this inversion-symmetric model", disp_k, disp_mk, atol=1e-8)
    chk.true("Bogoliubov disp >= 0", disp_k.min() >= -1e-9)
    # matches the DSSF-reported dispersion
    chk.close("Bogoliubov disp matches DSSF disp", disp_k, lsw_disp(model, R, k), atol=1e-6)
    # the +k and -k lists keep their order: a one-mode H = [[3, 0.5], [0.5, 1]] has
    # omega(+-k) = +-(3-1)/2 + sqrt(4 - 0.25)
    b1 = sptk.Bogoliubov(to_MatrixZ(np.array([[3.0, 0.5], [0.5, 1.0]], dtype=complex)))
    chk.close("Bogoliubov returns omega(k), then omega(-k)", [b1[0][0], b1[1][0]],
              [1.0 + np.sqrt(3.75), -1.0 + np.sqrt(3.75)], atol=1e-12)
    # a zero mode (stub: "a mode reported with omega = 0 has zero columns in X and Y"): H = diag(0, 2, 0, 2)
    b0 = sptk.Bogoliubov(to_MatrixZ(np.diag([0.0, 2.0, 0.0, 2.0]).astype(complex)))
    chk.close("H = diag(0, 2, 0, 2): omega(+-k) = {0, 2}", [sorted(b0[0]), sorted(b0[1])], [[0.0, 2.0], [0.0, 2.0]],
              atol=1e-12)
    zk, zmk = int(np.argmin(np.abs(b0[0]))), int(np.argmin(np.abs(b0[1])))
    chk.close("the zero mode's columns of X_k, Y_k, X_-k, Y_-k vanish",
              [to_np(b0[2])[:, zk], to_np(b0[4])[:, zk], to_np(b0[3])[:, zmk], to_np(b0[5])[:, zmk]],
              np.zeros((4, 2)), atol=1e-12)
    # the retained omega = 2 modes stay para-unitary and diagonalize H
    T0 = np.block([[to_np(b0[2]), to_np(b0[5]).conj()], [to_np(b0[4]), to_np(b0[3]).conj()]])
    keep = [1 - zk, 2 + (1 - zmk)]
    T0 = T0[:, keep]
    sz0 = np.diag([1.0, 1.0, -1.0, -1.0])
    H0 = np.diag([0.0, 2.0, 0.0, 2.0])
    chk.close("retained modes: T^H Sigma_z T = diag(1, -1) and T^H H T = diag(2, 2)",
              [T0.conj().T @ sz0 @ T0, T0.conj().T @ H0 @ T0], [np.diag([1.0, -1.0]), np.diag([2.0, 2.0])], atol=1e-12)
    # and they are eigenvectors: Sigma_z H T = T diag(omega_k, -omega_-k)
    chk.close("retained modes: Sigma_z H T = T diag(2, -2)", sz0 @ H0 @ T0, T0 @ np.diag([2.0, -2.0]), atol=1e-12)
    # T = [[X_k, Y_-k*], [Y_k, X_-k*]] is para-unitary and diagonalizes H
    Xk, Xmk, Yk, Ymk = (to_np(m) for m in bog[2:])
    T = np.block([[Xk, Ymk.conj()], [Yk, Xmk.conj()]])
    n = Xk.shape[0]
    sz = np.diag([1.0] * n + [-1.0] * n)
    chk.close("T^H Sigma_z T = Sigma_z", T.conj().T @ sz @ T, sz, atol=1e-10)
    chk.close("T^H H T = diag(omega_k, omega_-k)", T.conj().T @ to_np(Hk) @ T,
              np.diag(list(bog[0]) + list(bog[1])), atol=1e-10)


def test_self_image_bond(chk):
    chk.section("a bond from a site to its own periodic image: 1x1 cell vs 2x1 supercell")
    # kagome FM with J1, J2 and J3b; the reference J3b bond Bond(i=0, j=0, G=[1,0,0]) joins a site to its
    # own image in the 1x1 cell but two distinct sites in a 2x1 supercell. Folding the 1x1 bands at k and
    # k + (1/2,0,0) must reproduce the supercell bands at k. (The one-site FM chain above is the
    # analytic case: its bond also joins a site to its own image.)
    a = sptk.lattice_angle2basis(a=6.0, b=6.0, c=8.0, alpha=90.0, beta=90.0, gamma=120.0)
    cryst = sptk.Crystal(basis_a=a, pos_sub=[[0.5, 0.0, 0.0]], symbol="P -3", types=["Cu1+"])

    def bands(A, k, J3b=0.17):
        with suppress_stdout():
            latt = sptk.lattice(crystal=cryst, basis_A=A, verbose=False)
            h = sptk.model_spin(S=1.0, mode="dipole", lattice=latt, verbose=False)
            h.add_2spin_XYZ_sym(J=sptk.Vec3(-1.0, -1.0, -1.0), bond=sptk.Bond(i=1, j=2, G=[0, 0, 0]))
            h.add_2spin_XYZ_sym(J=sptk.Vec3(0.1, 0.1, 0.1), bond=sptk.Bond(i=1, j=0, G=[0, 0, 0]))
            h.add_2spin_XYZ_sym(J=sptk.Vec3(J3b, J3b, J3b), bond=sptk.Bond(i=0, j=0, G=[1, 0, 0]))
            h.simplify(verbose=False).finalize_parameters(verbose=False)
            R = h.init_LSW(s_min=sptk.Vec3List(latt.total_sites(), sptk.Vec3(0.0, 0.0, 1.0)), verbose=False)
        return np.sort(lsw_disp(h, R, k))

    I = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    k = [0.13, 0.27, 0.0]
    folded = np.sort(np.concatenate([bands(I, k), bands(I, [k[0] + 0.5, k[1], 0.0])]))
    chk.close("folded 1x1 bands == 2x1 supercell bands", folded,
              bands([[2, 0, 0], [0, 1, 0], [0, 0, 1]], k), atol=1e-10)
    # measured shifts -0.44, -0.19, -0.47: the self-image bond is a real coupling, not a constant
    chk.true("J3b moves the 1x1 bands", np.abs(bands(I, k) - bands(I, k, J3b=0.0)).min() > 0.1)


def test_dispersion_order(chk):
    chk.section("DSSFResult.disp is finite and ascending (every call above)")
    chk.true("every dispersion came back finite and ascending", not BAD_DISP, f"bad at {BAD_DISP}")


def main():
    chk = Checker("lsw")
    for fn in (test_fm_chain, test_fm_chain_sum_rule, test_square_afm,
               test_triangular_120_afm, test_honeycomb_xxz, test_bogoliubov,
               test_self_image_bond, test_dispersion_order):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
