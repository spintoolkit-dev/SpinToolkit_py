"""Model terms that change what is measured: g tensors, the Zeeman sign, symmetry-propagated couplings,
and the simplify(tol=) threshold.

  * g tensors: ``m_i = -g_i S_i``. ``magnetization``, the DSSF and the SSSF report the moment when
    ``apply_g=True`` (the default) and the bare spin otherwise. With the same diagonal g on every site,
    each diagonal structure-factor component scales by g_aa^2 and the magnetization by -g_aa. The
    default g is the identity.
  * Zeeman: ``add_zeeman(b=)`` adds ``-b.m_i = +b.g_i S_i``, so with g = 1 a spin anti-aligns with b.
  * ``*_sym(bond=)`` adds a coupling on every bond symmetry-equivalent to the reference bond; on a
    square lattice it must reproduce the explicit nearest-neighbor shell.
  * ``simplify(tol=)`` drops couplings below tol; the default keeps a 1e-9 bond.
"""
import sys

import numpy as np
import spintoolkit as sptk

from _sptk_test_utils import Checker, add_xyz_shell, suppress_stdout

SIGMA = 0.05


def chain(S=1.0, mode="dipole", l=1):
    with suppress_stdout():
        latt = sptk.lattice(name="chain", basis_A=[[l]], verbose=False)
        model = sptk.model_spin(S=S, mode=mode, lattice=latt, verbose=False)
    return latt, model


def test_gtensor_and_magnetization(chk):
    chk.section("g tensor: default identity, copy semantics, m = -g S in magnetization")
    latt, model = chain(S=0.5, l=2)
    g0 = model.gtensor(site=0)
    chk.true("default g is the identity",
             all(g0[i, j] == (1.0 if i == j else 0.0) for i in range(3) for j in range(3)))
    # a general (non-symmetric) g on site 0, so g and its transpose differ; site 1 keeps g = 1
    G0 = np.array([[2.0, 0.5, 0.1], [-0.3, 3.0, 0.2], [0.4, -0.2, 1.5]])
    model.assign_gtensor(g=sptk.Mat3(*G0.ravel()), site=0)
    g = model.gtensor(site=0)
    chk.close("assign_gtensor is read back entry by entry (row by row)",
              [[g[i, j] for j in range(3)] for i in range(3)], G0, atol=0.0)
    g[0, 0] = 99.0
    chk.true("gtensor() returns a copy", model.gtensor(site=0)[0, 0] == 2.0)
    with suppress_stdout():
        model.simplify(verbose=False).finalize_parameters(verbose=False)
    s = sptk.Vec3List(2, sptk.Vec3(0.48, 0.6, 0.64))   # unit vectors on two sites
    s[1] = sptk.Vec3(0.0, 0.8, 0.6)
    # mean per site: S (s0 + s1)/2 = (0.12, 0.35, 0.31); moment -(g0 S s0 + S s1)/2
    chk.close("bare magnetization = mean S s (S = 1/2)", model.magnetization(s=s, apply_g=False),
              [0.12, 0.35, 0.31])
    s0, s1 = np.array([0.48, 0.6, 0.64]), np.array([0.0, 0.8, 0.6])
    chk.close("moment = mean of -g_i S s_i (g acting on S, not g^T), each site with its own g",
              model.magnetization(s=s), -(G0 @ (0.5 * s0) + 0.5 * s1) / 2)


def test_zeeman_sign(chk):
    chk.section("Zeeman: -b.m with m = -g S, i.e. +b.g S per site")
    latt, model = chain(S=1.0)
    model.assign_gtensor(g=sptk.Mat3(2, 0, 0, 0, 2, 0, 0, 0, 2), site=0)
    model.add_zeeman(b=sptk.Vec3(0.0, 0.0, 0.5), site=0)
    with suppress_stdout():
        model.simplify(verbose=False).finalize_parameters(verbose=False)
    up = sptk.Vec3List(1, sptk.Vec3(0.0, 0.0, 1.0))
    dn = sptk.Vec3List(1, sptk.Vec3(0.0, 0.0, -1.0))
    chk.close("e(s along +b) = +b g S = +1", model.energy_dipole(s=up), 1.0)
    chk.close("e(s against b) = -b g S = -1", model.energy_dipole(s=dn), -1.0)
    s_min, e_min = model.optimize_spins_dipole(total_seeds=4)
    chk.true("the ground state anti-aligns the spin with b (moment along b)", s_min[0][2] < -0.999)
    chk.close("ground-state energy -1", e_min, -1.0, atol=1e-9)

    # a non-symmetric g: e(s) = b^T g (S s), minimized by s along -g^T b
    latt, model = chain(S=1.0)
    G = np.array([[2.0, 0.5, 0.1], [-0.3, 3.0, 0.2], [0.4, -0.2, 1.5]])
    b = np.array([0.1, -0.2, 0.3])
    model.assign_gtensor(g=sptk.Mat3(*G.ravel()), site=0)
    model.add_zeeman(b=sptk.Vec3(*b), site=0)
    with suppress_stdout():
        model.simplify(verbose=False).finalize_parameters(verbose=False)
    sv = np.array([0.48, 0.6, 0.64])
    chk.close("non-symmetric g: e(s) = b^T g S s", model.energy_dipole(s=sptk.Vec3List(1, sptk.Vec3(*sv))),
              float(b @ G @ sv))
    s_min, e_min = model.optimize_spins_dipole(total_seeds=4)
    gtb = G.T @ b
    chk.close("non-symmetric g: the ground state points along -g^T b", [s_min[0][i] for i in range(3)],
              -gtb / np.linalg.norm(gtb), atol=1e-6)
    chk.close("non-symmetric g: ground-state energy -S |g^T b|", e_min, -np.linalg.norm(gtb), atol=1e-9)


def _fm_chain_with_g(g, mode="dipole"):
    """S=1 FM chain held by a field along (1,1,1), so S tilts along -g^T b; g on its single site. In SU(N) mode
    (N = 3) the GLSW frames are set and R and s_min are None."""
    latt, model = chain(S=1.0, mode=mode)
    add_xyz_shell(model, latt, [(1,)], sptk.Vec3(-1.0, -1.0, -1.0))
    model.assign_gtensor(g=g, site=0)
    model.add_zeeman(b=sptk.Vec3(0.2, 0.2, 0.2), site=0)
    with suppress_stdout():
        model.simplify(verbose=False).finalize_parameters(verbose=False)
        if mode != "dipole":
            Z_min, _ = model.optimize_spins_SUN(total_seeds=4)
            model.init_GLSW(Z_min=Z_min)
            return latt, model, None, None
        s_min, _ = model.optimize_spins_dipole(total_seeds=4)
        R = model.init_LSW(s_min=s_min)
    return latt, model, R, s_min


SLOTS = ("Sxx", "Syy", "Szz", "SxyPyx_R", "SyzPzy_R", "SzxPxz_R", "SxyMyx_I", "SyzMzy_I", "SzxMxz_I")
PAIRS = ((0, 1), (1, 2), (2, 0))
G_NONSYM = np.array([[2.0, 0.5, 0.0], [-0.3, 3.0, 0.4], [0.2, 0.0, 1.5]])   # g != g^T


def _slots(res):
    return np.array([np.asarray(getattr(res, n), dtype=float) for n in SLOTS])


def _tensor(v):
    """S^ab from the nine slots S^aa, Re(S^ab + S^ba), Im(S^ab - S^ba) (its Hermitian part, which they fix)."""
    H = np.zeros(v.shape[1:] + (3, 3), complex)
    for a in range(3):
        H[..., a, a] = v[a]
    for n, (a, b) in enumerate(PAIRS):
        H[..., a, b] = (v[3 + n] + 1j * v[6 + n]) / 2
        H[..., b, a] = np.conj(H[..., a, b])
    return H


def _to_slots(T):
    return np.array([T[..., a, a].real for a in range(3)] + [(T[..., a, b] + T[..., b, a]).real for a, b in PAIRS]
                    + [(T[..., a, b] - T[..., b, a]).imag for a, b in PAIRS])


def test_apply_g_spectra(chk):
    chk.section("apply_g: moments m_i = -g_i S s_i (nonsymmetric g); DSSF as g S g^T, SSSF from its definition")
    gm = sptk.Mat3(*G_NONSYM.ravel())   # row by row
    latt, model, R, s_min = _fm_chain_with_g(gm)
    omega = np.linspace(0.0, 6.0, 61).tolist()
    bare = sptk.DSSF_LSW(model=model, R=R, T=0.0, k=[0.2], omega_list=omega, sigma=SIGMA, apply_g=False)
    mom = sptk.DSSF_LSW(model=model, R=R, T=0.0, k=[0.2], omega_list=omega, sigma=SIGMA)
    # measured: g S g^T to 3e-15; the transposed rule g^T S g misses by 2.5
    H = _tensor(_slots(bare))
    chk.true("DSSF: every bare slot carries weight", np.abs(_slots(bare)).max(axis=1).min() > 0.1)
    chk.close("DSSF: all nine apply_g slots are those of g S g^T", _slots(mom),
              _to_slots(G_NONSYM @ H @ G_NONSYM.T), atol=1e-10)
    chk.true("DSSF: the transposed rule g^T S g would be told apart",
             np.abs(_to_slots(G_NONSYM.T @ H @ G_NONSYM) - _slots(mom)).max() > 0.1)
    chk.true("apply_g leaves the dispersion alone", list(mom.disp) == list(bare.disp))
    # the same rule for DSSF_GLSW on the SU(N) copy (measured: 2e-15; g^T S g misses by 2.5)
    _, model_g, _, _ = _fm_chain_with_g(gm, mode="SU(N)")
    bare_g = sptk.DSSF_GLSW(model=model_g, T=0.0, k=[0.2], omega_list=omega, sigma=SIGMA, apply_g=False)
    mom_g = sptk.DSSF_GLSW(model=model_g, T=0.0, k=[0.2], omega_list=omega, sigma=SIGMA)
    Hg = _tensor(_slots(bare_g))
    chk.true("GLSW DSSF: every bare slot carries weight", np.abs(_slots(bare_g)).max(axis=1).min() > 0.1)
    chk.close("GLSW DSSF: all nine apply_g slots are those of g S g^T", _slots(mom_g),
              _to_slots(G_NONSYM @ Hg @ G_NONSYM.T), atol=1e-10)
    chk.true("GLSW DSSF: the transposed rule g^T S g would be told apart",
             np.abs(_to_slots(G_NONSYM.T @ Hg @ G_NONSYM) - _slots(mom_g)).max() > 0.1)
    chk.true("GLSW: apply_g leaves the dispersion alone", list(mom_g.disp) == list(bare_g.disp))

    # per-site g in the DSSF: an easy-axis FM chain with two sites per cell has modes 1 and 5 at k = 0. With g_xx = 2
    # and 0.5, m^x(k=0) = -[(g0+g1)/2 S^x(q=0) + (g0-g1)/2 S^x(q=pi)]: the acoustic line keeps ((g0+g1)/2)^2 = 1.5625 of the
    # bare one and the folded line, dark in S^xx, gains ((g0-g1)/2)^2 = 0.5625 (one g applied to the finished spectrum
    # leaves it dark)
    # DSSF_GLSW alike (SU(3) adds two quadrupolar modes at 6, dark in S^xx; its optimizer limits the match to 1e-9)
    lines = [1.0, 5.0]   # 2S(1.5 - cos q) at q = 0 and pi
    for mode, tol in (("dipole", 1e-10), ("SU(N)", 1e-7)):
        latt2, m2 = chain(S=1.0, mode=mode, l=2)
        add_xyz_shell(m2, latt2, [(1,)], sptk.Vec3(-1.0, -1.0, -1.5))
        for i, gxx in enumerate((2.0, 0.5)):
            m2.assign_gtensor(g=sptk.Mat3(gxx, 0, 0, 0, 1, 0, 0, 0, 1), site=i)
        with suppress_stdout():
            m2.simplify(verbose=False).finalize_parameters(verbose=False)
            if mode == "dipole":
                s2, _ = m2.optimize_spins_dipole(total_seeds=4)
                R2 = m2.init_LSW(s_min=s2)
                dssf2 = lambda **kw: sptk.DSSF_LSW(model=m2, R=R2, T=0.0, k=[0.0], omega_list=lines, sigma=SIGMA, **kw)
            else:
                Z2, _ = m2.optimize_spins_SUN(total_seeds=4)
                m2.init_GLSW(Z_min=Z2)
                dssf2 = lambda **kw: sptk.DSSF_GLSW(model=m2, T=0.0, k=[0.0], omega_list=lines, sigma=SIGMA, **kw)
        tag = "LSW" if mode == "dipole" else "GLSW"
        b2, g2 = dssf2(apply_g=False), dssf2()
        chk.close(f"{tag} two-site FM chain: dipolar modes 1 and 5 at k = 0", sorted(b2.disp)[:2], lines, atol=tol)
        chk.true(f"{tag} bare S^xx: weight on the acoustic line only", b2.Sxx[0] > 1.0 and abs(b2.Sxx[1]) < 1e-12)
        chk.close(f"{tag} per-site g: S^xx lines are (1.5625, 0.5625) x the bare acoustic one", g2.Sxx,
                  [1.5625 * b2.Sxx[0], 0.5625 * b2.Sxx[0]], atol=tol)

    # SSSF = O_k^mu O_-k^nu with O_k = L^(-1/2) sum_i O_i exp(-2 pi i k x_i) (the bare SSSF fixes this convention),
    # and a different g on each site: g must act on each spin before the transform (measured: 1e-15; one g applied
    # after it misses by 1.67)
    g_sites = [G_NONSYM, G_NONSYM @ np.array([[1.0, 0.2, 0.0], [0.0, 1.0, -0.1], [0.3, 0.0, 1.0]]),
               np.array([[1.0, 0.0, 0.6], [0.0, 2.5, 0.0], [-0.2, 0.0, 0.7]])]
    with suppress_stdout():
        latt3, m3 = chain(S=1.0, l=3)
        for i, g in enumerate(g_sites):
            m3.assign_gtensor(g=sptk.Mat3(*g.ravel()), site=i)
        m3.simplify(verbose=False).finalize_parameters(verbose=False)
    # spins along x, y, z: every bare slot is (1/3) or (2/3) cos / sin of 2 pi k (x_a - x_b), all above 0.2
    s = sptk.Vec3List(3, sptk.Vec3(0.0, 0.0, 1.0))
    for i in range(3):
        s[i] = sptk.Vec3(*np.eye(3)[i])
    spins = 1.0 * np.eye(3)   # S s_i, S = 1
    x = np.array([latt3.site2coor(site=i)[0][0] for i in range(3)], dtype=float)
    k = 0.3

    def sssf(O):
        ph = np.exp(-2j * np.pi * k * x) / np.sqrt(len(x))
        return _to_slots(np.outer((O * ph[:, None]).sum(0), (O * np.conj(ph)[:, None]).sum(0)))

    a = sptk.SSSF(model=m3, s=s, k=[k], apply_g=False)
    b = sptk.SSSF(model=m3, s=s, k=[k])
    chk.true("SSSF: every bare slot carries weight", np.abs(_slots(a)).min() > 0.1)
    chk.close("SSSF(apply_g=False) = O_k O_-k of the spins S s_i", _slots(a), sssf(spins), atol=1e-12)
    chk.close("SSSF = O_k O_-k of the moments -g_i S s_i, each site with its own g", _slots(b),
              sssf(np.array([-g_sites[i] @ spins[i] for i in range(3)])), atol=1e-12)
    chk.true("SSSF: one g applied after the transform would be told apart",
             np.abs(sssf(np.array([-g_sites[0] @ v for v in spins])) - _slots(b)).max() > 0.1)


def test_symmetric_couplings(chk):
    chk.section("*_sym(bond=): one reference bond reproduces the explicit nearest-neighbor shell")
    with suppress_stdout():
        latt = sptk.lattice(name="square", basis_A=[[3, 0], [0, 3]], verbose=False)
        latt.detect_crystal()
        explicit = sptk.model_spin(S=0.5, mode="dipole", lattice=latt, verbose=False)
        # Jx != Jy: the C4 image of the x bond is the y bond with Jx and Jy swapped
        add_xyz_shell(explicit, latt, [(1, 0)], sptk.Vec3(1.0, 0.5, 0.8))
        add_xyz_shell(explicit, latt, [(0, 1)], sptk.Vec3(0.5, 1.0, 0.8))
        explicit.simplify(verbose=False).finalize_parameters(verbose=False)
        sym = sptk.model_spin(S=0.5, mode="dipole", lattice=latt, verbose=False)
        sym.add_2spin_XYZ_sym(J=sptk.Vec3(1.0, 0.5, 0.8), bond=sptk.Bond(i=0, j=0, G=[1, 0, 0]))
        sym.simplify(verbose=False).finalize_parameters(verbose=False)
    chk.true("the lattice carries a crystal", latt.has_crystal())
    s = sptk.Vec3List(latt.total_sites(), sptk.Vec3(0.0, 0.0, 1.0))
    for seed in (1, 2):
        sptk.set_dipole_random(seed=seed, s=s)
        chk.close(f"random state {seed}: same energy", sym.energy_dipole(s=s),
                  explicit.energy_dipole(s=s), atol=1e-12)
    # Pinned to the analytic value, so a Jx<->Jy swap shared by both builds is caught: spins along +-x with the
    # sign set by the column m0 as (+, +, -). Per site, S^2 [J_x(x bond) * (1 - 1 - 1) + J_x(y bond) * 3] / 3
    # = (1/4)(-1 + 1.5)/3 = 1/24; the swapped couplings give (1/4)(-0.5 + 3)/3 = 5/24.
    sign = (1.0, 1.0, -1.0)
    cols = sptk.Vec3List(latt.total_sites(), sptk.Vec3(0.0, 0.0, 1.0))
    for i in range(latt.total_sites()):
        cols[i] = sptk.Vec3(sign[latt.site2coor(site=i)[0][0]], 0.0, 0.0)
    chk.close("x-polarized columns (+, +, -): E/L = 1/24 for both builds",
              [sym.energy_dipole(s=cols), explicit.energy_dipole(s=cols)], [1 / 24, 1 / 24], atol=1e-12)
    with suppress_stdout():
        bare = sptk.lattice(name="square", basis_A=[[3, 0], [0, 3]], verbose=False)
        nocryst = sptk.model_spin(S=0.5, mode="dipole", lattice=bare, verbose=False)
    bond = sptk.Bond(i=0, j=0, G=[1, 0, 0])
    try:
        nocryst.add_2spin_XYZ_sym(J=sptk.Vec3(1.0, 1.0, 1.0), bond=bond)
        msg = ""
    except RuntimeError as e:
        msg = str(e)
    chk.true("a lattice without a crystal refuses *_sym", "carries no crystal" in msg, msg)


def test_simplify_tolerance(chk):
    chk.section("simplify(tol=): drops only terms below tol")
    WEAK = 1e-9

    def model_e(weak, **tol):
        latt, model = chain(S=1.0, l=2)
        add_xyz_shell(model, latt, [(1,)], sptk.Vec3(1.0, 1.0, 1.0))
        if weak:  # a weak next-nearest-neighbor bond (site 0 to its image two sites on)
            model.add_2spin_XYZ(J=sptk.Vec3(0.0, 0.0, WEAK), site_i=0, site_j=0, rtilde_i=[0], rtilde_j=[1])
        with suppress_stdout():
            model.simplify(verbose=False, **tol).finalize_parameters(verbose=False)
        s = sptk.Vec3List(2, sptk.Vec3(0.0, 0.0, 1.0))
        return model.energy_dipole(s=s)

    base = model_e(False)
    chk.close("default tol keeps a 1e-9 bond", model_e(True) - base, WEAK / 2, atol=1e-15, rtol=0)
    chk.close("tol=1e-6 drops it", model_e(True, tol=1e-6) - base, 0.0, atol=1e-15, rtol=0)
    latt, model = chain(S=1.0)
    chk.raises("a negative tol is refused", ValueError, lambda: model.simplify(tol=-1.0, verbose=False))


def main():
    chk = Checker("model")
    for fn in (test_gtensor_and_magnetization, test_zeeman_sign, test_apply_g_spectra,
               test_symmetric_couplings, test_simplify_tolerance):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
