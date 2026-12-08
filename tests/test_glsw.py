"""Generalized linear spin wave (GLSW, SU(N) mode).

Five checks:
  1. Cross-method identity (collinear): for S=1/2 (N=2), GLSW must reproduce the LSW magnon
     dispersion exactly (same Hilbert space) -- the strongest cross-check between the two solvers.
  2. Cross-method identity (NON-collinear): the same LSW-GLSW identity on the non-collinear local frames of a
     120-degree triangular AFM.
  3. Handedness: on a +z-polarized S=1/2 ferromagnet in a field, the band sits at its analytic
     energy and SxyMyx_I = 2 Sxx there (the precession sense).
  4. Spin-1 ferroquadrupolar triangular (bilinear-biquadratic): a genuinely GLSW regime that the
     dipolar LSW cannot describe -- value-pinned energy and K-point band.
  5. Finite T, both solvers, on a two-sublattice DM ferromagnet whose bands and residues differ at +-k: the line
     at +w(k) gains 1 + n_B, and the anti-Stokes line sits at -w(-k) with n_B(w(-k)) times the T = 0 residue
     at -k (detailed balance).
"""
import sys

import numpy as np
import spintoolkit as sptk

from _sptk_test_utils import Checker, add_xyz_shell, suppress_stdout

SIGMA = 0.05 / 2.35482   # Gaussian width from a 0.05 FWHM


def lsw_disp(model, R, k):
    res = sptk.DSSF_LSW(model=model, R=R, T=0.0, k=k, omega_list=[0.0, 1.0],
                        orders={1: True}, sigma=SIGMA)
    return np.sort(np.array(res.disp)), res


def glsw_disp(model, k):
    res = sptk.DSSF_GLSW(model=model, T=0.0, k=k, omega_list=[0.0, 1.0],
                         orders={1: True}, sigma=SIGMA)
    d = np.array(res.disp)
    assert d.size and np.all(np.isfinite(d)) and np.all(np.diff(d) >= 0), f"GLSW disp not ascending at {k}: {d}"
    return d, res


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
        ml.simplify(verbose=False).finalize_parameters(verbose=False)
        s_min, el = ml.optimize_spins_dipole(total_seeds=30)
        R = ml.init_LSW(s_min=s_min)
        # GLSW
        mg = sptk.model_spin(S=S, mode="SU(N)", lattice=latt, verbose=False)
        add_xyz_shell(mg, latt, off, sptk.Vec3(J, J, J))
        mg.simplify(verbose=False).finalize_parameters(verbose=False)
        Z_min, eg = mg.optimize_spins_SUN(total_seeds=30)
        mg.init_GLSW(Z_min=Z_min)

    chk.close("GLSW e_min == LSW e_min", eg, el, atol=1e-8)
    for k in ([0.5, 0.0], [0.25, 0.0], [0.1, 0.3], [0.25, 0.25]):
        dl, _ = lsw_disp(ml, R, k)
        dg, res_g = glsw_disp(mg, k)
        chk.true(f"two bands from both solvers at k={k}", len(dl) == len(dg) == 2)
        chk.true(f"GLSW result unpacks into 10 fields at k={k}", len(res_g) == 10)
        # N=2 => same Hilbert space => bands agree to ~machine precision (measured ~1e-15)
        chk.close(f"GLSW bands == LSW at k={k}", dg, dl, atol=1e-6)
        # same intensity at the band energies (the trace does not depend on the ordering direction)
        w = sorted(set(np.round(dl, 9).tolist()))
        tl = sptk.DSSF_LSW(model=ml, R=R, T=0.0, k=k, omega_list=w, orders={1: True}, sigma=SIGMA)
        tg = sptk.DSSF_GLSW(model=mg, T=0.0, k=k, omega_list=w, orders={1: True}, sigma=SIGMA)
        trl = sum(np.array(getattr(tl, f)) for f in ("Sxx", "Syy", "Szz"))
        trg = sum(np.array(getattr(tg, f)) for f in ("Sxx", "Syy", "Szz"))
        chk.true(f"both solvers return full-length diagonals at k={k}",
                 all(len(getattr(r, f)) == len(w) for r in (tl, tg) for f in ("Sxx", "Syy", "Szz")))
        chk.true(f"LSW trace at the bands carries weight at k={k}", np.all(trl > 0.1))
        chk.close(f"GLSW trace == LSW trace at the bands, k={k}", trg, trl, rtol=1e-6, atol=1e-9)
        # each diagonal component full length, finite and non-negative
        parts = [np.array(getattr(res_g, f), dtype=float) for f in ("Sxx", "Syy", "Szz")]
        chk.true(f"GLSW diagonals full length, finite and >= 0 at k={k}",
                 all(p.shape == (2,) and np.all(np.isfinite(p)) and np.all(p >= -1e-9) for p in parts))


def test_glsw_fm_handedness(chk):
    chk.section("S=1/2 +z ferromagnet: GLSW precesses one way, SxyMyx_I = 2 Sxx")
    with suppress_stdout():
        latt = sptk.lattice(name="chain", basis_A=[[1]], verbose=False)
        m = sptk.model_spin(S=0.5, mode="SU(N)", lattice=latt, verbose=False)
        add_xyz_shell(m, latt, [(1,)], sptk.Vec3(-1.0, -1.0, -1.0))
        m.add_zeeman(b=sptk.Vec3(0.0, 0.0, -0.3), site=0)   # -b.m with m = -S: the spin points along +z
        m.simplify(verbose=False).finalize_parameters(verbose=False)
        Z, _ = m.optimize_spins_SUN(total_seeds=4)
        m.init_GLSW(Z_min=Z)
    chk.close("the ground state is the m = +1/2 state", abs(Z[0][0]), 1.0, atol=1e-9)
    # one band at 2|J|S(1 - cos 2 pi k) + |b| = 1.3 (1.0 if the field were dropped); sample it there
    w = sptk.DSSF_GLSW(model=m, T=0.0, k=[0.25], omega_list=[1.0], orders={1: True}, sigma=SIGMA).disp
    chk.close("the band sits at 2|J|S(1 - cos 2 pi k) + |b| = 1.3", list(w), [1.3], atol=1e-9)
    r = sptk.DSSF_GLSW(model=m, T=0.0, k=[0.25], omega_list=[1.3], orders={1: True}, sigma=SIGMA)
    # the one-magnon S^xx line carries S/2 = 0.25, here at the Gaussian's peak 1/(sqrt(2 pi) sigma): 4.697
    chk.close("Sxx at the band = 0.25 / (sqrt(2 pi) sigma)", r.Sxx, [0.25 / (np.sqrt(2 * np.pi) * SIGMA)], rtol=1e-9)
    chk.close("SxyMyx_I = 2 Sxx", r.SxyMyx_I, 2.0 * np.asarray(r.Sxx), atol=1e-9)
    # transverse precession about z: Syy = Sxx, and the one-magnon line has no longitudinal weight
    chk.close("Syy = Sxx and Szz = 0", [list(r.Syy), list(r.Szz)], [list(r.Sxx), [0.0]], rtol=1e-9, atol=1e-9)


def test_glsw_equals_lsw_noncollinear(chk):
    chk.section("S=1/2 triangular 120-degree AFM: GLSW == LSW on a NON-COLLINEAR cell")
    S, J = 0.5, 1.0
    off = [(1, 0), (0, 1), (1, 1)]
    with suppress_stdout():
        latt = sptk.lattice(filename="triangular_K.toml")  # 3-site K-point (120-deg) magnetic cell
        ml = sptk.model_spin(S=S, mode="dipole", lattice=latt, verbose=False)
        add_xyz_shell(ml, latt, off, sptk.Vec3(J, J, J))
        ml.simplify(verbose=False).finalize_parameters(verbose=False)
        s_min, el = ml.optimize_spins_dipole(total_seeds=60)
        R = ml.init_LSW(s_min=s_min)
        mg = sptk.model_spin(S=S, mode="SU(N)", lattice=latt, verbose=False)
        add_xyz_shell(mg, latt, off, sptk.Vec3(J, J, J))
        mg.simplify(verbose=False).finalize_parameters(verbose=False)
        Z_min, eg = mg.optimize_spins_SUN(total_seeds=60)
        mg.init_GLSW(Z_min=Z_min)

    # 120-degree order: the LSW-GLSW comparison on non-collinear local frames (Mat3_rotation in LSW,
    # SU(N) frames in GLSW). Both must agree.
    chk.close("e_min == -(3/2) J S^2 = -0.375 (classical 120-deg)", el, -1.5 * J * S * S, atol=1e-6)
    chk.close("GLSW e_min == LSW e_min", eg, el, atol=1e-8)
    for k in ([1.0 / 3, 1.0 / 3], [0.5, 0.0], [0.2, 0.1], [0.0, 0.0]):
        dl, _ = lsw_disp(ml, R, k)
        dg, _ = glsw_disp(mg, k)
        chk.true(f"three bands from both solvers at k={k}", len(dl) == len(dg) == 3)
        chk.close(f"GLSW bands == LSW at k={k}", dg, dl, atol=1e-6)


def test_ferroquadrupolar(chk):
    chk.section("Spin-1 ferroquadrupolar triangular (bilinear-biquadratic): sanity")
    theta = -0.375 * np.pi
    J, K = float(np.cos(theta)), float(np.sin(theta))
    off = [(1, 0), (0, 1), (1, 1)]
    with suppress_stdout():
        latt = sptk.lattice(name="triangular", basis_A=[[1, 0], [0, 1]])
        model = sptk.model_spin(S=1.0, mode="SU(N)", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, off, sptk.Vec3(J, J, J))
        add_biquad_shell(model, latt, off, K)
        model.simplify(verbose=False).finalize_parameters(verbose=False)
        Z_min, e_min = model.optimize_spins_SUN(total_seeds=40)
        model.init_GLSW(Z_min=Z_min)

    chk.true("e_min is finite", np.isfinite(e_min))
    # value-pinned so a regression in the biquadratic/GLSW path is caught (deterministic,
    # director-orientation-independent -> reseed-invariant across image rebuilds).
    chk.close("FQ e_min pinned (-5.54328)", e_min, -5.54328, atol=2e-3)
    for k in ([0.0, 0.0], [1.0 / 3, 1.0 / 3], [0.5, 0.0]):
        disp, _ = glsw_disp(model, k)
        chk.true(f"FQ disp{k} real & >= 0", np.all(np.isfinite(disp)) and disp.min() >= -1e-6)
    dK, _ = glsw_disp(model, [1.0 / 3, 1.0 / 3])
    chk.close("FQ bands at K pinned (1.9887, two modes)", dK, [1.9887, 1.9887], atol=5e-3)


def one_per_energy(res, w):
    """The components read below, each with exactly one value per requested energy (no broadcasting)."""
    for c in ("Sxx", "Syy", "Szz", "SxyMyx_I"):
        shape = np.shape(getattr(res, c))
        assert shape == (len(w),), f"{c} has shape {shape} for {len(w)} energies"
    return res


def test_bose_factor(chk):
    chk.section("finite T: the line at +w(k) carries 1 + n_B, the line at -w(-k) n_B (detailed balance)")
    T, B = 0.5, 0.3
    (J1, D1), (J2, D2) = (-1.0, 0.2), (-0.5, 0.2)   # alternating x bonds, axial DM
    k = np.array([0.2, 0.0])

    def bands(kx):
        # HP about -z (S = 1/2): bond i -> i + x gives S (J + iD) a_i^+ a_j + h.c.; in the Bloch basis
        # a_k = sum_i e^{-ik.r_i} a_i (sites at x = 0, 1 of the 2 x 1 cell), h_AB = t1 e^{iq} + t2^* e^{-iq}.
        # The eigenvectors (1, -+e^{-i arg h_AB}) / sqrt 2 give residues proportional to 1 -+ cos(arg h_AB).
        q = 2 * np.pi * kx
        h = 0.5 * (J1 + 1j * D1) * np.exp(1j * q) + np.conj(0.5 * (J2 + 1j * D2)) * np.exp(-1j * q)
        e0 = B + 0.5 * (abs(J1) + abs(J2))
        pm = np.array([-1.0, 1.0])
        return e0 + pm * abs(h), 1.0 + pm * np.cos(np.angle(h))

    (ep, wtp), (em, wtm) = bands(k[0]), bands(-k[0])
    for mode in ("dipole", "SU(N)"):
        with suppress_stdout():
            latt = sptk.lattice(name="square", basis_A=[[2, 0], [0, 1]], verbose=False)
            m = sptk.model_spin(S=0.5, mode=mode, lattice=latt, verbose=False)
            for site in range(latt.total_sites()):
                coor, _ = latt.site2coor(site=site)
                _, rti = latt.r2superlattice(coor=coor)
                Jx, Dx = (J1, D1) if int(round(coor[0])) % 2 == 0 else (J2, D2)
                for off, J, Dz in (((1, 0), Jx, Dx), ((0, 1), -1.0, 0.0)):
                    cj = [coor[0] + off[0], coor[1] + off[1]]
                    _, rtj = latt.r2superlattice(coor=cj)
                    sj = latt.coor2site(coor=cj, sub=0)
                    m.add_2spin_XYZ(J=sptk.Vec3(J, J, J), site_i=site, site_j=sj, rtilde_i=rti, rtilde_j=rtj)
                    if Dz:
                        m.add_2spin_DM(Dij=sptk.Vec3(0.0, 0.0, Dz), site_i=site, site_j=sj, rtilde_i=rti, rtilde_j=rtj)
                m.add_zeeman(b=sptk.Vec3(0.0, 0.0, B), site=site)   # spins along -z
            m.simplify(verbose=False).finalize_parameters(verbose=False)
            if mode == "dipole":
                R = m.init_LSW(s_min=sptk.Vec3List(2, sptk.Vec3(0.0, 0.0, -1.0)))
                def f(T, kk, w): return one_per_energy(sptk.DSSF_LSW(model=m, R=R, T=T, k=list(kk), omega_list=w,
                                                                     orders={1: True}, sigma=SIGMA), w)
            else:
                Z, _ = m.optimize_spins_SUN(total_seeds=4)
                m.init_GLSW(Z_min=Z)
                def f(T, kk, w): return one_per_energy(sptk.DSSF_GLSW(model=m, T=T, k=list(kk), omega_list=w,
                                                                      orders={1: True}, sigma=SIGMA), w)
        # S(k, w > 0) holds the magnons of momentum k
        chk.close(f"{mode}: bands at +-k = B + S(|J1| + |J2|) -+ |h_AB(+-k)|",
                  [f(0.0, k, [0.0]).disp, f(0.0, -k, [0.0]).disp], [ep, em], atol=1e-9)
        # within each spectrum the lines are >= 0.48 (22 sigma) apart
        r0p, r0m = f(0.0, k, list(ep)), f(0.0, -k, list(em))
        def tr(r): return sum(np.asarray(getattr(r, c)) for c in ("Sxx", "Syy", "Szz"))
        res = np.concatenate([tr(r0p), tr(r0m)]) / np.concatenate([wtp, wtm])
        chk.close(f"{mode}: T=0 residues of both bands at +-k proportional to 1 -+ cos arg h_AB "
                  f"(lower band {wtp[0] / wtm[0]:.3f} times larger at +k)", res / res[0], np.ones(4), atol=1e-9)
        # Detailed balance holds for the unbroadened residues, S_T(k, -w) = e^{-w/T} S_T(-k, w)^T: the anti-Stokes
        # line sits at -w(-k) with n_B(w(-k)) times the T = 0 residue at -k (transposed: SxyMyx_I flips sign), for
        # each band with its own energy; reusing the +k mode there would move the lower band's line 11 sigma or
        # scale it by 1.6. The Gaussian then spreads each line, so the broadened spectrum does not obey the relation
        # pointwise: one width off a line the value is the line's peak height times exp(-1/2), with the Bose factor
        # of the line energy. The checks below divide by the T = 0 peak height of the same line.
        ws = [ep[0], -em[0], ep[1], -em[1], ep[0] + SIGMA, -em[0] - SIGMA]
        r0, rT = f(0.0, k, ws), f(T, k, ws)
        nBp, nBm, g = 1.0 / np.expm1(ep / T), 1.0 / np.expm1(em / T), np.exp(-0.5)
        chk.close(f"{mode}: finite T leaves the bands at +k", rT.disp, ep, atol=1e-9)
        chk.true(f"{mode}: T=0 has weight at +w(k) and none at -w(-k)",
                 np.all(tr(r0)[[0, 2]] > 0.1) and np.all(np.abs(tr(r0)[1::2]) < 1e-12))
        # the -z ferromagnet precesses the other way: SxyMyx_I = -trace at T = 0
        chk.close(f"{mode}: T=0 SxyMyx_I = -trace on both bands at +k and -k",
                  np.concatenate([np.asarray(r0p.SxyMyx_I) / tr(r0p), np.asarray(r0m.SxyMyx_I) / tr(r0m)]),
                  -np.ones(4), atol=1e-9)
        # transverse magnons of the U(1)-symmetric ferromagnet: Sxx = Syy = trace / 2 and Szz = 0 on every line
        rs = (r0p, r0m, rT)
        chk.close(f"{mode}: Sxx = Syy = trace / 2 on every sampled line, T = 0 and T",
                  np.concatenate([np.asarray(getattr(r, c)) / tr(r) for r in rs for c in ("Sxx", "Syy")]),
                  0.5, atol=1e-9)
        chk.true(f"{mode}: Szz = 0 on every sampled line",
                 max(np.max(np.abs(r.Szz)) / np.max(tr(r)) for r in rs) < 1e-12)
        ref = np.array([tr(r0p)[0], tr(r0m)[0], tr(r0p)[1], tr(r0m)[1], tr(r0p)[0], tr(r0m)[0]])
        stokes = [1.0 + nBp[0], nBm[0], 1.0 + nBp[1], nBm[1], (1.0 + nBp[0]) * g, nBm[0] * g]
        chk.close(f"{mode}: S_T / (T = 0 peak) = [1 + n_B(w_n(k)), n_B(w_n(-k))] at [w_n(k), -w_n(-k)] for both bands, "
                  "times e^-1/2 one sigma out", tr(rT) / ref, stokes, atol=1e-9)
        chk.close(f"{mode}: SxyMyx_I / (T = 0 peak) = [-(1 + n_B(w_n(k))), n_B(w_n(-k))] for both bands, times e^-1/2 "
                  "one sigma out", np.asarray(rT.SxyMyx_I) / ref, np.array(stokes) * [-1, 1, -1, 1, -1, 1], atol=1e-9)

def main():
    chk = Checker("glsw")
    for fn in (test_glsw_equals_lsw, test_glsw_fm_handedness, test_glsw_equals_lsw_noncollinear,
               test_ferroquadrupolar, test_bose_factor):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
