"""Multi-particle continua: the sampled integrals behind ``orders={2|3|0: budget}``.

  * Cross-method agreement: at S=1/2 the SU(N) coherent state is the dipole, so the LSW and GLSW
    continua are one integral sampled twice; they must agree bin by bin, more tightly at a larger
    budget, each in its channel (2-particle longitudinal, 3-particle transverse). This uses an
    easy-axis Neel chain (J_z = 1.5 J): on the isotropic chain the two-magnon weight grows as 1/|q|
    next to a soft magnon, so the broadened 1D integral diverges logarithmically; the easy-axis gap
    removes this infrared divergence.
  * Reproducibility: a repeated call reproduces the sample sequence bit for bit.
  * Orders add: {1: True, 2: n} is the sum of the two separate calls.
  * The saturated Heisenberg ferromagnet has no multi-particle weight at T = 0 (one spin operator
    creates at most one magnon from its ground state); the 0-order term is thermal.
Every Neel fixture is the gapped easy-axis chain, so no integral is infrared-sensitive.
"""
import sys

import numpy as np
import spintoolkit as sptk

from _sptk_test_utils import Checker, add_xyz_shell, suppress_stdout, trapezoid

SIGMA = 0.2
OMEGA = np.linspace(0.0, 6.0, 61).tolist()
K = [0.3]        # generic, away from any zone-boundary special case
FLOOR = 10000    # the minimum budget the integration accepts
DIAGONALS = ("Sxx", "Syy", "Szz")
EASY_AXIS = (1.0, 1.0, 1.5)   # gapped Neel chain: smooth integrands, fast convergence


def build_chain(S, mode, J=(1.0, 1.0, 1.0)):
    """Two-site chain with its LSW/GLSW frames. J>0 gives Neel order, J<0 a ferromagnet."""
    with suppress_stdout():
        latt = sptk.lattice(name="chain", basis_A=[[2]], verbose=False)
        model = sptk.model_spin(S=S, mode=mode, lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(1,)], sptk.Vec3(*J))
        model.simplify(verbose=False).finalize_parameters(verbose=False)
        if mode == "dipole":
            s_min, e_min = model.optimize_spins_dipole(total_seeds=20)
            return model, model.init_LSW(s_min=s_min), e_min
        Z_min, e_min = model.optimize_spins_SUN(total_seeds=20)
        model.init_GLSW(Z_min=Z_min)
        return model, None, e_min


def bad_component(res):
    """Name the first diagonal component with a non-finite or negative bin, else None.

    Checked per component and before any sum: each S^aa(k,w) is a spectral density, and a sum can
    hide a negative or infinite bin.
    """
    for name in DIAGONALS:
        v = np.asarray(getattr(res, name))
        if v.shape != (len(OMEGA),):
            return f"{name} has shape {v.shape}, not ({len(OMEGA)},)"
        if not np.all(np.isfinite(v)):
            return f"{name} has a non-finite bin"
        if v.size and float(np.min(v)) < -1e-9:
            return f"{name} dips to {float(np.min(v)):.3e}"
    return None


def spectrum(chk, label, res):
    """Record that every diagonal component is usable, then return them stacked, shape (3, n_omega)."""
    why = bad_component(res)
    chk.true(f"{label}: each diagonal component is finite and non-negative", why is None,
             why or "")
    return np.array([np.asarray(getattr(res, f), dtype=float) for f in DIAGONALS])


def area(comps):
    """Integrated trace of stacked diagonal components."""
    return float(trapezoid(np.sum(np.atleast_2d(comps), axis=0), OMEGA))


def shape_mismatch(a, b):
    """Relative L1 distance sum|a-b| / sum(a): catches weight moved between bins, which an area
    misses (a one-bin shift scores 0.36 here)."""
    total = float(np.sum(a))
    return float(np.sum(np.abs(np.asarray(a) - np.asarray(b))) / max(total, 1e-300))


def relative(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def test_lsw_glsw_agree(chk):
    chk.section("S=1/2 easy-axis Neel chain: LSW and GLSW continua are one integral, sampled twice")
    md, R, e_d = build_chain(0.5, "dipole", J=EASY_AXIS)
    mg, _, e_g = build_chain(0.5, "SU(N)", J=EASY_AXIS)
    # classical Neel energy per site: -J_z S^2 = -1.5 / 4
    chk.close("both modes find the Neel ground state, E/L = -0.375", [e_d, e_g], [-0.375, -0.375], atol=1e-9)

    def both(order, budget):
        lsw = sptk.DSSF_LSW(model=md, R=R, T=0.0, k=K, omega_list=OMEGA,
                            orders={order: budget}, sigma=SIGMA)
        glsw = sptk.DSSF_GLSW(model=mg, T=0.0, k=K, omega_list=OMEGA,
                              orders={order: budget}, sigma=SIGMA)
        tag = f"{order}-particle at budget {budget}"
        return (spectrum(chk, f"LSW {tag}", lsw), spectrum(chk, f"GLSW {tag}", glsw))

    # If either spectrum came back empty the agreement below would compare two zeros, so pin the
    # weight first.
    t2l, t2g = both(2, FLOOR)
    t3l, t3g = both(3, FLOOR)
    # measured areas 0.105 (2-particle) and 0.026 (3-particle)
    chk.true("the 2-particle continuum is non-empty", area(t2l) > 0.05 and area(t2g) > 0.05)
    chk.true("the 3-particle continuum is non-empty", area(t3l) > 0.01 and area(t3g) > 0.01)
    # Neel order along z: S^z = S - a^dag a is even in the bosons, so the 2-particle weight is all longitudinal, while
    # S^x and S^y are odd, so the 3-particle weight is all transverse (measured leaks: 1e-16 of the peak)
    for tag, c2, c3 in (("LSW", t2l, t3l), ("GLSW", t2g, t3g)):
        xy, zz = float(np.max(np.abs(c2[:2]))), float(np.max(np.abs(c2[2])))
        chk.true(f"{tag} 2-particle: longitudinal only (transverse peak / longitudinal {xy / max(zz, 1e-300):.0e})",
                 xy < 1e-9 * zz)
        xy, zz = float(np.max(np.abs(c3[:2]))), float(np.max(np.abs(c3[2])))
        chk.true(f"{tag} 3-particle: transverse only (longitudinal peak / transverse {zz / max(xy, 1e-300):.0e})",
                 zz < 1e-9 * xy)
        # axial symmetry about the ordered moment: Sxx = Syy bin by bin (measured to 1e-15)
        dxy = float(np.max(np.abs(c3[0] - c3[1])))
        chk.true(f"{tag} 3-particle: Sxx = Syy in every bin (max difference / peak {dxy / max(xy, 1e-300):.0e})",
                 dxy < 1e-9 * xy)

    # measured L1 at the floor: 2.0e-4 (2-particle), 2.6e-3 (3-particle); bounds 10x above
    m2 = shape_mismatch(t2l, t2g)
    m3 = shape_mismatch(t3l, t3g)
    chk.true(f"2-particle: LSW and GLSW agree bin by bin at the budget floor (L1={m2:.1e})",
             m2 < 2e-3)
    chk.true(f"3-particle: LSW and GLSW agree bin by bin at the budget floor (L1={m3:.1e})",
             m3 < 3e-2)

    # ten times the budget must tighten it: measured 6.9e-6; 5e-5 is below the floor value (2.0e-4), so a
    # sampler that ignored the budget fails, while an integrator already converged at the floor passes
    # (an absolute bound, since one realization need not improve)
    h2l, h2g = both(2, 10 * FLOOR)
    m2_hi = shape_mismatch(h2l, h2g)
    chk.true(f"2-particle: tenfold budget tightens the agreement ({m2:.1e} -> {m2_hi:.1e})",
             m2_hi < 5e-5)
    chk.true("the tighter budget did not move the answer wholesale",
             relative(area(h2l), area(t2l)) < 5e-2)


def test_reproducible(chk):
    chk.section("the sampling is seeded by the integral, not by the environment")
    md, R, _ = build_chain(0.5, "dipole", J=EASY_AXIS)

    def dssf():
        return sptk.DSSF_LSW(model=md, R=R, T=0.0, k=K, omega_list=OMEGA,
                             orders={3: FLOOR}, sigma=SIGMA)

    def dos():
        return sptk.DOS_LSW(model=md, R=R, k=K, omega_list=OMEGA, n=2, maxeval=FLOOR, sigma=SIGMA)

    a, b = dssf(), dssf()
    chk.true("the repeated 3-particle DSSF is non-empty",
             len(a.Sxx) == len(OMEGA) and area(spectrum(chk, "repeat", a)) > 0.01)
    def raw(x):
        return np.asarray(x, dtype=np.float64).tobytes()

    chk.true("repeating a 3-particle DSSF reproduces it bit for bit",
             all(raw(a[i]) == raw(b[i]) for i in range(len(a))))
    c, d = dos(), dos()
    chk.true("the repeated 2-particle DOS is finite and non-empty, with ordered finite edges",
             len(c.dos) == len(OMEGA) and np.all(np.isfinite(c.dos)) and max(c.dos) > 0
             and np.isfinite(c.omega_min) and np.isfinite(c.omega_max) and c.omega_min < c.omega_max)
    chk.true("repeating a 2-particle DOS reproduces it bit for bit",
             raw(c.dos) == raw(d.dos))
    chk.true("...including the band edges",
             raw([c.omega_min, c.omega_max]) == raw([d.omega_min, d.omega_max]))


def test_orders_add(chk):
    chk.section("orders are summed: {1: True, 2: n} = {1: True} + {2: n}, bin by bin")
    md, R, _ = build_chain(0.5, "dipole", J=EASY_AXIS)

    def dssf(orders):
        return sptk.DSSF_LSW(model=md, R=R, T=0.0, k=K, omega_list=OMEGA, orders=orders, sigma=SIGMA)

    one, two, both = dssf({1: True}), dssf({2: FLOOR}), dssf({1: True, 2: FLOOR})
    chk.true("both parts carry weight", area(spectrum(chk, "1-magnon", one)) > 0.1
             and area(spectrum(chk, "2-magnon", two)) > 0.05)
    for f in DIAGONALS:
        chk.close(f"{f}: combined = sum", getattr(both, f),
                  np.asarray(getattr(one, f)) + np.asarray(getattr(two, f)), atol=1e-12)


def test_ferromagnet_has_no_continuum(chk):
    chk.section("the Heisenberg ferromagnet has no multi-particle weight at T=0")
    mf, Rf, _ = build_chain(0.5, "dipole", J=(-1.0, -1.0, -1.0))
    mn, Rn, _ = build_chain(0.5, "dipole", J=EASY_AXIS)

    def res(model, R, order):
        return sptk.DSSF_LSW(model=model, R=R, T=0.0, k=K, omega_list=OMEGA, orders={order: FLOOR}, sigma=SIGMA)

    for order in (2, 3):
        rf = res(mf, Rf, order)
        comps = [np.asarray(getattr(rf, f), dtype=float)
                 for f in ("Sxx", "Syy", "Szz", "SxyPyx_R", "SyzPzy_R", "SzxPxz_R", "SxyMyx_I", "SyzMzy_I", "SzxMxz_I")]
        ok = all(c.shape == (len(OMEGA),) and np.all(np.isfinite(c)) and np.all(np.abs(c) < 1e-12) for c in comps)
        binmax = float(np.max(np.abs(comps)))
        wn = area(spectrum(chk, f"Neel chain {order}-particle", res(mn, Rn, order)))
        chk.true(f"ferromagnet: every {order}-particle bin of every component vanishes (max {binmax:.1e})", ok)
        chk.true(f"Neel chain: {order}-particle weight does not ({wn:.3f})", wn > 0.01)


def test_zero_order_is_thermal(chk):
    chk.section("the 0-particle continuum carries weight only at finite temperature")
    md, R, _ = build_chain(0.5, "dipole", J=EASY_AXIS)

    def r(T):
        return sptk.DSSF_LSW(model=md, R=R, T=T, k=K, omega_list=OMEGA, orders={0: FLOOR}, sigma=SIGMA)

    hot = area(spectrum(chk, "0-particle at T=2", r(2.0)))
    chk.true(f"T>0 puts weight in the 0-particle term ({hot:.3f})", hot > 0.01)
    # at T=0 the library warns and leaves the order out (the warning is pinned in test_bindings);
    # no weight may be invented in any bin
    cold = r(0.0)
    nine = ("Sxx", "Syy", "Szz", "SxyPyx_R", "SyzPzy_R", "SzxPxz_R", "SxyMyx_I", "SyzMzy_I", "SzxMxz_I")
    chk.true("T=0 leaves every bin of all nine components empty",
             all(len(getattr(cold, f)) == len(OMEGA) and set(getattr(cold, f)) == {0.0} for f in nine))


def main():
    chk = Checker("continuum")
    for fn in (test_lsw_glsw_agree, test_reproducible, test_orders_add, test_ferromagnet_has_no_continuum,
               test_zero_order_is_thermal):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
