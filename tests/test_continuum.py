"""Multi-particle continua: the sampled integrals behind ``orders={2|3|0: budget}``.

The 1-magnon weight is a sum over bands and needs no integration; every higher order is an
adaptive Monte-Carlo integral, and that integrator is the newest and least-exercised thing in the
library. The checks here are chosen so that each one can actually fail:

  * **Cross-method agreement.** For S=1/2 the SU(N) coherent state *is* the dipole, so the LSW and
    GLSW continua are the same physical quantity reached by two different expansions, driven by
    two independent sample sequences. Their agreement tests the *answer*, not merely the shape,
    and needs no reference values. It is compared bin by bin rather than as an integral, so that
    weight moved between frequencies cannot hide inside a preserved area.
  * **Reproducibility.** The sample sequence is fixed by the momentum and by which integral it is,
    so repeating a call must reproduce it bit for bit. A sampler that had picked up an ambient
    seed, a clock, or thread-scheduling order would not.
  * **A model that has a continuum.** The multi-particle amplitude carries a factor that vanishes
    exactly when the magnon Hamiltonian is already diagonal -- a *ferromagnet*. A ferromagnet
    returns an empty spectrum in milliseconds and would look like a passing test, so the emptiness
    is pinned as its own check, and every real measurement here uses a Neel chain instead.

A two-site Neel *chain* is the cheap model with a genuine three-particle continuum: the
integration runs over the spatial dimensions, so 1-D costs two integration variables where a
square lattice would cost four.
"""
import sys

import numpy as np
import spintoolkit_py as sptk

from _sptk_test_utils import Checker, add_xyz_shell, suppress_stdout, trapezoid

EPS = 1e-4
SIGMA = 0.2
OMEGA = np.linspace(0.0, 6.0, 61).tolist()
K = [0.3]        # generic, away from any zone-boundary special case
FLOOR = 10000    # the minimum budget the integration accepts
DIAGONALS = ("Sxx", "Syy", "Szz")


def build_chain(S, mode, J=(1.0, 1.0, 1.0)):
    """Two-site chain with its LSW/GLSW frames. J>0 gives Neel order, J<0 a ferromagnet."""
    with suppress_stdout():
        latt = sptk.lattice(name="chain", l=[2], verbose=False)
        model = sptk.model_spin(S=S, mode=mode, lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(1,)], sptk.Vec3(*J))
        model.simplify(verbose=False).build_mc_list(verbose=False)
        if mode == "dipole":
            s_min, e_min = model.optimize_spins_dipole(total_seeds=20)
            return model, model.init_LSW(s_min=s_min), e_min
        Z_min, e_min = model.optimize_spins_SUN(total_seeds=20)
        model.init_GLSW(Z_min=Z_min)
        return model, None, e_min


def bad_component(res):
    """Name the first diagonal component with a non-finite or negative bin, else None.

    Asked per component rather than on the trace, and before anything reduces the spectrum:

      * A negative bin in one diagonal would be masked by positive weight in another once they
        are summed, yet each diagonal S^aa(k,w) is separately a spectral density and cannot go
        negative.
      * A single infinite bin satisfies whichever one-sided comparison a total is later put to --
        ``inf > 0.1`` reads as "carries weight", ``-inf < 1e-12`` reads as "vanishes".
      * Negative bins that happen to cancel integrate to a plausible-looking total.

    Any of the three would leave a broken continuum looking green.
    """
    for name in DIAGONALS:
        v = np.asarray(getattr(res, name))
        if not np.all(np.isfinite(v)):
            return f"{name} has a non-finite bin"
        if v.size and float(np.min(v)) < -1e-9:
            return f"{name} dips to {float(np.min(v)):.3e}"
    return None


def spectrum(chk, label, res):
    """Record that every diagonal component is usable, then return the trace, bin by bin."""
    why = bad_component(res)
    chk.true(f"{label}: each diagonal component is finite and non-negative", why is None,
             why or "")
    return np.asarray(res.Sxx) + np.asarray(res.Syy) + np.asarray(res.Szz)


def area(trace):
    return float(trapezoid(trace, OMEGA))


def shape_mismatch(a, b):
    """Relative L1 distance between two spectra: sum|a-b| / sum(a).

    Sensitive to weight moved between frequency bins, which an integral is blind to: shifting this
    spectrum by a single bin -- an error that preserves the area exactly -- scores 0.36 here,
    roughly 500x the value two correct samplings of the same integral produce.
    """
    total = float(np.sum(a))
    return float(np.sum(np.abs(np.asarray(a) - np.asarray(b))) / max(total, 1e-300))


def relative(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def test_lsw_glsw_agree(chk):
    chk.section("S=1/2 Neel chain: the LSW and GLSW continua are the same integral, sampled twice")
    md, R, e_d = build_chain(0.5, "dipole")
    mg, _, e_g = build_chain(0.5, "SU(N)")
    chk.close("the two modes found the same ground state", e_g, e_d, atol=1e-9)

    def both(order, budget):
        lsw = sptk.DSSF_LSW(model=md, R=R, T=0.0, k=K, omega_list=OMEGA,
                            orders={order: budget}, sigma=SIGMA, epsilon=EPS)
        glsw = sptk.DSSF_GLSW(model=mg, T=0.0, k=K, omega_list=OMEGA,
                              orders={order: budget}, sigma=SIGMA, epsilon=EPS)
        tag = f"{order}-particle at budget {budget}"
        return (spectrum(chk, f"LSW {tag}", lsw), spectrum(chk, f"GLSW {tag}", glsw))

    # If either spectrum came back empty the agreement below would compare two zeros, so pin the
    # weight first.
    t2l, t2g = both(2, FLOOR)
    t3l, t3g = both(3, FLOOR)
    chk.true("the 2-particle continuum is non-empty", area(t2l) > 0.1 and area(t2g) > 0.1)
    chk.true("the 3-particle continuum is non-empty", area(t3l) > 0.1 and area(t3g) > 0.1)

    # Compared bin by bin, not as areas: a regression that moved weight between frequencies while
    # preserving the total would pass an integral comparison and fails this one. Measured L1 at
    # the budget floor: 6.6e-4 (2-particle) and 2.0e-2 (3-particle); the bounds sit several times
    # above those so resampling noise cannot trip them, and far below the ~0.36 a shifted spectrum
    # or the O(1) a wrong amplitude would score.
    m2 = shape_mismatch(t2l, t2g)
    m3 = shape_mismatch(t3l, t3g)
    chk.true(f"2-particle: LSW and GLSW agree bin by bin at the budget floor (L1={m2:.1e})",
             m2 < 5e-3)
    chk.true(f"3-particle: LSW and GLSW agree bin by bin at the budget floor (L1={m3:.1e})",
             m3 < 8e-2)

    # Ten times the budget must buy a materially tighter answer -- the statement that the sampler
    # is still adapting rather than just redrawing.
    #
    # Stated as an absolute bound, deliberately, and NOT as m_hi < m_lo: a single Monte Carlo
    # realization is not obliged to improve, so a strict comparison would reject a correct
    # integrator whose sample sequence merely shifted. The bound does the same work without that
    # assumption, because of where it sits: 1e-4 is well below the mismatch actually measured at
    # the floor (6.6e-4), so a sampler that ignored the extra budget -- scoring about its floor
    # value again -- cannot pass, while the measured 2.6e-5 keeps a factor of four of headroom for
    # benign resequencing. Both numbers go in the label so the trend stays visible.
    h2l, h2g = both(2, 10 * FLOOR)
    m2_hi = shape_mismatch(h2l, h2g)
    chk.true(f"2-particle: tenfold budget tightens the agreement ({m2:.1e} -> {m2_hi:.1e})",
             m2_hi < 1e-4)
    chk.true("the tighter budget did not move the answer wholesale",
             relative(area(h2l), area(t2l)) < 5e-2)


def test_reproducible(chk):
    chk.section("the sampling is seeded by the integral, not by the environment")
    md, R, _ = build_chain(0.5, "dipole")

    def dssf():
        return sptk.DSSF_LSW(model=md, R=R, T=0.0, k=K, omega_list=OMEGA,
                             orders={3: FLOOR}, sigma=SIGMA, epsilon=EPS)

    def dos():
        return sptk.DOS_LSW(model=md, R=R, k=K, omega_list=OMEGA,
                            orders={2: FLOOR}, sigma=SIGMA, epsilon=EPS)

    a, b = dssf(), dssf()
    chk.true("repeating a 3-particle DSSF reproduces it bit for bit",
             all(list(a[i]) == list(b[i]) for i in range(len(a))))
    c, d = dos(), dos()
    chk.true("repeating a 2-particle DOS reproduces it bit for bit",
             list(c.dos) == list(d.dos))
    chk.true("...including the band edges",
             (c.omega_min, c.omega_max) == (d.omega_min, d.omega_max))


def test_ferromagnet_has_no_continuum(chk):
    chk.section("a ferromagnet has no multi-particle weight (its magnon Hamiltonian is diagonal)")
    mf, Rf, _ = build_chain(0.5, "dipole", J=(-1.0, -1.0, -1.0))
    mn, Rn, _ = build_chain(0.5, "dipole")

    def w(model, R, order, tag):
        res = sptk.DSSF_LSW(model=model, R=R, T=0.0, k=K, omega_list=OMEGA,
                            orders={order: FLOOR}, sigma=SIGMA, epsilon=EPS)
        return area(spectrum(chk, f"{tag} {order}-particle", res))

    for order in (2, 3):
        wf = w(mf, Rf, order, "ferromagnet")
        wn = w(mn, Rn, order, "Neel chain")
        # measured ~1e-31 against ~2 for the Neel chain
        chk.true(f"ferromagnet: {order}-particle weight vanishes ({wf:.1e})", wf < 1e-12)
        chk.true(f"Neel chain: {order}-particle weight does not ({wn:.3f})", wn > 0.1)


def test_zero_order_is_thermal(chk):
    chk.section("the 0-particle continuum carries weight only at finite temperature")
    md, R, _ = build_chain(0.5, "dipole")

    def w(T):
        res = sptk.DSSF_LSW(model=md, R=R, T=T, k=K, omega_list=OMEGA,
                            orders={0: FLOOR}, sigma=SIGMA, epsilon=EPS)
        return area(spectrum(chk, f"0-particle at T={T}", res))

    chk.true("T>0 puts weight in the 0-particle term", w(2.0) > 0.1)
    # at T=0 the library warns and leaves the order out (the warning itself is pinned in
    # test_bindings); what matters here is that no weight is invented
    chk.true("T=0 leaves it empty", w(0.0) == 0.0)


def main():
    chk = Checker("continuum")
    for fn in (test_lsw_glsw_agree, test_reproducible, test_ferromagnet_has_no_continuum,
               test_zero_order_is_thermal):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
