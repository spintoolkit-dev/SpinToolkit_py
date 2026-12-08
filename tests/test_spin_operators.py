"""spin_matrices / stevens_matrices / spin_cart2spherical: SU(2) algebra + analytic forms.

Checks the compiled spin operators against the exact spin-S angular-momentum algebra built in
numpy, and one closed-form Stevens operator (O_2^0 = 3 Sz^2 - S(S+1) I).
"""
import sys

import numpy as np
import spintoolkit as sptk

from _sptk_test_utils import Checker, to_np

TOL = 1e-10
SPINS = [0.5, 1.0, 1.5, 2.0]


def numpy_spin_matrices(S):
    """Standard spin-S matrices in the |S, m> basis with m = S, S-1, ..., -S."""
    dim = int(round(2 * S + 1))
    m = np.array([S - k for k in range(dim)])  # descending: S ... -S
    Sz = np.diag(m)
    # S+ |S,m> = sqrt(S(S+1) - m(m+1)) |S,m+1>; with descending m, S+ has entries on the superdiagonal
    Sp = np.zeros((dim, dim))
    for k in range(1, dim):
        mm = m[k]  # lower state
        Sp[k - 1, k] = np.sqrt(S * (S + 1) - mm * (mm + 1))
    Sm = Sp.T
    Sx = 0.5 * (Sp + Sm)
    Sy = (Sp - Sm) / (2j)
    return Sx, Sy, Sz


def test_spin_matrices(chk):
    chk.section("spin_matrices: dimension, algebra, values")
    for S in SPINS:
        sm = sptk.spin_matrices(S=S)
        Sx, Sy, Sz = to_np(sm.Sx()), to_np(sm.Sy()), to_np(sm.Sz())
        dim = int(round(2 * S + 1))
        rSx, rSy, rSz = numpy_spin_matrices(S)
        chk.true(f"S={S} dimension 2S+1", Sx.shape == (dim, dim))
        # direct comparison to standard basis (SpinToolkit uses m = S..-S, confirmed by Sz)
        chk.close(f"S={S} Sx vs numpy", Sx, rSx, atol=TOL)
        chk.close(f"S={S} Sy vs numpy", Sy, rSy, atol=TOL)
        chk.close(f"S={S} Sz vs numpy", Sz, rSz, atol=TOL)
        # Hermiticity
        for nm, M in (("Sx", Sx), ("Sy", Sy), ("Sz", Sz)):
            chk.close(f"S={S} {nm} Hermitian", M, M.conj().T, atol=TOL)
        # commutators [Sx,Sy]=iSz (+ cyclic)
        chk.close(f"S={S} [Sx,Sy]=iSz", Sx @ Sy - Sy @ Sx, 1j * Sz, atol=TOL)
        chk.close(f"S={S} [Sy,Sz]=iSx", Sy @ Sz - Sz @ Sy, 1j * Sx, atol=TOL)
        chk.close(f"S={S} [Sz,Sx]=iSy", Sz @ Sx - Sx @ Sz, 1j * Sy, atol=TOL)
        # Casimir S^2 = S(S+1) I
        S2 = Sx @ Sx + Sy @ Sy + Sz @ Sz
        chk.close(f"S={S} S^2 = S(S+1) I", S2, S * (S + 1) * np.eye(dim), atol=TOL)
        # Sz spectrum = {S, S-1, ..., -S}
        chk.close(f"S={S} Sz spectrum", np.sort(np.diag(Sz).real),
                  np.sort(np.array([S - k for k in range(dim)])), atol=TOL)


def test_stevens(chk):
    chk.section("stevens_matrices: O_2^0 = 3 Sz^2 - S(S+1) I, Hermiticity")
    for S in [1.0, 1.5, 2.0]:
        sm = sptk.spin_matrices(S=S)
        Sz = to_np(sm.Sz())
        dim = int(round(2 * S + 1))
        st = sptk.stevens_matrices(S=S, l=2)
        chk.true(f"S={S} stevens rank == 2", st.rank() == 2)
        O20 = to_np(st(m=0))  # m = 0
        chk.true(f"S={S} O_2^0 dimension", O20.shape == (dim, dim))
        chk.close(f"S={S} O_2^0 = 3Sz^2 - S(S+1)I", O20,
                  3 * Sz @ Sz - S * (S + 1) * np.eye(dim), atol=TOL)
        chk.close(f"S={S} O_2^0 Hermitian", O20, O20.conj().T, atol=TOL)
        # higher rank still Hermitian
        st4 = sptk.stevens_matrices(S=S, l=4)
        chk.close(f"S={S} O_4^0 Hermitian", to_np(st4(m=0)), to_np(st4(m=0)).conj().T, atol=TOL)
        # O_4^0 = 35 Sz^4 - (30X - 25) Sz^2 + (3X^2 - 6X), X = S(S+1); identically zero for S < 2
        X = S * (S + 1)
        ref = 35 * np.linalg.matrix_power(Sz, 4) - (30 * X - 25) * Sz @ Sz + (3 * X * X - 6 * X) * np.eye(dim)
        chk.close(f"S={S} O_4^0 = 35Sz^4 - (30X-25)Sz^2 + 3X^2 - 6X", to_np(st4(m=0)), ref, atol=1e-9)


def test_cart_spherical(chk):
    chk.section("spin_cart2spherical <-> spin_spherical2cart roundtrip (20 random unit vectors)")
    rng = np.random.default_rng(7)
    e_round = 0.0
    theta_ok = True
    fwd = 0.0
    for _ in range(20):
        v = rng.standard_normal(3)
        v = v / np.linalg.norm(v)
        theta, phi = sptk.spin_cart2spherical(s=list(v))
        fwd = max(fwd, abs(theta - np.arccos(v[2])), abs(phi - np.arctan2(v[1], v[0]) % (2 * np.pi)))
        back = np.array(sptk.spin_spherical2cart(theta=theta, phi=phi))
        e_round = np.maximum(e_round, np.max(np.abs(back - v)))
        theta_ok = theta_ok and (0.0 <= theta <= np.pi) and (0.0 <= phi < 2 * np.pi)
    chk.close("cart->spherical->cart (max err)", e_round, 0.0, atol=1e-9)
    chk.true("theta in [0, pi] and phi in [0, 2 pi) (all)", theta_ok)
    chk.close("theta = acos(z), phi = atan2(y, x) mod 2 pi (max err)", fwd, 0.0, atol=1e-12)


def main():
    chk = Checker("spin_operators")
    for fn in (test_spin_matrices, test_stevens, test_cart_spherical):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
