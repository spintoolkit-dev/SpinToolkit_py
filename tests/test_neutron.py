"""Neutron observables: MagneticFormFactor and INS_intensity.

  * The form factor ff(k), k in inverse angstroms, is a normalized radial integral: f(0) = 1 (to the
    tabulated fit), and spin-only Ni2+ falls monotonically over 0-3 1/angstrom.
  * INS_intensity = |f(|k|)|^2 sum_{mu nu} (delta - k_mu k_nu / k^2) S^{mu nu}. On a cubic ferromagnet
    ordered along z the one-magnon weight is transverse (Sxx = Syy, Szz = 0), so k || z sees
    Sxx + Syy and k || x sees Syy only: exactly half, bin by bin. At an oblique k the full projector
    uses the Cartesian k = sum_i k_i b_i, checked on a triclinic cell, where a transposed reciprocal
    basis would differ.
  * ``unit`` is the length unit of the lattice vectors (default angstrom): INS_intensity evaluates the
    form factor at |k| converted to inverse angstroms, so a lattice read in nm gives a ten times smaller
    |k|. The polarization factor is undefined at k = 0 (NaN).
"""
import sys

import numpy as np
import spintoolkit as sptk

from _sptk_test_utils import Checker, add_xyz_shell, suppress_stdout

A = 4.0  # cubic lattice constant, angstrom
Q = 0.3  # r.l.u.
OMEGA = np.linspace(0.0, 8.0, 81).tolist()


def cubic_fm():
    """S=1 cubic ferromagnet; a weak field holds the spins along -z."""
    with suppress_stdout():
        latt = sptk.lattice(basis_a=[[A, 0, 0], [0, A, 0], [0, 0, A]], pos_sub=[[0, 0, 0]],
                            basis_A=[[1, 0, 0], [0, 1, 0], [0, 0, 1]], verbose=False)
        model = sptk.model_spin(S=1.0, mode="dipole", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(1, 0, 0), (0, 1, 0), (0, 0, 1)], sptk.Vec3(-1.0, -1.0, -1.0))
        model.add_zeeman(b=sptk.Vec3(0.0, 0.0, 0.1), site=0)
        model.simplify(verbose=False).finalize_parameters(verbose=False)
        s = sptk.Vec3List(1, sptk.Vec3(0.0, 0.0, -1.0))   # the exact ground state
        R = model.init_LSW(s_min=s)
    return latt, model, R, s


def test_form_factor(chk):
    chk.section("MagneticFormFactor: normalization, decay, labels, validation")
    ff = sptk.MagneticFormFactor("Ni2+")
    chk.close("f(0) = 1 (tabulated fit)", ff(0.0), 1.0, atol=1e-3)
    # Ni2+ <j0>(k) = 0.0163 e^{-35.8826 s^2} + 0.3916 e^{-13.2233 s^2} + 0.6052 e^{-4.3388 s^2} - 0.0133, s = k/(4 pi)
    # (International Tables Vol. C, Table 4.4.5.1): pins the k scale, not only f(0) and the decay
    s2 = (2.0 / (4 * np.pi)) ** 2
    j0 = 0.0163 * np.exp(-35.8826 * s2) + 0.3916 * np.exp(-13.2233 * s2) + 0.6052 * np.exp(-4.3388 * s2) - 0.0133
    chk.close(f"Ni2+ f(2) = <j0>(2) = {j0:.4f} (tabulated coefficients)", ff(2.0), j0, atol=1e-6)
    vals = [ff(k) for k in np.linspace(0.0, 3.0, 31)]
    chk.true("spin-only f(k) decreases monotonically", np.all(np.diff(vals) < 0))
    chk.true("the ion label is canonical ('Yb3' -> 'Yb3+')", sptk.MagneticFormFactor("Yb3").ion == "Yb3+")
    yb, yb2 = sptk.MagneticFormFactor("Yb3+"), sptk.MagneticFormFactor("Yb3+", j2_weight=0.5)
    chk.close("j2_weight leaves f(0) alone", yb2(0.0), yb(0.0), atol=1e-12)
    # Yb3+ <j2>(k) = s^2 [0.157 e^{-18.5553 s^2} + 0.8484 e^{-6.5403 s^2} + 0.888 e^{-2.0367 s^2} + 0.0318],
    # s = k/(4 pi) (International Tables, as the repr prints); f = <j0> + c2 <j2>
    s1 = 1.0 / (4 * np.pi)
    j2 = s1 ** 2 * (0.157 * np.exp(-18.5553 * s1 ** 2) + 0.8484 * np.exp(-6.5403 * s1 ** 2)
                    + 0.888 * np.exp(-2.0367 * s1 ** 2) + 0.0318)
    chk.close("j2_weight adds +c2 <j2>: f(1) - f0(1) = 0.5 <j2>(1)", yb2(1.0) - yb(1.0), 0.5 * j2, atol=1e-5)
    chk.raises("an unknown ion is refused", ValueError, lambda: sptk.MagneticFormFactor("Xx3+"))
    chk.raises("an untabulated charge is refused", ValueError, lambda: sptk.MagneticFormFactor("Ni9+"))
    chk.raises("negative |k| is refused", ValueError, lambda: ff(-1.0))


def test_polarization(chk):
    chk.section("INS_intensity: polarization factor on a cubic ferromagnet")
    latt, model, R, s = cubic_fm()
    chk.true("the spins point along -z", s[0][2] < -0.999)

    def dssf(k):
        return sptk.DSSF_LSW(model=model, R=R, T=0.0, k=k, omega_list=OMEGA, orders={1: True},
                             sigma=0.1, apply_g=False)

    dz, dx = dssf([0.0, 0.0, Q]), dssf([Q, 0.0, 0.0])
    chk.close("cubic symmetry: same dispersion along x and z", dz.disp, dx.disp, atol=1e-12)
    chk.true("one-magnon weight is transverse (Szz = 0)", np.abs(dz.Szz).max() < 1e-12)
    Iz = np.asarray(sptk.INS_intensity(dssf=dz, lattice=latt, k=[0.0, 0.0, Q]))
    Ix = np.asarray(sptk.INS_intensity(dssf=dx, lattice=latt, k=[Q, 0.0, 0.0]))
    chk.true("the spectrum carries weight", Iz.max() > 1.0)
    chk.close("k || z: I = Sxx + Syy", Iz, np.asarray(dz.Sxx) + np.asarray(dz.Syy), atol=1e-12)
    chk.close("k || x: I = Syy + Szz", Ix, np.asarray(dx.Syy) + np.asarray(dx.Szz), atol=1e-12)
    chk.close("so I(k || x) = I(k || z) / 2, bin by bin", Ix, Iz / 2.0, atol=1e-12)

    ff = sptk.MagneticFormFactor("Ni2+")
    kabs = 2.0 * np.pi * Q / A  # inverse angstrom
    If = np.asarray(sptk.INS_intensity(dssf=dz, lattice=latt, k=[0.0, 0.0, Q], form_factor=ff))
    chk.close("form factor: I_f = f(|k|)^2 I with |k| = 2 pi q / a", If, ff(kabs) ** 2 * Iz, atol=1e-12)
    In = np.asarray(sptk.INS_intensity(dssf=dz, lattice=latt, k=[0.0, 0.0, Q], form_factor=ff,
                                       unit=sptk.units(length="nm")))
    chk.close("unit=nm reads the lattice in nm: |k| ten times smaller", In,
              ff(kabs / 10.0) ** 2 * Iz, atol=1e-12)

    d0 = dssf([0.0, 0.0, 0.0])
    I0 = sptk.INS_intensity(dssf=d0, lattice=latt, k=[0.0, 0.0, 0.0])
    chk.true("k = 0 gives NaN", len(I0) == len(OMEGA) and all(np.isnan(I0)))
    empty = sptk.DSSF_LSW(model=model, R=R, T=0.0, k=[0.0, 0.0, Q], omega_list=OMEGA, orders={})
    chk.true("empty spectral components give an empty list",
             len(empty.Sxx) == 0 and sptk.INS_intensity(dssf=empty, lattice=latt, k=[0.0, 0.0, Q]) == [])


def test_oblique(chk):
    chk.section("INS_intensity: full projector contraction at an oblique k, orthorhombic and triclinic cells")
    # spins along a generic direction n, so every symmetric cross term S^{mu nu} + S^{nu mu} is
    # nonzero and unequal; k has three nonzero, unequal components
    n = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
    k = [0.1, 0.2, 0.18]
    ff = sptk.MagneticFormFactor("Ni2+")
    cells = (("orthorhombic", np.diag([4.0, 5.0, 6.0])),   # r.l.u. and Cartesian directions differ
             ("triclinic", np.array([[4.0, 0.0, 0.0], [1.2, 5.0, 0.0], [0.6, -0.9, 6.0]])))   # rows a_j
    for cell, A in cells:
        with suppress_stdout():
            latt = sptk.lattice(basis_a=A.tolist(), pos_sub=[[0, 0, 0]],
                                basis_A=[[1, 0, 0], [0, 1, 0], [0, 0, 1]], verbose=False)
            model = sptk.model_spin(S=1.0, mode="dipole", lattice=latt, verbose=False)
            add_xyz_shell(model, latt, [(1, 0, 0), (0, 1, 0), (0, 0, 1)], sptk.Vec3(-1.0, -1.0, -1.0))
            model.add_zeeman(b=sptk.Vec3(*(-0.1 * n)), site=0)   # +b.S: S anti-aligns with b
            model.simplify(verbose=False).finalize_parameters(verbose=False)
            s, _ = model.optimize_spins_dipole(total_seeds=4)
            R = model.init_LSW(s_min=sptk.Vec3List(1, sptk.Vec3(*n)))   # the exact ground state
        chk.close(f"{cell}: optimizer finds spins along n", [s[0][i] for i in range(3)], n, atol=1e-6)
        d = sptk.DSSF_LSW(model=model, R=R, T=0.0, k=k, omega_list=OMEGA, orders={1: True}, sigma=0.1,
                          apply_g=False)
        chk.true(f"{cell}: symmetric cross terms are nonzero",
                 min(np.abs(d.SxyPyx_R).max(), np.abs(d.SyzPzy_R).max(), np.abs(d.SzxPxz_R).max()) > 0.1)
        # transverse one-magnon weight along n: S^ab + S^ba = -n_a n_b (Sxx + Syy + Szz), each slot by name
        tr = np.asarray(d.Sxx) + np.asarray(d.Syy) + np.asarray(d.Szz)
        for f, (i, j) in (("SxyPyx_R", (0, 1)), ("SyzPzy_R", (1, 2)), ("SzxPxz_R", (2, 0))):
            chk.close(f"{cell}: {f} = -n_{'xyz'[i]} n_{'xyz'[j]} trace", getattr(d, f), -n[i] * n[j] * tr, atol=1e-10)
        # one-way precession about n: (S^ab - S^ba)/i = n_c trace for cyclic (a, b, c)
        for f, c in (("SxyMyx_I", 2), ("SyzMzy_I", 0), ("SzxMxz_I", 1)):
            chk.close(f"{cell}: {f} = n_{'xyz'[c]} trace", getattr(d, f), n[c] * tr, atol=1e-10)

        def projected(kc):
            q = kc / np.linalg.norm(kc)
            ref = sum((1 - q[m] ** 2) * np.asarray(getattr(d, f)) for m, f in enumerate(("Sxx", "Syy", "Szz")))
            return ref - (q[0] * q[1] * np.asarray(d.SxyPyx_R) + q[1] * q[2] * np.asarray(d.SyzPzy_R)
                          + q[2] * q[0] * np.asarray(d.SzxPxz_R))

        # the Cartesian momentum k = sum_i k_i b_i, with b_i . a_j = 2 pi delta_ij (rows of 2 pi (A^-1)^T)
        kc = np.array(k) @ (2 * np.pi * np.linalg.inv(A).T)
        I = np.asarray(sptk.INS_intensity(dssf=d, lattice=latt, k=k))
        chk.close(f"{cell}: I = sum (delta - q q) S at k = sum_i k_i b_i, cross terms entering once as the stored sums",
                  I, projected(kc), atol=1e-12)
        If = np.asarray(sptk.INS_intensity(dssf=d, lattice=latt, k=k, form_factor=ff))
        chk.close(f"{cell}: form factor at that |k| = {np.linalg.norm(kc):.4f} 1/angstrom", If,
                  ff(np.linalg.norm(kc)) ** 2 * I, atol=1e-12)
        if cell == "triclinic":
            # measured: a transposed reciprocal basis (rows of 2 pi A^-1) misses the projector by 0.15 (peak 3.8)
            # and the form-factor scale by 2.6e-3
            kt = np.array(k) @ (2 * np.pi * np.linalg.inv(A))
            chk.true("triclinic: a transposed reciprocal basis would be told apart",
                     np.abs(projected(kt) - I).max() > 0.05
                     and np.abs(ff(np.linalg.norm(kt)) ** 2 * I - If).max() > 1e-4)


def test_validation(chk):
    chk.section("INS_intensity: argument validation")
    latt, model, R, _ = cubic_fm()
    d = sptk.DSSF_LSW(model=model, R=R, T=0.0, k=[0.0, 0.0, Q], omega_list=OMEGA, orders={1: True},
                      sigma=0.1)
    with suppress_stdout():
        sq = sptk.lattice(name="square", basis_A=[[1, 0], [0, 1]], verbose=False)
    try:
        sptk.INS_intensity(dssf=d, lattice=sq, k=[0.0, 0.0, Q])
        msg = ""
    except ValueError as e:
        msg = str(e)
    chk.true("a 2D lattice is refused for its dimension", "3D lattice" in msg, msg)
    chk.raises("k needs three components", ValueError,
               lambda: sptk.INS_intensity(dssf=d, lattice=latt, k=[0.0, Q]))


def main():
    chk = Checker("neutron")
    for fn in (test_form_factor, test_polarization, test_oblique, test_validation):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
