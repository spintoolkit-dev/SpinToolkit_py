"""lattice geometry + units + fourier_spin sanity.

Geometry checks: neighbor counts and bond-length shells (analytic facts), coordinate
round-trips, angle<->basis conversion, the polarization projector, unit conversions, and a
Fourier-transform sanity check.
"""
import os
import sys
import tempfile

import numpy as np
import spintoolkit_py as sptk

from _sptk_test_utils import Checker, to_np, mat3_to_np, suppress_stdout

TOL = 1e-10


def stdout_of(fn):
    """Return everything the compiled library writes to fd 1 while ``fn()`` runs.

    Mirrors ``suppress_stdout`` (fd-level, since redirect_stdout misses C++ prints) but captures
    to a temp file instead of discarding, so the presence/absence of a banner can be asserted.
    """
    sys.stdout.flush()
    saved = os.dup(1)
    with tempfile.TemporaryFile(mode="w+") as tf:
        try:
            os.dup2(tf.fileno(), 1)
            fn()
            sys.stdout.flush()
        finally:
            os.dup2(saved, 1)
            os.close(saved)
        tf.seek(0)
        return tf.read()

# (name, l, dim, num_sub, nearest-neighbor count for sub 0)
LATTICES = [
    ("chain", [4], 1, 1, 2),
    ("square", [3, 3], 2, 1, 4),
    ("triangular", [3, 3], 2, 1, 6),
    ("honeycomb", [3, 3], 2, 2, 3),
    ("kagome", [2, 2], 2, 3, 4),
    ("cubic", [2, 2, 2], 3, 1, 6),
]


def build(name, l):
    with suppress_stdout():
        return sptk.lattice(name=name, l=l)


def test_geometry(chk):
    chk.section("built-in lattices: dim / num_sub / nearest-neighbor count")
    for name, l, dim, num_sub, nn in LATTICES:
        latt = build(name, l)
        chk.true(f"{name} dim=={dim}", latt.dim == dim)
        chk.true(f"{name} num_sub=={num_sub}", latt.num_sub == num_sub)
        chk.true(f"{name} total_sites==prod(l)*num_sub",
                 latt.total_sites() == int(np.prod(l)) * num_sub)
        bl = latt.bond_length_min()
        bonds = latt.all_bonds_for_site(sub=0, min_len=bl * 0.5, max_len=bl * 1.001, tol_rel=1e-4)
        chk.true(f"{name} nearest-neighbor count=={nn}", len(bonds) == nn)
        # all reported NN bond lengths equal the minimal bond length
        chk.true(f"{name} NN lengths == bond_length_min",
                 all(abs(b[0] - bl) < 1e-6 for b in bonds))


def test_bond_shells(chk):
    chk.section("all_bonds_on_lattice: shell lengths (square {1,sqrt2,2}, triangular {1,sqrt3,2})")
    sq = build("square", [4, 4])
    shells = sq.all_bonds_on_lattice(n_neighbors=3, tol_rel=1e-4)
    lens = [s[0] for s in shells]
    chk.close("square shell lengths", lens, [1.0, np.sqrt(2.0), 2.0], atol=1e-6)
    counts = [len(s[1]) for s in shells]
    chk.true("square: three non-empty shells", len(shells) == 3 and all(c > 0 for c in counts))

    tr = build("triangular", [4, 4])
    tl = [s[0] for s in tr.all_bonds_on_lattice(n_neighbors=3, tol_rel=1e-4)]
    chk.close("triangular shell lengths", tl, [1.0, np.sqrt(3.0), 2.0], atol=1e-6)


def test_coordinate_roundtrips(chk):
    chk.section("site<->coor roundtrip, coor2cart vs basis_a@coor, k2superlattice")
    for name, l in [("honeycomb", [3, 3]), ("kagome", [2, 3]), ("cubic", [2, 2, 2])]:
        latt = build(name, l)
        ok = all(latt.coor2site(coor=latt.site2coor(site=s)[0], sub=latt.site2coor(site=s)[1]) == s
                 for s in range(latt.total_sites()))
        chk.true(f"{name} site<->coor roundtrip (all sites)", ok)

    # coor2cart == basis_a @ coor  (for sub 0, no sublattice offset on Bravais lattices)
    tr = build("triangular", [4, 4])
    ba = to_np(tr.basis_a)  # 2x2 for a 2D lattice
    for coor in ([2, 1], [0, 3], [3, 3]):
        cart = np.array(tr.coor2cart(coor=coor))[: tr.dim]
        chk.close(f"triangular coor2cart{coor}", cart, ba[: tr.dim, : tr.dim] @ np.array(coor), atol=TOL)

    # k2superlattice: k = K + ktilde, ktilde in [0,1)
    latt = build("triangular", [3, 3])
    for k in ([0.3, 0.7], [1.2, -0.4], [0.0, 0.0]):
        K, kt = latt.k2superlattice(k=k)
        chk.true(f"k2superlattice ktilde in [0,1) for k={k}", all(-1e-12 <= t < 1.0 + 1e-12 for t in kt))


def test_polarization(chk):
    chk.section("polarization_matrix = delta - k_hat k_hat (3D)")
    latt = build("cubic", [1, 1, 1])
    bb = to_np(latt.basis_b)  # 3x3, columns = b_j
    for k in ([0.3, 0.0, 0.0], [0.2, -0.4, 0.5], [0.1, 0.1, 0.1]):
        P = mat3_to_np(latt.polarization_matrix(k=k))
        chk.close("P symmetric", P, P.T, atol=TOL)
        chk.close("P idempotent (projector)", P @ P, P, atol=TOL)
        chk.close("trace P == 2", np.trace(P), 2.0, atol=TOL)
        # P annihilates k_hat (cartesian): k_cart = basis_b @ k
        kcart = bb @ np.array(k)
        khat = kcart / np.linalg.norm(kcart)
        chk.close("P k_hat == 0", P @ khat, np.zeros(3), atol=TOL)


def test_angle_basis(chk):
    chk.section("lattice_angle2basis <-> lattice_basis2angle roundtrip")
    for (a, b, c, al, be, ga) in [(3.0, 4.0, 5.0, 80.0, 95.0, 110.0),
                                  (1.0, 1.0, 1.0, 90.0, 90.0, 90.0),
                                  (5.761, 5.761, 12.201, 90.0, 90.0, 120.0)]:
        basis = sptk.lattice_angle2basis(a=a, b=b, c=c, alpha=al, beta=be, gamma=ga)
        ra, rb, rc, ral, rbe, rga = sptk.lattice_basis2angle(basis_a=basis)
        chk.close(f"roundtrip lengths ({a},{b},{c})", [ra, rb, rc], [a, b, c], atol=1e-6)
        chk.close(f"roundtrip angles ({al},{be},{ga})", [ral, rbe, rga], [al, be, ga], atol=1e-6)


def test_units(chk):
    chk.section("units: conversion constants")
    u = sptk.units(energy="meV", length="angstrom")
    chk.close("meV base == 1", u.meV, 1.0, atol=TOL)
    chk.close("angstrom base == 1", u.angstrom, 1.0, atol=TOL)
    chk.close("nm == 10 angstrom", u.nm, 10.0, atol=TOL)
    # 1 meV in Kelvin: k_B = 0.0861733 meV/K -> 1 meV = 11.6045 K, so meV expressed in K units = 0.0861733
    chk.close("k_B (meV/K)", u.K, 0.0861733, atol=1e-6)
    chk.close("h (meV/THz)", u.THz, 4.135667, atol=1e-5)
    chk.true("mu_B*T positive", u.T > 0)


def test_fourier_spin(chk):
    chk.section("fourier_spin: uniform (FM) config peaks only at Gamma")
    latt = build("square", [4, 4])
    L = latt.total_sites()
    s = sptk.Vec3List(L, sptk.Vec3(0.0, 0.0, 1.0))  # all spins along z
    # at Gamma (k=0): |S_k| = sqrt(L) (per the 1/sqrt(L) normalization) along z
    cx, cy, cz = sptk.fourier_spin(lattice=latt, s=s, k=[0.0, 0.0])
    chk.close("uniform config: Gamma weight along z", abs(cz), np.sqrt(L), atol=1e-8)
    chk.close("uniform config: Gamma x,y ~ 0", [abs(cx), abs(cy)], [0.0, 0.0], atol=1e-8)
    # at a generic non-Gamma k, the uniform config has ~zero weight
    cx2, cy2, cz2 = sptk.fourier_spin(lattice=latt, s=s, k=[0.5, 0.0])
    chk.close("uniform config: non-Gamma weight ~ 0", abs(cz2), 0.0, atol=1e-8)


def test_verbose_flag(chk):
    chk.section("lattice(..., verbose=) controls the cell printout")
    quiet = stdout_of(lambda: sptk.lattice(name="square", l=[2, 2], verbose=False))
    loud = stdout_of(lambda: sptk.lattice(name="square", l=[2, 2], verbose=True))
    chk.true("verbose=False prints nothing", quiet.strip() == "")
    chk.true("verbose=True prints the cell", len(loud.strip()) > 0)


def main():
    chk = Checker("lattice")
    for fn in (test_geometry, test_bond_shells, test_coordinate_roundtrips,
               test_polarization, test_angle_basis, test_units, test_fourier_spin,
               test_verbose_flag):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
