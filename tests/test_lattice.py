"""lattice geometry + units + fourier_spin sanity.

Geometry checks: neighbor counts and bond-length shells (analytic facts), coordinate
round-trips, angle<->basis conversion, the polarization projector, unit conversions, and a
Fourier-transform sanity check.
"""
import sys

import numpy as np
import spintoolkit as sptk

from _sptk_test_utils import Checker, diag_basis_A, to_np, mat3_to_np, stdout_of, suppress_stdout

TOL = 1e-10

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
        return sptk.lattice(name=name, basis_A=diag_basis_A(l))


def test_geometry(chk):
    chk.section("built-in lattices: dim / num_sub / nearest-neighbor count")
    for name, l, dim, num_sub, nn in LATTICES:
        latt = build(name, l)
        chk.true(f"{name} dim=={dim}", latt.dim == dim)
        chk.true(f"{name} num_sub=={num_sub}", latt.num_sub == num_sub)
        chk.true(f"{name} total_sites==prod(l)*num_sub",
                 latt.total_sites() == int(np.prod(l)) * num_sub)
        bl = latt.bond_length_min()
        bonds = latt.all_bonds_for_site(sub=0, min_dist=bl * 0.5, max_dist=bl * 1.001, tol_rel=1e-4)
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
        cart = np.array(tr.coor2cart(coor=coor))   # dim components, compared in full
        chk.close(f"triangular coor2cart{coor}", cart, ba @ np.array(coor), atol=TOL)

    # k2superlattice: k = K + ktilde, ktilde in [0,1)
    latt = build("triangular", [3, 3])
    for k in ([0.3, 0.7], [1.2, -0.4], [0.0, 0.0]):
        K, kt = latt.k2superlattice(k=k)
        # in units of the superlattice reciprocal basis B = b/3: K = floor(3k), ktilde = 3k - K
        x = 3 * np.asarray(k)
        K_ref = np.floor(x + 1e-9)
        chk.true(f"k2superlattice K = floor(3k) for k={k}", list(K) == [int(v) for v in K_ref])
        chk.close(f"k2superlattice ktilde = 3k - K for k={k}", kt, x - K_ref, atol=1e-9)


def test_polarization(chk):
    chk.section("polarization_matrix = delta - k_hat k_hat (3D)")
    # orthorhombic (r.l.u. and Cartesian directions differ) and triclinic (a transposed reciprocal basis
    # would also differ)
    bases = {"orthorhombic": np.diag([3.0, 4.0, 5.0]).tolist(),
             "triclinic": sptk.lattice_angle2basis(a=3.0, b=4.0, c=5.0, alpha=80.0, beta=95.0, gamma=110.0)}
    for name, basis_a in bases.items():
        with suppress_stdout():
            latt = sptk.lattice(basis_a=basis_a, pos_sub=[[0, 0, 0]], basis_A=diag_basis_A([1, 1, 1]),
                                verbose=False)
        for k in ([0.3, 0.0, 0.0], [0.2, -0.4, 0.5], [0.1, 0.1, 0.1]):
            P = mat3_to_np(latt.polarization_matrix(k=k))
            chk.close(f"{name}: P symmetric", P, P.T, atol=TOL)
            chk.close(f"{name}: P idempotent (projector)", P @ P, P, atol=TOL)
            chk.close(f"{name}: trace P == 2", np.trace(P), 2.0, atol=TOL)
            # Cartesian k from the supplied rows a_i alone (a_i . b_j = 2 pi delta_ij): k_cart = 2 pi a^{-1} k
            kcart = 2 * np.pi * np.linalg.solve(np.array(basis_a, dtype=float), np.array(k))
            khat = kcart / np.linalg.norm(kcart)
            chk.close(f"{name}: P k_hat == 0 at k={k}", P @ khat, np.zeros(3), atol=TOL)


def test_angle_basis(chk):
    chk.section("lattice_angle2basis <-> lattice_basis2angle roundtrip")
    for (a, b, c, al, be, ga) in [(3.0, 4.0, 5.0, 80.0, 95.0, 110.0),
                                  (1.0, 1.0, 1.0, 90.0, 90.0, 90.0),
                                  (5.761, 5.761, 12.201, 90.0, 90.0, 120.0)]:
        basis = sptk.lattice_angle2basis(a=a, b=b, c=c, alpha=al, beta=be, gamma=ga)
        # Gram matrix of the rows: alpha between b and c, beta between a and c, gamma between a and b
        ca, cb, cg = (np.cos(np.radians(x)) for x in (al, be, ga))
        gram = [[a * a, a * b * cg, a * c * cb], [a * b * cg, b * b, b * c * ca], [a * c * cb, b * c * ca, c * c]]
        B = np.array(basis)
        chk.close(f"angle2basis Gram matrix ({al},{be},{ga})", B @ B.T, gram, atol=1e-9)
        ra, rb, rc, ral, rbe, rga = sptk.lattice_basis2angle(basis_a=basis)
        chk.close(f"roundtrip lengths ({a},{b},{c})", [ra, rb, rc], [a, b, c], atol=1e-6)
        chk.close(f"roundtrip angles ({al},{be},{ga})", [ral, rbe, rga], [al, be, ga], atol=1e-6)


def test_units(chk):
    chk.section("units: conversion constants")
    u = sptk.units(energy="meV", length="angstrom")
    chk.close("meV base == 1", u.meV, 1.0, atol=TOL)
    chk.close("angstrom base == 1", u.angstrom, 1.0, atol=TOL)
    chk.close("nm == 10 angstrom", u.nm, 10.0, atol=TOL)
    # with energy in meV, u.K is 1 K in meV: k_B = 0.0861733 meV/K
    chk.close("1 K = 0.0861733 meV", u.K, 0.0861733, atol=1e-6)
    chk.close("h (meV/THz)", u.THz, 4.135667, atol=1e-5)
    chk.true("mu_B*T positive", u.T > 0)


def test_fourier_spin(chk):
    chk.section("fourier_spin: uniform (FM) config peaks only at Gamma")
    latt = build("square", [4, 4])
    L = latt.total_sites()
    s = sptk.Vec3List(L, sptk.Vec3(0.0, 0.0, 1.0))  # all spins along z
    # at Gamma (k=0): S_k = +sqrt(L) (per the 1/sqrt(L) normalization) along z, real and positive
    cx, cy, cz = sptk.fourier_spin(lattice=latt, s=s, k=[0.0, 0.0])
    chk.close("uniform config: Gamma amplitude along z is +sqrt(L)", [cz.real, cz.imag], [np.sqrt(L), 0.0], atol=1e-8)
    chk.close("uniform config: Gamma x,y ~ 0", [abs(cx), abs(cy)], [0.0, 0.0], atol=1e-8)
    # at a nonzero momentum allowed by the periodic cell, the uniform config has zero weight
    cx2, cy2, cz2 = sptk.fourier_spin(lattice=latt, s=s, k=[0.5, 0.0])
    chk.close("uniform config: zero weight at the allowed k = (1/2, 0)", abs(cz2), 0.0, atol=1e-8)
    # signed phase e^{-i k.r}: a 4-site chain with only site 1 along z gives cz(1/4) = e^{-i pi/2}/2
    with suppress_stdout():
        ch = sptk.lattice(name="chain", basis_A=[[4]], verbose=False)
    s4 = sptk.Vec3List(4, sptk.Vec3(1.0, 0.0, 0.0))
    s4[1] = sptk.Vec3(0.0, 0.0, 1.0)
    s4[2] = sptk.Vec3(0.0, 1.0, 0.0)
    c4 = sptk.fourier_spin(lattice=ch, s=s4, k=[0.25])
    chk.close("fourier_spin phase is e^{-i k.r}: (cx, cy, cz) = ((1+i)/2, -1/2, -i/2)", list(c4),
              [(1 + 1j) / 2, -0.5, -0.5j], atol=1e-12)


def test_verbose_flag(chk):
    chk.section("lattice(..., verbose=) controls the cell printout")
    _, quiet = stdout_of(lambda: sptk.lattice(name="square", basis_A=[[2, 0], [0, 2]], verbose=False))
    _, loud = stdout_of(lambda: sptk.lattice(name="square", basis_A=[[2, 0], [0, 2]], verbose=True))
    chk.true("verbose=False prints nothing", quiet.strip() == "")
    chk.true("verbose=True prints the cell", "Real space basis" in loud and "Superlattice" in loud)


def test_k_map(chk):
    chk.section("k_map: the (density+1)^2 points k0 + (i/n)(k1-k0) + (j/n)(k2-k0), any order")

    def matches(dim, n, k0, k1, k2):
        got = np.asarray(sptk.k_map(dim=dim, density=n, k0=k0, k1=k1, k2=k2).k_list)
        k0, k1, k2 = map(np.asarray, (k0, k1, k2))
        ref = np.array([k0 + i / n * (k1 - k0) + j / n * (k2 - k0) for i in range(n + 1) for j in range(n + 1)])
        if got.shape != ref.shape:
            return False
        # one-to-one match within tolerance, independent of order
        dist = np.linalg.norm(got[:, None, :] - ref[None, :, :], axis=2)
        nearest = np.argmin(dist, axis=1)
        return bool(np.all(dist[np.arange(len(got)), nearest] < 1e-9) and len(set(nearest)) == len(ref))

    # The 1.7.0 docstring calls density the "number of points along each linear dimension"; the image counts
    # intervals (density + 1 points per edge, both vertices included), and this pins that behavior.
    chk.true("unit square, density 5: 36 points", matches(2, 5, [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]))
    chk.true("density 1: the four vertices", matches(2, 1, [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]))
    chk.true("skew, offset parallelogram", matches(2, 4, [0.1, 0.2], [0.6, 0.3], [-0.2, 0.9]))
    chk.true("3D parallelogram", matches(3, 4, [0.0, 0.0, 0.5], [1.0, 1.0, 0.5], [0.0, 0.0, 1.5]))
    chk.raises("density 0 is refused", ValueError,
               lambda: sptk.k_map(dim=2, density=0, k0=[0, 0], k1=[1, 0], k2=[0, 1]))
    chk.raises("a k0 of the wrong dimension is refused", ValueError,
               lambda: sptk.k_map(dim=2, density=3, k0=[0, 0, 0], k1=[1, 0], k2=[0, 1]))


def test_vis(chk):
    chk.section("vis: plot_lattice / plot_crystal return plotly figures")
    from spintoolkit import vis
    import plotly.graph_objects as go
    with suppress_stdout():
        latt = sptk.lattice(name="kagome", basis_A=[[2, 0], [0, 2]], verbose=False)
    fig = vis.plot_lattice(latt, n_neighbors=2)
    chk.true("plot_lattice returns a plotly Figure with traces", isinstance(fig, go.Figure) and len(fig.data) > 0)
    with suppress_stdout():
        latt.detect_crystal()
    traces = [d for d in vis.plot_lattice(latt, max_dist=2.01).data if str(d.name).startswith("Bond(")]
    groups = {str(d.legendgroup) for d in traces}
    labels = {(str(d.legendgroup), str(d.name)) for d in traces}
    classes = [b for b in latt.reference_bonds(max_dist=2.01) if not (b.i == b.j and not any(b.G))]
    # measured: 11 legend groups = 11 off-site symmetry classes (equal-length classes stay apart),
    # each with one bond label, named "Bond(i, j, [G_x, G_y])" after its reference bond
    chk.true(f"with a crystal, one bond group per symmetry class ({len(groups)} vs {len(classes)})",
             len(groups) == len(classes) == len(labels) == 11)
    ref_names = {f"Bond({b.i}, {b.j}, [{', '.join(str(int(g)) for g in list(b.G)[:2])}])" for b in classes}
    chk.true("the plotted bond names are the reference bonds' names", {n for _, n in labels} == ref_names)
    chk.raises("max_dist and n_neighbors are exclusive", ValueError,
               lambda: vis.plot_lattice(latt, max_dist=1.0, n_neighbors=1))
    c = sptk.Crystal(basis_a=[[3, 0, 0], [-1.5, 1.5 * np.sqrt(3.0), 0], [0, 0, 5]], pos_sub=[[0.5, 0, 0]],
                     symbol="P 6/m m m", types=["Cu2+"])
    chk.true("plot_crystal returns a plotly Figure", isinstance(vis.plot_crystal(c, n_neighbors=1), go.Figure))


def main():
    chk = Checker("lattice")
    for fn in (test_geometry, test_bond_shells, test_coordinate_roundtrips,
               test_polarization, test_angle_basis, test_units, test_fourier_spin,
               test_verbose_flag, test_k_map, test_vis):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
