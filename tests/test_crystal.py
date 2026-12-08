"""Crystal symmetry analysis: space-group honoring, origin/axis settings, and site symmetry.

Reference values are the tabulated crystallographic facts (International Tables): for each cell
the requested space group must be honored, and the Wyckoff letter and oriented site-symmetry
symbol must be reported in the crystal's OWN input-cell frame -- not Spglib's length-sorted
standardized frame.  The two Pmmn (SG59) cases are the sharp test of that: a mirror perpendicular
to a must read ``m..`` (Wyckoff e), and one perpendicular to b must read ``.m.`` (Wyckoff f),
even though the raw standardization would swap a<->b and report the other label. Non-orthorhombic
cells and frames matching no tabulated setting fall back to Spglib's standardized labels.
"""
import sys

import spintoolkit as sptk

from _sptk_test_utils import Checker, suppress_stdout


def basis(a, b, c, alpha, beta, gamma):
    """Conventional-cell basis (list[list[float]]) from lattice parameters."""
    return sptk.lattice_angle2basis(a=a, b=b, c=c, alpha=alpha, beta=beta, gamma=gamma)


def _crystal(**kw):
    with suppress_stdout():
        return sptk.Crystal(**kw)


def _throws(fn):
    try:
        with suppress_stdout():
            fn()
        return False
    except Exception:  # noqa: BLE001
        return True


def test_spacegroup_honored(chk):
    chk.section("requested space group honored on a magnetic-only sublattice + origin choice")
    # CeF3 (P-3c1, SG165): only the magnetic Ce sublattice given. Its 6-atom orbit has accidental
    # symmetry higher than 165, but the requested group is honored. Ce sits on Wyckoff 6f, '.2.'.
    cef3 = _crystal(basis_a=basis(7.1293, 7.1293, 7.2846, 90, 90, 120),
                    pos_sub=[[0.34175, 0.0, 0.25]], spacegroup_number=165)
    chk.true("CeF3 spacegroup string contains '(165)'", "(165)" in cef3.spacegroup)
    chk.true("CeF3 orbit has 6 sites", len(cef3.pos_sub) == 6)
    ss = cef3.sitesyms[0]
    chk.true("CeF3 site symmetry '.2.' / 6f", ss.symbol == ".2." and ss.wyckoff == "f" and ss.multiplicity == 6)

    # Fd-3m (SG227) has two origin choices; with no setting given the ITA standard (origin choice 2,
    # inversion at origin) is used, so [0,0,0] is the .-3m 16c orbit (diamond itself is 8a).
    diam = _crystal(basis_a=basis(3.57, 3.57, 3.57, 90, 90, 90),
                    pos_sub=[[0.0, 0.0, 0.0]], spacegroup_number=227)
    chk.true("diamond expands to 16 sites", len(diam.pos_sub) == 16)
    ss = diam.sitesyms[0]
    chk.true("diamond site symmetry '.-3m' / 16c", ss.symbol == ".-3m" and ss.wyckoff == "c" and ss.multiplicity == 16)

    # Hermann-Mauguin symbol overload builds the same setting.
    diam_sym = _crystal(basis_a=basis(3.57, 3.57, 3.57, 90, 90, 90),
                        pos_sub=[[0.0, 0.0, 0.0]], symbol="F d -3 m")
    chk.true("symbol overload -> '.-3m'", diam_sym.sitesyms[0].symbol == ".-3m")


def test_input_frame_orientation(chk):
    chk.section("Pmmn (SG59): oriented site symmetry reported in the input-cell frame")
    # RuCl3-like (a=10.58 > c=6.11 > b=5.63): Ru at (1/4, y, z) is on the mirror perpendicular to a,
    # so 'm..' at Wyckoff 4e. Spglib's length-sorted standardization would swap a<->b and say '.m.'/4f.
    rucl3 = _crystal(basis_a=basis(10.5757, 5.6338, 6.1059, 90, 90, 90),
                     pos_sub=[[0.25, 0.01634, 0.2555]], spacegroup_number=59, symprec=1e-3)
    ss = rucl3.sitesyms[0]
    chk.true("mirror perp a -> 'm..' / 4e", ss.symbol == "m.." and ss.wyckoff == "e" and ss.multiplicity == 4)

    # NaV2O5-like (a=11.30 > c=4.68 > b=3.61): V at (x, 1/4, z) is on the mirror perpendicular to b,
    # so '.m.' at Wyckoff 4f.
    nav2o5 = _crystal(basis_a=basis(11.2966, 3.6145, 4.6841, 90, 90, 90),
                      pos_sub=[[0.0983, 0.25, 0.1111]], spacegroup_number=59, symprec=1e-3)
    ss = nav2o5.sitesyms[0]
    chk.true("mirror perp b -> '.m.' / 4f", ss.symbol == ".m." and ss.wyckoff == "f" and ss.multiplicity == 4)

    # Both orbits in ONE Pmmn cell (a > b, so Spglib swaps a<->b): a single Hall setting must label
    # BOTH in the input frame at once -- the case no sibling-Hall reselection can satisfy.
    def quarter(v):
        v -= int(v // 1)
        return abs(v - 0.25) < 1e-3 or abs(v - 0.75) < 1e-3

    pmmn2 = _crystal(basis_a=basis(10.5, 6.3, 7.1, 90, 90, 90),
                     pos_sub=[[0.25, 0.11, 0.31], [0.42, 0.25, 0.13]],
                     spacegroup_number=59, types=["A", "B"], symprec=1e-3)
    orb_a, orb_b = [], []
    for i in range(pmmn2.num_sub()):
        p = pmmn2.pos_sub[i]
        qx, qy = quarter(p[0]), quarter(p[1])
        sy = pmmn2.sitesyms[i]
        if qx and not qy:
            orb_a.append(sy.symbol == "m.." and sy.wyckoff == "e" and sy.multiplicity == 4)
        if qy and not qx:
            orb_b.append(sy.symbol == ".m." and sy.wyckoff == "f" and sy.multiplicity == 4)
    chk.true("two-orbit Pmmn: exactly eight sites, each in one of the two orbits",
             pmmn2.num_sub() == 8 and len(orb_a) + len(orb_b) == 8)
    chk.true("two-orbit Pmmn: all four perp-a sites are 'm..'/e/4", len(orb_a) == 4 and all(orb_a))
    chk.true("two-orbit Pmmn: all four perp-b sites are '.m.'/f/4", len(orb_b) == 4 and all(orb_b))


def test_alternative_setting_frame(chk):
    chk.section("SG 62: the oriented symbol follows the setting of the input cell (Pbnm vs Pnma)")
    # the same 4c site: its mirror is perpendicular to c in a Pbnm-frame cell ('..m') and to b in the
    # standard Pnma frame ('.m.'); the Wyckoff letter and multiplicity are unchanged
    a, b, c = 5.5, 7.6, 5.3

    def orbit(cr, axes=(0, 1, 2)):
        """The site orbit mod 1, with the coordinates read in the given axis order."""
        return sorted(tuple(round(cr.pos_sub[i][ax] % 1.0, 6) % 1.0 for ax in axes) for i in range(cr.num_sub()))

    # the same cell in Pnma axes (a, b, c)_Pnma = (b, c, a)_Pbnm, site (x, y, 1/4) -> (y, 1/4, x)
    pnma = _crystal(basis_a=basis(c, b, a, 90, 90, 90), pos_sub=[[0.06, 0.25, 0.99]], spacegroup_number=62)
    ss = pnma.sitesyms[0]
    chk.true("standard Pnma frame -> '.m.' / 4c", ss.symbol == ".m." and ss.wyckoff == "c" and ss.multiplicity == 4)
    for kw in (dict(symbol="P b n m"), dict(spacegroup_number=62, setting="cab")):
        cr = _crystal(basis_a=basis(a, c, b, 90, 90, 90), pos_sub=[[0.99, 0.06, 0.25]], **kw)
        ss = cr.sitesyms[0]
        chk.true(f"Pbnm frame {kw} -> '..m' / 4c", ss.symbol == "..m" and ss.wyckoff == "c" and ss.multiplicity == 4)
        # a wrongly resolved setting (e.g. Pnam) can keep the labels but not the orbit
        chk.true(f"Pbnm frame {kw}: the 4-site orbit is the Pnma one read in Pbnm axes",
                 cr.num_sub() == 4 and orbit(cr, (1, 2, 0)) == orbit(pnma))


def test_setting_selection(chk):
    chk.section("R-3m (SG166): hexagonal vs rhombohedral axes select the right setting")
    # Hexagonal axes: 36 operations, site -3m, multiplicity 3.
    r_hex = _crystal(basis_a=basis(3.0, 3.0, 9.0, 90, 90, 120),
                     pos_sub=[[0.0, 0.0, 0.0]], spacegroup_number=166)
    chk.true("R-3m hex: 36 symops, '-3m', mult 3",
             len(r_hex.symops) == 36 and r_hex.sitesyms[0].symbol == "-3m"
             and r_hex.sitesyms[0].multiplicity == 3)
    # Rhombohedral axes (setting 'R'): the primitive cell has 12 operations, multiplicity 1.
    r_rho = _crystal(basis_a=basis(5.0, 5.0, 5.0, 40, 40, 40),
                     pos_sub=[[0.0, 0.0, 0.0]], spacegroup_number=166, setting="R")
    chk.true("R-3m rho: 12 symops, '-3m', mult 1",
             len(r_rho.symops) == 12 and r_rho.sitesyms[0].symbol == "-3m"
             and r_rho.sitesyms[0].multiplicity == 1)


def test_symprec_scale_invariance(chk):
    chk.section("symmetry detection is scale-invariant (fractional symprec)")
    # A 200 A cubic cell with a body-centering translation carrying a 1e-6 fractional wobble is
    # recognized only when symprec is applied fractionally: the two sites become one class (Im-3m,
    # 96 operations). An absolute 1e-5 A tolerance would reject the 2e-4 A offset.
    big = _crystal(basis_a=basis(200.0, 200.0, 200.0, 90, 90, 90),
                   pos_sub=[[0.0, 0.0, 0.0], [0.500001, 0.5, 0.5]])
    chk.true("body-centered 200A cell: 96 symops", len(big.symops) == 96)
    chk.true("both sites in one equivalence class", len(big.equiv_sites(site=0)) == 2)


def test_invalid_input_rejected(chk):
    chk.section("invalid input is rejected with exceptions (holds in release builds too)")
    b = basis(3.57, 3.57, 3.57, 90, 90, 90)
    chk.true("empty positions throws", _throws(lambda: sptk.Crystal(basis_a=b, pos_sub=[])))
    chk.true("spacegroup < 1 throws",
             _throws(lambda: sptk.Crystal(basis_a=b, pos_sub=[[0.0, 0.0, 0.0]], spacegroup_number=0)))
    chk.true("spacegroup > 230 throws",
             _throws(lambda: sptk.Crystal(basis_a=b, pos_sub=[[0.0, 0.0, 0.0]], spacegroup_number=231)))
    two = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]
    # valid controls first, so each refusal below fails for one reason only. The labels are species: distinct ones
    # make the body-centered pair CsCl (two classes), identical ones bcc (one class).
    cscl = _crystal(basis_a=b, pos_sub=two, types=["A", "B"])
    bcc = _crystal(basis_a=b, pos_sub=two, types=["A", "A"])
    chk.true("distinct labels: Pm-3m (221), 48 symops, the two sites inequivalent",
             "(221)" in cscl.spacegroup and len(cscl.symops) == 48 and len(cscl.equiv_sites(site=0)) == 1)
    chk.true("identical labels: Im-3m (229), 96 symops, the two sites equivalent",
             "(229)" in bcc.spacegroup and len(bcc.symops) == 96 and len(bcc.equiv_sites(site=0)) == 2)
    chk.raises("types size mismatch is refused", ValueError,
               lambda: sptk.Crystal(basis_a=b, pos_sub=two, types=["A"]))
    chk.raises("integer types are refused (labels are strings)", TypeError,
               lambda: sptk.Crystal(basis_a=b, pos_sub=two, types=[0, 1]))
    chk.raises("the 1.6.2 Crystal(name=) constructor is gone", TypeError, lambda: sptk.Crystal(name="fcc"))
    fcc = _crystal(basis_a=b, pos_sub=[[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
    chk.true("fcc from basis_a/pos_sub: 4 sites, 192 symops, Fm-3m (225)",
             fcc.num_sub() == 4 and len(fcc.symops) == 192 and "(225)" in fcc.spacegroup)


def main():
    chk = Checker("crystal")
    for fn in (test_spacegroup_honored, test_input_frame_orientation, test_alternative_setting_frame,
               test_setting_selection,
               test_symprec_scale_invariance, test_invalid_input_rejected):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
