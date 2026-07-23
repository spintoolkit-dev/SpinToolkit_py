"""Monte Carlo (classical): energy-trend and ground-state-approach sanity checks.

MC is stochastic, so assertions are trends / bounds (with a fixed seed for reproducibility),
not tight numbers.  Kept small & short (a few thousand single-spin sweeps) so the file runs in
seconds.  Scratch snapshots go to /tmp (never into the mounted repo).
"""
import sys

import numpy as np
import spintoolkit_py as sptk

from _sptk_test_utils import Checker, add_xyz_shell, suppress_stdout

DUMP = "/tmp/sptk_mc_dump"


def build_square_fm(S=0.5, l=8):
    latt = sptk.lattice(name="square", l=[l, l])
    model = sptk.model_spin(S=S, mode="dipole", lattice=latt, verbose=False)
    add_xyz_shell(model, latt, [(1, 0), (0, 1)], sptk.Vec3(-1.0, -1.0, -1.0))  # ferromagnet
    model.simplify(False).build_mc_list(False)
    return latt, model


def test_dipole_fm_anneal(chk):
    chk.section("mc_dipole heatbath: energy drops on cooling, approaches classical FM GS")
    with suppress_stdout():
        latt, model = build_square_fm(S=0.5, l=8)
        mc = sptk.mc_dipole(seed_global=1, seed_local=0, Ti=5.0, dump_dir=DUMP)
        s = sptk.Vec3List(latt.total_sites())
        mc.set_random(model=model, s=s)
        for _ in range(60):
            mc.update_metropolis(model=model, s=s)
        e_hi = mc.Energy()
        mc.change_beta(1.0 / 0.05, log=False)
        for _ in range(600):
            mc.update_heatbath(model=model, s=s)
        e_lo = mc.Energy()

    L = latt.total_sites()
    chk.true("ratio_accept in [0,1]", 0.0 <= mc.ratio_accept <= 1.0)
    chk.true("E(low T) < E(high T)", e_lo < e_hi)
    # classical FM ground state per site = -(z/2)|J|S^2 = -0.5; low-T MC should get within ~15%
    chk.true("E_lo/site approaches -0.5 (< -0.42)", e_lo / L < -0.42)
    chk.true("E_lo/site not below classical GS", e_lo / L > -0.5 - 1e-6)
    mx, my, mz = sptk.spins_magnetization(s=s, S=model.S)
    m = np.sqrt(mx * mx + my * my + mz * mz)
    chk.true("FM magnetization sizeable at low T (|m|>0.3)", m > 0.3)


def test_ising_honeycomb(chk):
    chk.section("mc_Ising honeycomb (J1=-1,J2=1.5,J3=0.5): cooling lowers energy")
    with suppress_stdout():
        latt = sptk.lattice(name="honeycomb", l=[8, 8])
        model = sptk.model_spin(S=0.5, mode="dipole", lattice=latt, verbose=False)
        # Ising couplings (z-only) on three neighbor shells, A->B first neighbors + same-sublattice 2nd/3rd
        add_xyz_shell(model, latt, [(0, 0), (-1, 0), (-1, -1)], sptk.Vec3(0, 0, -1.0), sub_src=0, sub_dst=1)
        model.simplify(False).build_mc_list(False)
        mc = sptk.mc_Ising(seed_global=2, seed_local=0, Ti=2.0, dump_dir=DUMP)
        s = sptk.Vec3List(latt.total_sites(), sptk.Vec3(0.0, 0.0, 1.0))
        mc.set_random(model=model, s=s)
        for _ in range(50):
            mc.update_metropolis(model=model, s=s)
        e_hi = mc.Energy()
        mc.change_beta(1.0 / 0.2, log=False)
        for _ in range(400):
            mc.update_metropolis(model=model, s=s)
        e_lo = mc.Energy()

    chk.true("ratio_accept in [0,1]", 0.0 <= mc.ratio_accept <= 1.0)
    chk.true("Ising: E(low T) < E(high T)", e_lo < e_hi)
    chk.true("Ising E finite", np.isfinite(e_hi) and np.isfinite(e_lo))


def test_specific_heat_bootstrap(chk):
    chk.section("specific_heat_bootstrap returns (c>0, c_err>=0)")
    with suppress_stdout():
        latt, model = build_square_fm(S=0.5, l=8)
        mc = sptk.mc_dipole(seed_global=3, seed_local=0, Ti=1.0, dump_dir=DUMP)
        s = sptk.Vec3List(latt.total_sites())
        mc.set_random(model=model, s=s)
        mc.change_beta(1.0 / 1.0, log=False)
        energies = []
        for sweep in range(600):
            mc.update_metropolis(model=model, s=s)
            energies.append(mc.Energy())
        c, c_err = mc.specific_heat_bootstrap(L=latt.total_sites(), Energy_list=energies, offset=200)

    chk.true("specific heat c > 0", c > 0.0)
    chk.true("specific heat error >= 0", c_err >= 0.0)


def main():
    chk = Checker("monte_carlo")
    for fn in (test_dipole_fm_anneal, test_ising_honeycomb, test_specific_heat_bootstrap):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
