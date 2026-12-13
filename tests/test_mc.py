"""Monte Carlo (classical): energy-trend and ground-state-approach sanity checks.

MC is stochastic, so assertions are trends / bounds (with a fixed seed for reproducibility),
not tight numbers.  Kept small & short (a few thousand single-spin sweeps) so the file runs in
seconds. Scratch snapshots use a temporary directory for each run.
"""
import sys
import tempfile

import numpy as np
import spintoolkit as sptk

from _sptk_test_utils import Checker, add_xyz_shell, suppress_stdout

_scratch = tempfile.TemporaryDirectory(prefix="sptk_mc_")
DUMP = _scratch.name


def build_square_fm(S=0.5, l=8):
    latt = sptk.lattice(name="square", basis_A=[[l, 0], [0, l]])
    model = sptk.model_spin(S=S, mode="dipole", lattice=latt, verbose=False)
    add_xyz_shell(model, latt, [(1, 0), (0, 1)], sptk.Vec3(-1.0, -1.0, -1.0))  # ferromagnet
    model.simplify(verbose=False).finalize_parameters(verbose=False)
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
        mc.change_temperature(T=0.05, log=False)
        for _ in range(600):
            mc.update_heatbath(model=model, s=s)
        e_lo = mc.Energy()

    L = latt.total_sites()
    chk.true("heatbath ratio_accept == 1.0 (always accepts)", mc.ratio_accept == 1.0)
    chk.true("E(low T) < E(high T)", e_lo < e_hi)
    # classical FM ground state per site = -(z/2)|J|S^2 = -0.5; low-T MC gets within ~10-15%.
    # Threshold -0.40 (measured e_lo/L ~ -0.45 across seeds) leaves margin for the reseed an
    # image rebuild induces, while still catching a broken FM (which would not order, ~0).
    chk.true("E_lo/site approaches -0.5 (< -0.40)", e_lo / L < -0.40)
    chk.true("E_lo/site not below classical GS", e_lo / L > -0.5 - 1e-6)
    mx, my, mz = model.magnetization(s=s, apply_g=False)   # mean S_i = S s_i per site (max 0.5)
    m = np.sqrt(mx * mx + my * my + mz * mz)
    chk.true("FM magnetization sizeable at low T (|m|>0.3)", m > 0.3)


def test_ising_honeycomb(chk):
    chk.section("mc_Ising honeycomb (nearest-neighbor FM Ising, J=-1): cools to GS E/site=-0.375")
    with suppress_stdout():
        latt = sptk.lattice(name="honeycomb", basis_A=[[8, 0], [0, 8]])
        model = sptk.model_spin(S=0.5, mode="dipole", lattice=latt, verbose=False)
        # nearest-neighbor A->B Ising exchange (z-only), ferromagnetic (J=-1): GS is fully aligned
        add_xyz_shell(model, latt, [(0, 0), (-1, 0), (-1, -1)], sptk.Vec3(0, 0, -1.0), sub_src=0, sub_dst=1)
        model.simplify(verbose=False).finalize_parameters(verbose=False)
        mc = sptk.mc_Ising(seed_global=2, seed_local=0, Ti=2.0, dump_dir=DUMP)
        s = sptk.Vec3List(latt.total_sites(), sptk.Vec3(0.0, 0.0, 1.0))
        mc.set_random(model=model, s=s)
        for _ in range(50):
            mc.update_metropolis(model=model, s=s)
        e_hi = mc.Energy()
        mc.change_temperature(T=0.2, log=False)
        for _ in range(400):
            mc.update_metropolis(model=model, s=s)
        e_lo = mc.Energy()

    L = latt.total_sites()
    chk.true("Metropolis ratio_accept in [0,1]", 0.0 <= mc.ratio_accept <= 1.0)
    chk.true("Ising: E(low T) < E(high T)", e_lo < e_hi)
    # classical FM-Ising GS per site = -(z/2)|J|S^2 = -(3/2)(1)(1/4) = -0.375 (value-pinned so a
    # wrong prefactor/sign is caught; tol allows a few residual thermal defects on a reseed).
    chk.true("Ising E_lo/site == -0.375 (FM-Ising GS)", abs(e_lo / L + 0.375) < 0.03)


def test_specific_heat_bootstrap(chk):
    chk.section("specific_heat_bootstrap == beta^2 Var(E)/L (validates both prefactors)")
    T, offset = 0.5, 200
    with suppress_stdout():
        latt, model = build_square_fm(S=0.5, l=8)
        L = latt.total_sites()
        mc = sptk.mc_dipole(seed_global=3, seed_local=0, Ti=1.0, dump_dir=DUMP)
        s = sptk.Vec3List(L)
        mc.set_random(model=model, s=s)
        mc.change_temperature(T=T, log=False)
        energies = []
        for sweep in range(600):
            mc.update_metropolis(model=model, s=s)
            energies.append(mc.Energy())
        c, c_err = mc.specific_heat_bootstrap(L=L, Energy_list=energies, offset=offset)

    # C = beta^2 (<E^2> - <E>^2) / L. beta=1/T != 1 exercises the beta^2 factor; the cross-check
    # value-validates both prefactors (a missing /L is ~64x off, a missing beta^2 is 4x at T=0.5,
    # both caught). Measured c/c_ref ~ 0.98-1.01 across seeds, so the [0.8,1.25] band leaves ~10x
    # margin while still catching a subtle (>=1.25x) prefactor error.
    c_ref = (1.0 / T) ** 2 * np.var(np.array(energies[offset:])) / L
    chk.true("specific heat c > 0", c > 0.0)
    # the energies fluctuate (Var(E) > 0), so a bootstrap error of exactly 0 would be wrong
    chk.true(f"specific heat error is finite and > 0 ({c_err:.2e})", np.isfinite(c_err) and c_err > 0.0)
    chk.true("c ~ beta^2 Var(E)/L (within [0.8,1.25]x)", 0.8 * c_ref <= c <= 1.25 * c_ref)


def _square(S, mode, J, l=6):
    with suppress_stdout():
        latt = sptk.lattice(name="square", basis_A=[[l, 0], [0, l]], verbose=False)
        model = sptk.model_spin(S=S, mode=mode, lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(1, 0), (0, 1)], sptk.Vec3(*J))
        model.simplify(verbose=False).finalize_parameters(verbose=False)
    return latt, model


def test_sync_energy(chk):
    chk.section("Energy() is the running total; sync_energy() resets it after outside edits")
    # dipole
    latt, model = _square(1.0, "dipole", (1.0, 1.0, 1.2))
    L = latt.total_sites()
    mc = sptk.mc_dipole(seed_global=1, seed_local=0, Ti=1.0, dump_dir=DUMP)
    s = sptk.Vec3List(L, sptk.Vec3(0.0, 0.0, 1.0))
    mc.set_random(model=model, s=s)
    chk.close("dipole: set_random syncs Energy() = L e(s)", mc.Energy(), L * model.energy_dipole(s=s))
    for i in range(L):
        s[i] = sptk.Vec3(0.0, 0.0, 1.0)
    chk.true("dipole: an outside edit leaves Energy() stale",
             abs(mc.Energy() - L * model.energy_dipole(s=s)) > 1.0)
    mc.sync_energy(model=model, s=s)
    chk.close("dipole: sync_energy restores it (36 x 2.4)", mc.Energy(), 86.4, atol=1e-9)
    for _ in range(200):
        mc.update_metropolis(model=model, s=s, sigma=0.3, p_fresh=0.1)
    chk.close("dipole: the running total tracks 200 Metropolis sweeps", mc.Energy(),
              L * model.energy_dipole(s=s), atol=1e-8)
    # Ising
    latt, model = _square(0.5, "dipole", (0.0, 0.0, -1.0))
    mc = sptk.mc_Ising(seed_global=2, seed_local=0, Ti=2.0, dump_dir=DUMP)
    s = sptk.Vec3List(L, sptk.Vec3(0.0, 0.0, 1.0))
    mc.set_random(model=model, s=s)
    for i in range(0, L, 2):
        s[i] = sptk.Vec3(0.0, 0.0, -1.0)
    mc.sync_energy(model=model, s=s)
    chk.close("Ising: sync_energy matches L e(s)", mc.Energy(), L * model.energy_dipole(s=s))
    for _ in range(100):
        mc.update_metropolis(model=model, s=s)
    chk.close("Ising: the running total tracks 100 sweeps", mc.Energy(), L * model.energy_dipole(s=s),
              atol=1e-9)
    # SU(N)
    latt, model = _square(1.0, "SU(N)", (1.0, 1.0, 1.0))
    mc = sptk.mc_SUN(seed_global=3, seed_local=0, Ti=1.0, dump_dir=DUMP)
    Z = sptk.VecZList()
    Z.resize(L)
    sptk.set_SUN_random(seed=4, Z=Z, N=3)
    mc.set_random(model=model, Z=Z)
    sptk.set_SUN_random(seed=9, Z=Z, N=3)
    mc.sync_energy(model=model, Z=Z)
    chk.close("SU(N): sync_energy matches L e(Z)", mc.Energy(), L * model.energy_SUN(Z=Z))
    e_before = L * model.energy_SUN(Z=Z)
    for _ in range(100):
        mc.update_metropolis(model=model, Z=Z, sigma=0.3, p_fresh=0.2)
    chk.true("SU(N): Metropolis moves the state", abs(L * model.energy_SUN(Z=Z) - e_before) > 1e-3)
    chk.close("SU(N): the running total tracks 100 sweeps", mc.Energy(), L * model.energy_SUN(Z=Z),
              atol=1e-8)


def test_metropolis_step_size(chk):
    chk.section("Metropolis sigma and tune_metropolis_step_size")
    f = sptk.tune_metropolis_step_size
    # sigma * min(2, max(0.5, sqrt(r / target))), clamped to [1e-4, 3]
    for (sig, r, ref) in ((1.0, 0.4, 1.0), (1.0, 0.1, 0.5), (1.0, 0.0, 0.5), (1.0, 1.0, np.sqrt(2.5)),
                          (2.0, 1.0, 3.0), (1e-4, 0.0, 1e-4)):
        chk.close(f"tune(sigma={sig}, r={r}) = {ref:.4g}", f(sigma_current=sig, ratio_accept_measured=r), ref)
    chk.close("the multiplier is capped at 2: tune(0.5, 1.0, target=0.1) = 1.0",
              f(sigma_current=0.5, ratio_accept_measured=1.0, ratio_accept_target=0.1), 1.0)
    chk.close("custom target: tune(1, 0.2, target=0.2) = 1 (0.2 would give 0.707 at the default target)",
              f(sigma_current=1.0, ratio_accept_measured=0.2, ratio_accept_target=0.2), 1.0)
    for kw in (dict(sigma_current=0.0, ratio_accept_measured=0.3),
               dict(sigma_current=float("nan"), ratio_accept_measured=0.3),
               dict(sigma_current=1.0, ratio_accept_measured=1.5),
               dict(sigma_current=1.0, ratio_accept_measured=0.3, ratio_accept_target=1.0)):
        chk.raises(f"tune refuses {kw}", ValueError, lambda kw=kw: f(**kw))

    latt, model = _square(1.0, "dipole", (1.0, 1.0, 1.2))
    L = latt.total_sites()
    # ratio_accept covers the last sweep only, so average it over sweeps from one shared start
    acc = {}
    for sig in (None, 0.1):
        mc = sptk.mc_dipole(seed_global=1, seed_local=0, Ti=0.3, dump_dir=DUMP)
        s = sptk.Vec3List(L, sptk.Vec3(0.0, 0.0, 1.0))
        mc.set_random(model=model, s=s)
        rs = []
        for _ in range(50):
            mc.update_metropolis(model=model, s=s, sigma=sig)
            rs.append(mc.ratio_accept)
        acc[sig] = float(np.mean(rs))
    # measured means: 0.14 (uniform) vs 0.86 (sigma=0.1)
    chk.true(f"a narrow proposal is accepted more often ({acc[None]:.2f} -> {acc[0.1]:.2f})",
             acc[0.1] > acc[None] + 0.3)
    # tune on the mean acceptance of each 20-sweep block; judge by the mean over many sweeps
    sig = 2.0
    for _ in range(20):
        block = []
        for _ in range(20):
            mc.update_metropolis(model=model, s=s, sigma=sig)
            block.append(mc.ratio_accept)
        sig = f(sigma_current=sig, ratio_accept_measured=float(np.mean(block)))
    rs = []
    for _ in range(300):
        mc.update_metropolis(model=model, s=s, sigma=sig)
        rs.append(mc.ratio_accept)
    chk.true(f"tuning lands the mean acceptance near 0.4 ({np.mean(rs):.2f}, sigma 2 -> {sig:.2f})",
             0.3 < np.mean(rs) < 0.5)
    for bad in (0.0, -1.0):
        chk.raises(f"sigma={bad} is refused", ValueError,
                   lambda bad=bad: mc.update_metropolis(model=model, s=s, sigma=bad))
    chk.raises("p_fresh > 1 is refused", ValueError,
               lambda: mc.update_metropolis(model=model, s=s, sigma=0.3, p_fresh=1.5))


def main():
    chk = Checker("monte_carlo")
    for fn in (test_dipole_fm_anneal, test_ising_honeycomb, test_specific_heat_bootstrap,
               test_sync_energy, test_metropolis_step_size):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
