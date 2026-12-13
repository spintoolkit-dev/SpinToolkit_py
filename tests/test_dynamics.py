"""Spin dynamics: the ``dynamics`` integrators against exact solutions and exact invariants.

  * A single spin in a field precesses as ds/dt = b x s (E = +b.S with g = 1), at angular frequency
    |b|, independent of S. RK4 and Adams must reproduce the phase, with fourth-order convergence.
  * Undamped LL on an XXZ chain conserves the energy, |s_i| = 1 and the total S^z.
  * Damped stochastic LL (Heun) at T = 0 only lowers the energy and relaxes the spin to -b.
  * At finite T, Langevin (gBAOAB) and stochastic LL (Heun) sample the Boltzmann distribution: for a
    single spin <s_z> = -L(x), with L(x) = coth x - 1/x and x = S|b|/T.
"""
import sys
import tempfile

import numpy as np
import spintoolkit as sptk

from _sptk_test_utils import Checker, add_xyz_shell, suppress_stdout

NT = sptk.total_omp_threads()
_scratch = tempfile.TemporaryDirectory(prefix="sptk_dyn_")
DUMP = _scratch.name


def dyn(dt, T=0.0, seed=1):
    # seeds_local needs one seed per OpenMP thread
    return sptk.dynamics(seed_global=seed, seeds_local=list(range(NT)), Ti=T, dt=dt, dump_dir=DUMP)


def single_spin(b=1.0, S=1.0):
    with suppress_stdout():
        latt = sptk.lattice(name="chain", basis_A=[[1]], verbose=False)
        model = sptk.model_spin(S=S, mode="dipole", lattice=latt, verbose=False)
        model.add_zeeman(b=sptk.Vec3(0.0, 0.0, b), site=0)
        model.simplify(verbose=False).finalize_parameters(verbose=False)
    return model


def xxz_chain(n=6):
    with suppress_stdout():
        latt = sptk.lattice(name="chain", basis_A=[[n]], verbose=False)
        model = sptk.model_spin(S=1.0, mode="dipole", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(1,)], sptk.Vec3(1.0, 1.0, 1.3))
        model.simplify(verbose=False).finalize_parameters(verbose=False)
    return model


def as_np(s):
    return np.array([[s[i][a] for a in range(3)] for i in range(len(s))])


def test_precession(chk):
    chk.section("single spin in a field: phase |b| t for any S, fourth-order convergence")
    t_end = 5.0
    final = {}
    for S in (1.0, 2.0):
        model = single_spin(b=1.0, S=S)
        for step in ("step_RK4_LL", "step_Adams_LL"):
            err = []
            for dt in (0.1, 0.05, 0.025):
                d = dyn(dt)
                s = sptk.Vec3List(1, sptk.Vec3(1.0, 0.0, 0.0))
                n = int(round(t_end / dt))
                with suppress_stdout():
                    for _ in range(n):
                        getattr(d, step)(model=model, s=s)
                if dt == 0.1:
                    chk.true(f"{step} S={S}: n_steps counts the steps", d.n_steps == n)
                err.append(np.linalg.norm(as_np(s)[0] - [np.cos(t_end), np.sin(t_end), 0.0]))
                if dt == 0.1:
                    final[(S, step)] = as_np(s)[0]
            # measured at S=1: RK4 4.2e-6 at dt=0.1, orders 4.0, 4.0; Adams orders 3.8, 3.9
            chk.true(f"{step} S={S}: s(t) = (cos t, sin t, 0) to 1e-4 ({err[0]:.1e})", err[0] < 1e-4)
            # at least fourth order, unless the finer error already sits at the roundoff floor
            ok = [e1 < 1e-12 or np.log2(e0 / e1) > 3.5 for e0, e1 in zip(err[:-1], err[1:])]
            chk.true(f"{step} S={S}: observed order >= 3.5 (errors {np.round(err, 12)})", all(ok))


    # the two integrators are distinct schemes: at dt = 0.1 their endpoints differ (errors 4.2e-6 vs 1.1e-5)
    chk.true("RK4 and Adams give different trajectories",
             np.linalg.norm(final[(1.0, "step_RK4_LL")] - final[(1.0, "step_Adams_LL")]) > 1e-6)
    # RK4 is the classical scheme: each step multiplies s_x + i s_y by R(z)/|R(z)|, R(z) = 1 + z + z^2/2 + z^3/6 +
    # z^4/24 with z = i|b|dt (|R(z)| < 1, and the spin stays unit length), so after 50 steps of 0.1 the phase is
    # 50 arg R(0.1i) (measured 5e-17 off); Adams misses it by 1.5e-5
    z = 0.1j
    Rz = 1 + z + z ** 2 / 2 + z ** 3 / 6 + z ** 4 / 24
    for S in (1.0, 2.0):
        for step in ("step_RK4_LL", "step_Adams_LL"):
            v = final[(S, step)]
            dphi = abs(np.angle((v[0] + 1j * v[1]) / Rz ** 50))
            if step == "step_RK4_LL":
                chk.true(f"RK4 S={S}: endpoint phase = 50 arg R(0.1i) ({dphi:.1e})", dphi < 1e-12)
            else:
                chk.true(f"Adams S={S}: endpoint phase is not RK4's ({dphi:.1e})", dphi > 1e-6)


def test_conservation(chk):
    chk.section("undamped LL on an XXZ chain: energy, |s_i| and total S^z are conserved")
    model = xxz_chain()
    for step in ("step_RK4_LL", "step_Adams_LL"):
        s = sptk.Vec3List(6, sptk.Vec3(0.0, 0.0, 1.0))
        sptk.set_dipole_random(seed=5, s=s)
        e0 = model.energy_dipole(s=s)
        v_start = as_np(s)
        mz0 = v_start[:, 2].sum()
        d = dyn(0.01)
        de = 0.0
        with suppress_stdout():
            for _ in range(500):
                getattr(d, step)(model=model, s=s)
                de = np.maximum(de, abs(model.energy_dipole(s=s) - e0))
        v = as_np(s)
        chk.true(f"{step}: the chain actually evolves", np.max(np.abs(v - v_start)) > 0.1)
        # measured: RK4 6.1e-10, Adams 2.2e-8
        chk.true(f"{step}: energy drift < 1e-6 over t=5 ({de:.1e})", de < 1e-6)
        chk.close(f"{step}: |s_i| = 1", np.linalg.norm(v, axis=1), np.ones(6), atol=1e-12)
        chk.close(f"{step}: total S^z conserved", v[:, 2].sum(), mz0, atol=1e-8)


def test_damped_relaxation(chk):
    chk.section("Heun stochastic LL at T=0: energy never rises, spin relaxes to -b")
    model = single_spin(b=1.0)
    s = sptk.Vec3List(1, sptk.Vec3(1.0, 0.0, 0.0))
    d = dyn(0.05)
    es = [model.energy_dipole(s=s)]
    for _ in range(400):
        d.step_Heun_SLL(model=model, s=s, alpha=0.2)
        es.append(model.energy_dipole(s=s))
    chk.true("energy is non-increasing", np.all(np.diff(es) <= 1e-12))
    chk.close(f"s -> (0, 0, -1) ({s[0][2]:.4f})", [s[0][0], s[0][1], s[0][2]], [0.0, 0.0, -1.0], atol=0.05)

    # the trajectory is the Landau-Lifshitz-Gilbert one: precession about +z at b/(1+a^2), and the angle psi from
    # -z obeys tan(psi/2) = tan(psi0/2) exp(-a b t/(1+a^2)); Heun is second order
    # (measured at t = 2: errors 8.1e-4, 2.0e-4)
    a, t = 0.2, 2.0
    r = 1.0 / (1.0 + a * a)
    psi, phi = 2.0 * np.arctan(np.exp(-a * r * t)), r * t
    exact = [np.sin(psi) * np.cos(phi), np.sin(psi) * np.sin(phi), -np.cos(psi)]
    err = []
    for dt in (0.05, 0.025):
        d = dyn(dt)
        s = sptk.Vec3List(1, sptk.Vec3(1.0, 0.0, 0.0))
        for _ in range(int(round(t / dt))):
            d.step_Heun_SLL(model=model, s=s, alpha=a)
        err.append(np.linalg.norm(as_np(s)[0] - exact))
    chk.true(f"Heun at T=0 follows the LLG solution to 2e-3 ({err[0]:.1e})", err[0] < 2e-3)
    chk.true(f"Heun at T=0: observed order > 1.8 (errors {err[0]:.1e}, {err[1]:.1e})", np.log2(err[0] / err[1]) > 1.8)


def langevin(x):
    return 1.0 / np.tanh(x) - 1.0 / x


def test_thermal_sampling(chk):
    chk.section("finite T: <s_z> of a single spin follows the Langevin function")
    exact = -langevin(1.0)  # x = S b / T = 1
    # tol is ~4 standard errors of the seed mean; T off by 2x gives -0.16 or -0.54. Measured (1.7.0): gBAOAB seed SD
    # ~0.009 (3 seeds); Heun seed SD 0.022 (S=1) and 0.035 (S=2), matching the blocked per-run errors 0.02 and 0.028,
    # so Heun takes 8 seeds (standard error of the mean <= 0.0125)
    cases = (("step_gBAOAB_Langevin", dict(gamma=1.0), 0.1, 40000, 0.025, (7, 8, 9)),
             ("step_Heun_SLL", dict(alpha=0.5), 0.05, 60000, 0.05, tuple(range(1, 9))))
    for S, b in ((1.0, 0.5), (2.0, 0.25)):   # T = 0.5, so x = S b / T = 1
        model = single_spin(b=b, S=S)
        for step, kw, dt, n, tol, seeds in cases:
            means = []
            for seed in seeds:
                d = dyn(dt, T=0.5, seed=seed)
                s = sptk.Vec3List(1, sptk.Vec3(0.0, 0.0, 1.0))
                f = getattr(d, step)
                for _ in range(2000):
                    f(model=model, s=s, **kw)
                acc = np.empty(n)
                for i in range(n):
                    f(model=model, s=s, **kw)
                    acc[i] = s[0][2]
                means.append(acc.mean())
            m = float(np.mean(means))
            chk.true(f"{step} S={S}: <s_z> = {m:.3f} (seeds {np.round(means, 3)}) vs {exact:.3f}",
                     abs(m - exact) < tol)


def test_validation(chk):
    chk.section("argument validation")
    model = single_spin()
    for dt in (0.0, -0.1, float("inf")):
        chk.raises(f"dt={dt} is refused", ValueError, lambda dt=dt: dyn(dt))
    chk.raises("seeds_local must have one seed per thread", ValueError,
               lambda: sptk.dynamics(seed_global=1, seeds_local=list(range(NT + 1)), Ti=0.0,
                                     dt=0.1, dump_dir=DUMP))
    s = sptk.Vec3List(1, sptk.Vec3(0.0, 0.0, 2.0))
    chk.raises("a non-unit spin is refused", ValueError, lambda: dyn(0.01).step_RK4_LL(model=model, s=s))
    u = sptk.Vec3List(1, sptk.Vec3(0.0, 0.0, 1.0))
    chk.raises("negative alpha is refused", ValueError,
               lambda: dyn(0.01).step_Heun_SLL(model=model, s=u, alpha=-0.1))
    chk.raises("negative gamma is refused", ValueError,
               lambda: dyn(0.01).step_gBAOAB_Langevin(model=model, s=u, gamma=-1.0))


def main():
    chk = Checker("dynamics")
    for fn in (test_precession, test_conservation, test_damped_relaxation, test_thermal_sampling,
               test_validation):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
