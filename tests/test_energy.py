"""model_spin classical energy gradients (dipole & SU(N)) via finite differences.

The library reports the exact gradient of the classical energy density :math:`e=E/L`, with the
energy evaluated as written -- the input is NOT renormalized -- so a central finite difference of
``energy_dipole`` / ``energy_SUN`` in the raw (Cartesian / complex) components must reproduce the
returned gradient to O(h^2).  In SU(N) mode the gradient uses the Wirtinger convention

    grad_i^k = de/d(Re Z_i^k) + i de/d(Im Z_i^k) = 2 de/d(conj Z_i^k),

so it is checked against (finite-diff along Re) + i (finite-diff along Im).  Also covers the new
optional-gradient default (calling with no ``grad`` returns the energy alone) and the
``release_free_memory()`` heap-return utility.
"""
import math
import sys

import spintoolkit_py as sptk

from _sptk_test_utils import Checker, add_xyz_shell, suppress_stdout

H = 1e-6  # central-difference step


def _worse(max_err, err):
    """Running max that PROPAGATES NaN (plain max() would keep the finite arg and hide a NaN
    gradient/energy from a broken image, making the check falsely pass)."""
    return err if (math.isnan(err) or err > max_err) else max_err


def _copy_vec3list(s, L):
    out = sptk.Vec3List(L, sptk.Vec3(0.0, 0.0, 0.0))
    for j in range(L):
        out[j] = sptk.Vec3(s[j][0], s[j][1], s[j][2])
    return out


def test_grad_dipole(chk):
    chk.section("energy_dipole: analytic gradient vs central finite difference")
    with suppress_stdout():
        latt = sptk.lattice(name="triangular", l=[3, 3], verbose=False)
        model = sptk.model_spin(S=1.0, mode="dipole", lattice=latt, verbose=False)
        # anisotropic (XXZ) nearest + next bonds so the gradient has structure in all 3 components
        add_xyz_shell(model, latt, [(1, 0), (0, 1), (1, 1)], sptk.Vec3(1.0, 1.0, 0.8))
        model.simplify(verbose=False).build_mc_list(verbose=False)
    L = latt.total_sites()
    s = sptk.Vec3List(L, sptk.Vec3(0.0, 0.0, 1.0))
    sptk.set_dipole_random(seed=3, s=s)

    # optional-grad default: calling without grad returns the same energy
    grad = sptk.Vec3List(L, sptk.Vec3(0.0, 0.0, 0.0))
    e = model.energy_dipole(s=s, grad=grad)
    e_nograd = model.energy_dipole(s=s)
    chk.close("energy same with/without grad argument", e, e_nograd, atol=1e-12)

    def energy_at(i, c, dv):
        s2 = _copy_vec3list(s, L)
        comp = [s2[i][0], s2[i][1], s2[i][2]]
        comp[c] += dv
        s2[i] = sptk.Vec3(*comp)
        return model.energy_dipole(s=s2)

    max_err = 0.0
    for (i, c) in [(0, 0), (0, 1), (0, 2), (L // 2, 1), (L - 1, 2)]:
        g_fd = (energy_at(i, c, H) - energy_at(i, c, -H)) / (2 * H)
        max_err = _worse(max_err, abs(grad[i][c] - g_fd))
    chk.close("dipole grad matches finite difference (max err)", max_err, 0.0, atol=1e-7)


def test_grad_SUN(chk):
    chk.section("energy_SUN: analytic gradient (Wirtinger) vs central finite difference")
    N = 3  # 2S+1 for S=1
    with suppress_stdout():
        latt = sptk.lattice(name="triangular", l=[2, 2], verbose=False)
        model = sptk.model_spin(S=1.0, mode="SU(N)", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(1, 0), (0, 1), (1, 1)], sptk.Vec3(1.0, 1.0, 0.8))
        # biquadratic term -> genuinely SU(N) (multipolar) energy landscape
        for site_i in range(latt.total_sites()):
            coor_i, _ = latt.site2coor(site=site_i)
            _, rti = latt.r2superlattice(coor=coor_i)
            for off in [(1, 0), (0, 1), (1, 1)]:
                coor_j = [coor_i[d] + off[d] for d in range(2)]
                _, rtj = latt.r2superlattice(coor=coor_j)
                site_j = latt.coor2site(coor=coor_j, sub=0)
                model.add_biquadratic(K=0.3, site_i=site_i, site_j=site_j, rtilde_i=rti, rtilde_j=rtj)
        model.simplify(verbose=False).build_mc_list(verbose=False)
    L = latt.total_sites()

    Z = sptk.VecZList()
    Z.resize(L)
    sptk.set_SUN_random(seed=1, Z=Z, N=N)
    Zpy = [list(Z[i]) for i in range(L)]  # python-list snapshot for perturbation

    grad = sptk.VecZList()
    grad.resize(L)
    for i in range(L):
        grad[i] = [0j] * N
    e = model.energy_SUN(Z=Z, grad=grad)
    e_nograd = model.energy_SUN(Z=Z)
    chk.close("energy same with/without grad argument", e, e_nograd, atol=1e-12)

    def energy_at(Zp):
        ZZ = sptk.VecZList()
        ZZ.resize(L)
        for i in range(L):
            ZZ[i] = list(Zp[i])
        return model.energy_SUN(Z=ZZ)

    max_err = 0.0
    for (i, k) in [(0, 0), (0, 2), (L // 2, 1), (L - 1, 0)]:
        Zp = [list(r) for r in Zpy]
        Zp[i][k] = Zpy[i][k] + H
        e_plus_re = energy_at(Zp)
        Zp[i][k] = Zpy[i][k] - H
        e_minus_re = energy_at(Zp)
        d_re = (e_plus_re - e_minus_re) / (2 * H)
        Zp[i][k] = Zpy[i][k] + 1j * H
        e_plus_im = energy_at(Zp)
        Zp[i][k] = Zpy[i][k] - 1j * H
        e_minus_im = energy_at(Zp)
        d_im = (e_plus_im - e_minus_im) / (2 * H)
        expect = d_re + 1j * d_im
        max_err = _worse(max_err, abs(grad[i][k] - expect))
    chk.close("SU(N) grad matches finite difference (max err)", max_err, 0.0, atol=1e-6)


def test_release_free_memory(chk):
    chk.section("release_free_memory(): heap-return utility runs and returns a bool")
    r = sptk.release_free_memory()
    chk.true("release_free_memory() returns a bool", isinstance(r, bool))


def main():
    chk = Checker("energy")
    for fn in (test_grad_dipole, test_grad_SUN, test_release_free_memory):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
