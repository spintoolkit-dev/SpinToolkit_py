"""model_spin classical energy gradients (dipole & SU(N)) via finite differences on the sphere.

The inputs must stay normalized, so each check moves one site along a normalized path
x(h) = (x + h t)/|x + h t| with t tangent to x, and compares the central difference of the energy
density with the directional derivative of the returned gradient: g.t (dipole) and Re(g^H t)
(SU(N), where g^k = de/d(Re Z^k) + i de/d(Im Z^k)). Also covers the optional-gradient default.
"""
import math
import sys

import numpy as np
import spintoolkit as sptk

from _sptk_test_utils import Checker, add_xyz_shell, suppress_stdout

H = 1e-5  # central-difference step along the normalized path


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
        latt = sptk.lattice(name="triangular", basis_A=[[3, 0], [0, 3]], verbose=False)
        model = sptk.model_spin(S=1.0, mode="dipole", lattice=latt, verbose=False)
        # nearest-neighbor XXZ, so the gradient has structure in all 3 components
        add_xyz_shell(model, latt, [(1, 0), (0, 1), (1, 1)], sptk.Vec3(1.0, 1.0, 0.8))
        model.simplify(verbose=False).finalize_parameters(verbose=False)
    L = latt.total_sites()
    s = sptk.Vec3List(L, sptk.Vec3(0.0, 0.0, 1.0))
    sptk.set_dipole_random(seed=3, s=s)

    # optional-grad default: calling without grad returns the same energy
    grad = sptk.Vec3List(L, sptk.Vec3(0.0, 0.0, 0.0))
    e = model.energy_dipole(s=s, grad=grad)
    e_nograd = model.energy_dipole(s=s)
    chk.close("energy same with/without grad argument", e, e_nograd, atol=1e-12)
    # the buffer is overwritten, not accumulated into
    dirty = sptk.Vec3List(L, sptk.Vec3(7.0, -3.0, 5.0))
    model.energy_dipole(s=s, grad=dirty)
    chk.close("a prefilled grad buffer is overwritten", [list(dirty[i]) for i in range(L)],
              [list(grad[i]) for i in range(L)], atol=1e-14)

    rng = np.random.default_rng(7)

    def tangent(v):
        t = rng.normal(size=3)
        t -= t.dot(v) * v
        return t / np.linalg.norm(t)

    def energy_at(i, v):
        s2 = _copy_vec3list(s, L)
        s2[i] = sptk.Vec3(*(v / np.linalg.norm(v)))
        return model.energy_dipole(s=s2)

    max_err = 0.0
    for i in (0, L // 2, L - 1):
        v = np.array([s[i][0], s[i][1], s[i][2]])
        g = np.array([grad[i][0], grad[i][1], grad[i][2]])
        for _ in range(2):
            t = tangent(v)
            d_fd = (energy_at(i, v + H * t) - energy_at(i, v - H * t)) / (2 * H)
            max_err = _worse(max_err, abs(g.dot(t) - d_fd))
    chk.close("dipole grad matches finite difference along the sphere (max err)", max_err, 0.0, atol=1e-8)
    # the full (not tangent-projected) gradient: e is bilinear, so sum_i s_i . g_i = 2e
    chk.close("full gradient: sum_i s_i . g_i = 2e", sum(s[i][a] * grad[i][a] for i in range(L) for a in range(3)),
              2 * e, atol=1e-12)


def test_grad_SUN(chk):
    chk.section("energy_SUN: analytic gradient (Wirtinger) vs central finite difference")
    N = 3  # 2S+1 for S=1
    with suppress_stdout():
        latt = sptk.lattice(name="triangular", basis_A=[[2, 0], [0, 2]], verbose=False)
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
        model.simplify(verbose=False).finalize_parameters(verbose=False)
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
    dirty = sptk.VecZList()
    dirty.resize(L)
    for i in range(L):
        dirty[i] = [3 - 2j] * N
    model.energy_SUN(Z=Z, grad=dirty)
    chk.close("a prefilled SU(N) grad buffer is overwritten", [dirty[i] for i in range(L)],
              [grad[i] for i in range(L)], atol=1e-14)

    rng = np.random.default_rng(11)

    def energy_at(i, z):
        ZZ = sptk.VecZList()
        ZZ.resize(L)
        for j in range(L):
            ZZ[j] = Zpy[j]
        ZZ[i] = list(z / np.linalg.norm(z))
        return model.energy_SUN(Z=ZZ)

    max_err = 0.0
    for i in (0, L // 2, L - 1):
        z = np.array(Zpy[i])
        g = np.array(grad[i])
        t = rng.normal(size=N) + 1j * rng.normal(size=N)
        t -= np.vdot(z, t) * z  # tangent: z^H t = 0 (also removes the gauge direction i z)
        t /= np.linalg.norm(t)
        for tt in (t, 1j * t):
            d_fd = (energy_at(i, z + H * tt) - energy_at(i, z - H * tt)) / (2 * H)
            max_err = _worse(max_err, abs(np.real(np.vdot(g, tt)) - d_fd))
    chk.close("SU(N) grad matches finite difference along the sphere (max err)", max_err, 0.0, atol=1e-8)
    # e is invariant under Z_i -> exp(i phi) Z_i, so the gradient has no component along the gauge direction i Z_i
    chk.close("phase invariance: Im(Z_i^H g_i) = 0 at every site",
              [np.vdot(np.array(Zpy[i]), np.array(grad[i])).imag for i in range(L)], np.zeros(L), atol=1e-12)

    with suppress_stdout():
        mb = sptk.model_spin(S=1.0, mode="SU(N)", lattice=latt, verbose=False)
        add_xyz_shell(mb, latt, [(1, 0), (0, 1), (1, 1)], sptk.Vec3(1.0, 1.0, 0.8))
        mb.simplify(verbose=False).finalize_parameters(verbose=False)

    def mb_energy(z):
        return mb.energy_SUN(Z=z)

    # the biquadratic bonds reach the energy: on the fully polarized spin-1 state each bond has
    # S_i.S_j = 1, so K (S_i.S_j)^2 adds K per bond, 3K = 0.9 per site on the triangular lattice
    pol = sptk.VecZList()
    pol.resize(L)
    for i in range(L):
        pol[i] = [1 + 0j, 0j, 0j]
    chk.close("biquadratic: e(K=0.3) - e(K=0) = 3K on the polarized state",
              model.energy_SUN(Z=pol) - mb_energy(pol), 0.9, atol=1e-12)
    # each bond reads both of its sites: flipping site 0 to m = -1 makes its six bonds K <(S_i.S_j)^2> = 2K (the
    # product-state value for m = +1, -1), the other six stay K, so e(K) - e(0) = (6 x 2K + 6 x K)/4 = 4.5K
    flip = sptk.VecZList()
    flip.resize(L)
    for i in range(L):
        flip[i] = [0j, 0j, 1 + 0j] if i == 0 else [1 + 0j, 0j, 0j]
    chk.close("biquadratic: e(K=0.3) - e(K=0) = 4.5K with site 0 flipped", model.energy_SUN(Z=flip) - mb_energy(flip),
              1.35, atol=1e-12)

    # the full (not tangent-projected) gradient: a bilinear-only SU(N) energy is a sum of products of two
    # site quadratic forms, homogeneous of degree 4 in (Z, Z*), so sum_i Re(Z_i^H g_i) = 4e
    gb = sptk.VecZList()
    gb.resize(L)
    for i in range(L):
        gb[i] = [0j] * N
    eb = mb.energy_SUN(Z=Z, grad=gb)
    radial = sum(np.real(np.vdot(np.array(Zpy[i]), np.array(gb[i]))) for i in range(L))
    chk.close("full SU(N) gradient: sum_i Re(Z_i^H g_i) = 4e (bilinear only)", radial, 4 * eb, atol=1e-12)

    # with the biquadratic term, g_i = (2/L) H_i^eff Z_i (stub) fixes the radial part only up to a constant shift of
    # H^eff, so sum_i Re(Z_i^H g_i) - 4e must be one number for every state (measured -4.8: the constant
    # K S^2(S+1)^2/3 per bond stays out of H^eff); a biquadratic gradient projected onto the tangent plane would
    # make it -4 e_biquad, which differs between these states by 0.04 to 1.3
    def radial_offset(zz):
        gg = sptk.VecZList()
        gg.resize(L)
        for i in range(L):
            gg[i] = [0j] * N
        ee = model.energy_SUN(Z=zz, grad=gg)
        return sum(np.real(np.vdot(np.array(zz[i]), np.array(gg[i]))) for i in range(L)) - 4 * ee

    offsets = [radial_offset(pol)]
    for seed in (1, 2, 3):
        zs = sptk.VecZList()
        zs.resize(L)
        sptk.set_SUN_random(seed=seed, Z=zs, N=N)
        offsets.append(radial_offset(zs))
    chk.close(f"full SU(N) gradient with K: sum_i Re(Z_i^H g_i) - 4e is state-independent ({offsets[0]:.6f})",
              offsets, [offsets[0]] * 4, atol=1e-12)


def main():
    chk = Checker("energy")
    for fn in (test_grad_dipole, test_grad_SUN):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
