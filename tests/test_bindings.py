"""The Python-facing binding contract: named result types, argument validation, call style.

These are the properties a consumer's code depends on that are invisible to a physics check --
a rebuilt image can keep every number right and still break every caller by loosening the
keyword-only rule, silently accepting a mistyped ``orders`` entry, or handing back a plain tuple
where a named result is expected.  What is pinned here:

  * ``__version__`` -- present, and agreeing with the banner ``print_system_info()`` prints.
  * ``DSSFResult`` / ``DOSResult`` / ``SSSFResult`` -- the documented field names, the documented
    positional unpacking order, and that a pickle round-trip restores every field.
  * ``orders={n: ...}`` -- the accepted keys and value types, the minimum integration budget, that
    an empty dict (or ``{1: False}``) means the dispersion alone, and that a continuum needs a width.
  * ``DOS_*(n=, maxeval=)`` -- one continuum (2 or 3) per call, the same minimum budget.
  * ``eta`` / ``sigma`` -- at most one, positive and finite; omitting both gives ``DSSF_*`` the
    dispersion alone (not a silent zero-width kernel) and ``SSSF`` the discrete transform.
  * keyword-only arguments, and integer arguments that refuse a float.
  * ``Vec3List[i]`` is a live view while ``VecZList[i]`` is a copy; ``simplify()`` and
    ``finalize_parameters()`` return the model itself, and a finalized model refuses further edits.

"""
import math
import pickle
import sys

import numpy as np

import spintoolkit as sptk

from _sptk_test_utils import Checker, add_xyz_shell, diag_basis_A, stdout_of, suppress_stdout

SIGMA = 0.05

# documented positional unpacking order of each result type
DSSF_FIELDS = ["disp", "Sxx", "Syy", "Szz", "SxyPyx_R", "SyzPzy_R", "SzxPxz_R",
               "SxyMyx_I", "SyzMzy_I", "SzxMxz_I"]
SSSF_FIELDS = DSSF_FIELDS[1:]
DOS_FIELDS = ["dos", "omega_min", "omega_max"]


def build_fm(l=(1, 1)):
    """Nearest-neighbor ferromagnetic square lattice (S=1/2, J=-1) + its LSW frames."""
    with suppress_stdout():
        latt = sptk.lattice(name="square", basis_A=diag_basis_A(l), verbose=False)
        model = sptk.model_spin(S=0.5, mode="dipole", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(1, 0), (0, 1)], sptk.Vec3(-1.0, -1.0, -1.0))
        model.simplify(verbose=False).finalize_parameters(verbose=False)
        # spins along z explicitly: the isotropic optimum may point anywhere, and the checks below
        # read transverse (Sxx) weight
        s_min = sptk.Vec3List(latt.total_sites(), sptk.Vec3(0.0, 0.0, 1.0))
        R = model.init_LSW(s_min=s_min)
    return latt, model, R, s_min


def build_fm_SUN():
    """The same ferromagnet in SU(N) mode, for the DSSF_GLSW half of the argument checks."""
    with suppress_stdout():
        latt = sptk.lattice(name="square", basis_A=[[1, 0], [0, 1]], verbose=False)
        model = sptk.model_spin(S=0.5, mode="SU(N)", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(1, 0), (0, 1)], sptk.Vec3(-1.0, -1.0, -1.0))
        model.simplify(verbose=False).finalize_parameters(verbose=False)
        Z_min, _ = model.optimize_spins_SUN(total_seeds=4)
        model.init_GLSW(Z_min=Z_min)
    return latt, model


def build_120():
    """Triangular 120-degree AFM on its minimal magnetic cell.

    Used for the field<->position check because this non-collinear state makes all ten DSSF
    components numerically different -- on a collinear ferromagnet Sxx == Syy and several
    off-diagonals vanish, so a binding that swapped two of them would still pass.
    """
    with suppress_stdout():
        latt = sptk.lattice(filename="triangular_K.toml", verbose=False)
        model = sptk.model_spin(S=0.5, mode="dipole", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(1, 0), (0, 1), (1, 1)], sptk.Vec3(1.0, 1.0, 1.0))
        model.simplify(verbose=False).finalize_parameters(verbose=False)
        # an explicit 120-degree state (sites 0, 1, 2 at phases 0, 120, 240 deg for K) in a generic
        # orientation, so no symmetry makes two components coincide
        rot = sptk.Mat3_rotation(omega=sptk.Vec3(1.0, 2.0, 3.0), theta=0.7)
        s_min = sptk.Vec3List(3, sptk.Vec3(0.0, 0.0, 1.0))
        for i in range(3):
            c, sn = np.cos(2 * np.pi * i / 3), np.sin(2 * np.pi * i / 3)
            s_min[i] = rot * sptk.Vec3(c, sn, 0.0)
        R = model.init_LSW(s_min=s_min)
    return latt, model, R, s_min


def as_list(x):
    """Field values are either a sequence of floats or a bare float."""
    return list(x) if hasattr(x, "__len__") else [x]


def n_duplicate_pairs(res, fields):
    """How many pairs of the named fields hold the same value (see build_120)."""
    vals = [as_list(getattr(res, n)) for n in fields]
    return sum(vals[i] == vals[j]
               for i in range(len(vals)) for j in range(i + 1, len(vals)))


def _pickle_intact(res, fields):
    rt = pickle.loads(pickle.dumps(res))
    return type(rt) is type(res) and rt == res and all(
        as_list(getattr(rt, n)) == as_list(getattr(res, n)) for n in fields)


def _with_one_ulp(res, i=None, j=0):
    """A copy of res, rebuilt through its pickle state, with field i (element j of a list; none if i is None) moved
    by one representable step."""
    state = list(res.__getstate__())
    if i is not None:
        v = state[i]
        if isinstance(v, list):
            state[i] = list(v[:j]) + [math.nextafter(v[j], math.inf)] + list(v[j + 1:])
        else:
            state[i] = math.nextafter(v, math.inf)
    r = type(res).__new__(type(res))
    r.__setstate__(tuple(state))
    return r


def test_version(chk):
    chk.section("__version__: present, and the banner agrees with it")
    ver = getattr(sptk, "__version__", None)
    # the documented detection idiom is getattr(sptk, "__version__", None) -- its ABSENCE means
    # 1.6.2 or older, so a consumer can branch on it against every release.
    chk.true("__version__ exists and is a non-empty string",
             isinstance(ver, str) and len(ver) > 0)
    chk.true("__version__ starts with a release number",
             isinstance(ver, str) and ver[:1].isdigit())
    _, banner = stdout_of(sptk.print_system_info)
    lines = [ln for ln in banner.splitlines() if ln.startswith("SpinToolkit version:")]
    chk.true("print_system_info() reports a version line", len(lines) == 1)
    chk.truef("the banner version matches __version__",
              lambda: lines[0].split(":", 1)[1].strip() == ver)


def test_result_types(chk):
    chk.section("DSSFResult / DOSResult / SSSFResult: named fields, unpacking order, pickling")
    latt3, model3, R3, s3 = build_120()
    chk.close("the explicit 120-degree state is the ground state (E/L = -0.375)",
              model3.energy_dipole(s=s3), -0.375, atol=1e-12)
    omega = [0.0, 0.4, 0.8, 1.2, 1.6]
    k = [0.2, 0.13]   # generic, no residual symmetry between the components

    dssf = sptk.DSSF_LSW(model=model3, R=R3, T=0.0, k=k, omega_list=omega,
                         orders={1: True}, sigma=SIGMA)
    latt, model, R, _ = build_fm()
    dos = sptk.DOS_LSW(model=model, R=R, k=k, omega_list=omega, n=2, maxeval=10000, sigma=SIGMA)
    # a random (not optimized) configuration: no symmetry left to make two components coincide
    with suppress_stdout():
        latt_r = sptk.lattice(name="square", basis_A=[[3, 0], [0, 3]], verbose=False)
        model_r = sptk.model_spin(S=0.5, mode="dipole", lattice=latt_r, verbose=False)
    s_rand = sptk.Vec3List(latt_r.total_sites(), sptk.Vec3(0.0, 0.0, 1.0))
    sptk.set_dipole_random(seed=7, s=s_rand)
    # unbroadened (the documented discrete transform) at generic k: the broadened SSSF's range in k is undocumented
    sssf = sptk.SSSF(model=model_r, s=s_rand, k=k)

    for res, fields, kind in ((dssf, DSSF_FIELDS, "DSSFResult"),
                              (dos, DOS_FIELDS, "DOSResult"),
                              (sssf, SSSF_FIELDS, "SSSFResult")):
        chk.true(f"{kind} is sptk.{kind}", type(res) is getattr(sptk, kind, None))
        chk.true(f"{kind} unpacks into {len(fields)} items", len(res) == len(fields))
        # every documented name must exist AND sit at its documented position: a reordered
        # binding would still unpack, just silently mislabel the components. The check only
        # bites while no two fields hold the same value, so pin that too.
        chk.true(f"{kind} fields are pairwise distinct (so the position check discriminates)",
                 n_duplicate_pairs(res, fields) == 0)
        for idx, name in enumerate(fields):
            chk.truef(f"{kind}[{idx}] is .{name}",
                      lambda r=res, i=idx, n=name: as_list(r[i]) == as_list(getattr(r, n)))
        types = {"DSSFResult": [list] * 10, "DOSResult": [list, float, float], "SSSFResult": [float] * 9}[kind]
        chk.true(f"{kind} fields have the documented types (list or float)",
                 all(type(getattr(res, n)) is t and type(res[i]) is t for i, (n, t) in enumerate(zip(fields, types))))
        chk.truef(f"{kind} unpacks positionally in the documented order",
                  lambda r=res, f=fields: [as_list(v) for v in [*r]] == [as_list(getattr(r, n)) for n in f])
        chk.true(f"{kind} repr is its own (names the class, not the default object repr)",
                 type(res).__name__ in repr(res) and repr(res) != object.__repr__(res))

    chk.true("DSSF disp has one entry per band", len(dssf.disp) == latt3.total_sites())
    chk.true("DSSF: each of the nine components has one entry per omega",
             all(len(getattr(dssf, f)) == len(omega) for f in DSSF_FIELDS[1:]))
    chk.true("DOS dos has one entry per omega", len(dos.dos) == len(omega))
    chk.true("DOS band edges ordered", dos.omega_min < dos.omega_max)

    # field identity on a known case: the +z ferromagnet precesses one way, so S^xy - S^yx = 2i Sxx
    # (SxyMyx_I = 2 Sxx) while the other antisymmetric and all symmetric cross terms vanish
    fm = sptk.DSSF_LSW(model=model, R=R, T=0.0, k=[0.25, 0.25], omega_list=[1.9, 2.0, 2.1], orders={1: True},
                       sigma=SIGMA)
    chk.close("FM: SxyMyx_I = 2 Sxx", fm.SxyMyx_I, 2.0 * np.asarray(fm.Sxx), atol=1e-12)
    chk.close("FM: SyzMzy_I, SzxMxz_I and the symmetric cross terms vanish",
              [fm.SyzMzy_I, fm.SzxMxz_I, fm.SxyPyx_R, fm.SyzPzy_R, fm.SzxPxz_R], np.zeros((5, 3)), atol=1e-12)
    chk.true("FM carries weight", max(fm.Sxx) > 1.0)
    other = sptk.DSSF_LSW(model=model3, R=R3, T=0.0, k=[0.21, 0.13], omega_list=omega, orders={1: True},
                          sigma=SIGMA)
    chk.true("DSSFResult: results with different values compare unequal", (other != dssf) and not (other == dssf))
    # same k (so the same band edges), different width: only the dos payload differs
    dos_b = sptk.DOS_LSW(model=model, R=R, k=k, omega_list=omega, n=2, maxeval=10000, sigma=2 * SIGMA)
    chk.true("DOS pair: equal edges, different dos (the payload alone must decide)",
             (dos_b.omega_min, dos_b.omega_max) == (dos.omega_min, dos.omega_max) and dos_b.dos != dos.dos)
    sssf_b = sptk.SSSF(model=model_r, s=s_rand, k=[0.6, 0.1])
    for a, b, kind in ((dos, dos_b, "DOSResult"), (sssf, sssf_b, "SSSFResult")):
        chk.true(f"{kind}: results with different values compare unequal", (a != b) and not (a == b))
    # equality is exact and covers every field: one ulp in a single field already breaks it
    for res, fields, kind in ((dssf, DSSF_FIELDS, "DSSFResult"), (dos, DOS_FIELDS, "DOSResult"),
                              (sssf, SSSF_FIELDS, "SSSFResult")):
        chk.true(f"{kind} state has one entry per field", len(res.__getstate__()) == len(fields))
        chk.truef(f"{kind} rebuilt from its own state compares equal", lambda r=res: _with_one_ulp(r) == r)
        for i, name in enumerate(fields):
            v = res.__getstate__()[i]
            n = len(v) if isinstance(v, list) else 1
            where = f", at each of its {n} entries in turn" if isinstance(v, list) else ""
            chk.truef(f"{kind}: only .{name} differs by one ulp{where} -> unequal",
                      lambda r=res, i=i, n=n: all((_with_one_ulp(r, i, j) != r) and not (_with_one_ulp(r, i, j) == r)
                                                  for j in range(n)))
    # pickling: the round-trip must restore an equal object, field by field
    for res, fields, kind in ((dssf, DSSF_FIELDS, "DSSFResult"),
                              (dos, DOS_FIELDS, "DOSResult"),
                              (sssf, SSSF_FIELDS, "SSSFResult")):
        chk.truef(f"{kind} survives a pickle round-trip with every field intact",
                  lambda r=res, f=fields: _pickle_intact(r, f))


def test_broadening_arguments(chk):
    chk.section("eta / sigma: at most one, strictly positive, both omitted = dispersion only")
    latt, model, R, s_min = build_fm()
    # the band sits at w0 = 2: bins at +-sigma and +-4 sigma resolve the kernel shape, 0, 1, 3 its tails
    omega = [0.0, 1.0, 2.0 - 4 * SIGMA, 2.0 - SIGMA, 2.0, 2.0 + SIGMA, 2.0 + 4 * SIGMA, 3.0]

    def dssf(**kw):
        return sptk.DSSF_LSW(model=model, R=R, T=0.0, k=[0.25, 0.25], omega_list=omega,
                             orders={1: True}, **kw)

    chk.truef("a single positive width is accepted (control)",
              lambda: len(dssf(sigma=SIGMA).Sxx) == len(omega))
    chk.raises("eta and sigma together are refused", TypeError,
               lambda: dssf(eta=SIGMA, sigma=SIGMA))
    chk.raises("sigma=0 is refused", ValueError, lambda: dssf(sigma=0.0))
    chk.raises("a non-finite sigma is refused", ValueError, lambda: dssf(sigma=float("inf")))
    chk.truef("the documented minimum sigma = 1e-16 is accepted",
              lambda: len(dssf(sigma=1e-16).Sxx) == len(omega))
    chk.raises("a sigma below 1e-16 is refused, not read as no broadening", ValueError,
               lambda: dssf(sigma=1e-17))
    chk.raises("sigma<0 is refused", ValueError, lambda: dssf(sigma=-SIGMA))
    chk.raises("eta=0 is refused", ValueError, lambda: dssf(eta=0.0))
    chk.raises("eta<0 is refused", ValueError, lambda: dssf(eta=-SIGMA))

    bare = dssf()
    # square FM, S=1/2, J=-1: omega(k) = 4|J|S(1 - gamma), gamma(1/4, 1/4) = 0 -> 2
    chk.close("no broadening: dispersion still returned (analytic [2.0])", bare.disp, [2.0], atol=1e-9)
    chk.true("no broadening: all nine components left empty", all(len(getattr(bare, f)) == 0 for f in DSSF_FIELDS[1:]))

    gau, lor = dssf(sigma=SIGMA), dssf(eta=SIGMA)
    # one band at w0 = 2 (on the grid): sigma must give the Gaussian, eta the Lorentzian, same weight
    chk.close("both broadened dispersions are the analytic [2.0]", [list(gau.disp), list(lor.disp)], [[2.0], [2.0]],
              atol=1e-9)
    x = np.array(omega) - 2.0
    kg = np.exp(-x ** 2 / (2 * SIGMA ** 2)) / (np.sqrt(2 * np.pi) * SIGMA)
    kl = (SIGMA / np.pi) / (x ** 2 + SIGMA ** 2)
    W = 0.25   # spins along z: the one-magnon S^xx line carries S/2
    chk.close("eta gives the Lorentzian (eta/pi)/(x^2 + eta^2)", lor.Sxx, W * kl, rtol=1e-9, atol=0)
    chk.close("sigma gives the Gaussian of the same weight", gau.Sxx, W * kg, rtol=1e-9, atol=1e-12)
    chk.true("Gaussian broadening fills the structure factor", len(gau.Sxx) == len(omega))
    chk.true("Lorentzian broadening fills the structure factor", len(lor.Sxx) == len(omega))
    chk.true("both dispersions identical (broadening touches only the weight)",
             list(gau.disp) == list(lor.disp))
    # same width, different kernel -> same peak position, different profile. If eta and sigma
    # were wired to the same kernel these two would coincide.
    chk.true("Gaussian and Lorentzian peak at the same omega",
             gau.Sxx.index(max(gau.Sxx)) == lor.Sxx.index(max(lor.Sxx)))
    chk.true("Gaussian and Lorentzian profiles differ",
             any(abs(a - b) > 1e-12 for a, b in zip(gau.Sxx, lor.Sxx)))
    chk.true("all broadened weights finite and non-negative",
             all(math.isfinite(v) and v >= 0.0 for v in list(gau.Sxx) + list(lor.Sxx)))
    # DSSF_GLSW takes the same pair; on the SU(N) copy the moment points anywhere, so its one line is read in the trace,
    # which carries 2 W = S whatever the direction
    _, model_sun = build_fm_SUN()

    def glsw_trace(**kw):
        r = sptk.DSSF_GLSW(model=model_sun, T=0.0, k=[0.25, 0.25], omega_list=omega, orders={1: True}, **kw)
        return np.asarray(r.Sxx) + np.asarray(r.Syy) + np.asarray(r.Szz)

    chk.close("DSSF_GLSW: eta gives the Lorentzian (trace)", glsw_trace(eta=SIGMA), 2 * W * kl, rtol=1e-9, atol=0)
    chk.close("DSSF_GLSW: sigma gives the Gaussian of the same weight (trace)", glsw_trace(sigma=SIGMA), 2 * W * kg,
              rtol=1e-9, atol=1e-12)

    # SSSF takes the same pair, with "omit both" meaning the discrete Fourier transform
    chk.raises("SSSF refuses eta and sigma together", TypeError,
               lambda: sptk.SSSF(model=model, s=s_min, k=[0.0, 0.0], eta=SIGMA, sigma=SIGMA))
    # without a width: the discrete transform; on the 2x2 cell Szz = L S^2 = 1 at the ordering vector and 0 at the other
    # of Gamma and M
    with suppress_stdout():
        sq = sptk.lattice(name="square", basis_A=[[2, 0], [0, 2]], verbose=False)
        msq = sptk.model_spin(S=0.5, mode="dipole", lattice=sq, verbose=False)
        msq.simplify(verbose=False).finalize_parameters(verbose=False)
    up = sptk.Vec3List(4, sptk.Vec3(0.0, 0.0, 1.0))
    neel = sptk.Vec3List(4, sptk.Vec3(0.0, 0.0, 1.0))
    for i in range(4):
        c, _ = sq.site2coor(site=i)
        neel[i] = sptk.Vec3(0.0, 0.0, 1.0 if (c[0] + c[1]) % 2 == 0 else -1.0)
    szz = [sptk.SSSF(model=msq, s=st, k=k).Szz for st in (up, neel) for k in ([0.0, 0.0], [0.5, 0.5])]
    chk.close("SSSF without a width: FM (1, 0) and Neel (0, 1) at (Gamma, M)", szz, [1.0, 0.0, 0.0, 1.0],
              atol=1e-12)
    # every slot of a random state: O_k O_-k with O_k = N^-1/2 sum_i e^{-ik.r_i} m_i, m = -S s (g = 1)
    with suppress_stdout():
        l3 = sptk.lattice(name="square", basis_A=[[3, 0], [0, 3]], verbose=False)
        m3 = sptk.model_spin(S=0.5, mode="dipole", lattice=l3, verbose=False)
    n3 = l3.total_sites()
    s3 = sptk.Vec3List(n3, sptk.Vec3(0.0, 0.0, 1.0))
    sptk.set_dipole_random(seed=7, s=s3)
    kq = [0.2, 0.35]
    pos = np.array([list(l3.site2coor(site=i)[0]) for i in range(n3)], dtype=float)
    mom = -0.5 * np.array([[s3[i][a] for a in range(3)] for i in range(n3)])
    O = np.exp(-2j * np.pi * pos @ np.array(kq)) @ mom / np.sqrt(n3)
    P = np.outer(O, O.conj())
    ref = [P[0, 0].real, P[1, 1].real, P[2, 2].real, 2 * P[0, 1].real, 2 * P[1, 2].real, 2 * P[2, 0].real,
           2 * P[0, 1].imag, 2 * P[1, 2].imag, 2 * P[2, 0].imag]
    r3 = sptk.SSSF(model=m3, s=s3, k=kq)
    chk.close("SSSF without a width: all nine slots equal O_k O_-k on a random state",
              [getattr(r3, f) for f in SSSF_FIELDS], ref, atol=1e-12)
    # with a width the FM Bragg peak is broadened in k (r.l.u.); only the peak-normalized profile
    # near the peak is checked (the discrete transform would give 0.98 at k = 0.02)
    with suppress_stdout():
        l4 = sptk.lattice(name="chain", basis_A=[[4]], verbose=False)
        m4 = sptk.model_spin(S=0.5, mode="dipole", lattice=l4, verbose=False)
    up4 = sptk.Vec3List(4, sptk.Vec3(0.0, 0.0, 1.0))
    kp = np.array([0.02, 0.05, 0.1])

    def profile(**w):
        v = [sptk.SSSF(model=m4, s=up4, k=[k], **w).Szz for k in np.r_[0.0, kp]]
        chk.true(f"SSSF {next(iter(w))}: the FM peak is finite and positive", math.isfinite(v[0]) and v[0] > 0.0)
        return np.array(v[1:]) / v[0]
    chk.close("SSSF sigma: FM peak profile exp(-k^2/2 sigma^2)", profile(sigma=0.05),
              np.exp(-kp ** 2 / (2 * 0.05 ** 2)), atol=1e-9)
    chk.close("SSSF eta: FM peak profile eta^2/(k^2 + eta^2)", profile(eta=0.05),
              0.05 ** 2 / (kp ** 2 + 0.05 ** 2), atol=1e-9)

    # fix-forward guards: the complete 1.6.2 calls must stay gone
    old_dssf = dict(eval_1magnon=True, maxeval_2magnon=0, maxeval_3magnon=0, maxeval_0magnon=0,
                    broadening="Gaussian", sigma_or_eta=SIGMA, epsilon=1e-4)
    chk.raises("the 1.6.2 DSSF call (eval_1magnon=, maxeval_*=, broadening=, sigma_or_eta=, epsilon=) is refused",
               TypeError, lambda: sptk.DSSF_LSW(model=model, R=R, T=0.0, k=[0.25, 0.25], omega_list=omega,
                                                **old_dssf))
    chk.raises("the old SSSF(lattice=, s=, k=) call is refused", TypeError,
               lambda: sptk.SSSF(lattice=latt, s=s_min, k=[0.0, 0.0]))
    chk.raises("the 1.6.2 SSSF call (lattice=, broadening=, sigma_or_eta=) is refused", TypeError,
               lambda: sptk.SSSF(lattice=latt, s=s_min, k=[0.0, 0.0], broadening="Gaussian", sigma_or_eta=SIGMA))


def test_orders_argument(chk):
    chk.section("orders={n: ...}: accepted keys, value types, minimum budget; DOS n=/maxeval=")
    latt, model, R, _ = build_fm()
    omega = [0.0, 1.0, 2.0, 3.0]

    def dssf(**kw):
        return sptk.DSSF_LSW(model=model, R=R, T=0.0, k=[0.25, 0.25], omega_list=omega,
                             sigma=SIGMA, **kw)

    # the default is the 1-magnon weight alone, checked where a continuum would add weight: the
    # easy-axis Neel chain
    with suppress_stdout():
        lc = sptk.lattice(name="chain", basis_A=[[2]], verbose=False)
        mc = sptk.model_spin(S=0.5, mode="dipole", lattice=lc, verbose=False)
        add_xyz_shell(mc, lc, [(1,)], sptk.Vec3(1.0, 1.0, 1.5))
        mc.simplify(verbose=False).finalize_parameters(verbose=False)
        sc, _ = mc.optimize_spins_dipole(total_seeds=10)
        Rc = mc.init_LSW(s_min=sc)

    def chain_dssf(**kw):
        return sptk.DSSF_LSW(model=mc, R=Rc, T=0.0, k=[0.3], omega_list=omega, sigma=SIGMA, **kw)

    chk.truef("omitting orders == orders={1: True} (every field)",
              lambda: (lambda a, b: a == b and all(getattr(a, f) == getattr(b, f) for f in DSSF_FIELDS))(
                  chain_dssf(), chain_dssf(orders={1: True})))
    chk.truef("...and differs from adding order 2 there",
              lambda: chain_dssf() != chain_dssf(orders={1: True, 2: 10000}))
    # {} and {1: False} are the two documented spellings of "the dispersion alone": the weight
    # arrays come back at full length and identically zero when a width is given.
    loud = dssf(orders={1: True})
    _, model_g = build_fm_SUN()
    def all_zero(r):
        return all(len(getattr(r, f)) == len(omega) and set(getattr(r, f)) == {0.0} for f in DSSF_FIELDS[1:])

    for spelling in ({}, {1: False}):
        quiet = dssf(orders=spelling)
        chk.true(f"orders={spelling} still returns the dispersion",
                 list(quiet.disp) == list(loud.disp) and len(quiet.disp) > 0)
        chk.true(f"orders={spelling} zeroes all nine components at full length", all_zero(quiet))
        g = sptk.DSSF_GLSW(model=model_g, T=0.0, k=[0.25, 0.25], omega_list=omega, orders=spelling, sigma=SIGMA)
        chk.true(f"orders={spelling} in SU(N) mode: dispersion [2.0], all nine components zero",
                 len(g.disp) == 1 and abs(g.disp[0] - 2.0) < 1e-9 and all_zero(g))
    chk.true("orders={1: True} does put weight there", max(loud.Sxx) > 0.0)
    chk.raises("a continuum without a width is refused", ValueError,
               lambda: sptk.DSSF_LSW(model=model, R=R, T=0.0, k=[0.25, 0.25], omega_list=omega,
                                     orders={2: 10000}))

    chk.raises("unknown order key is refused", ValueError, lambda: dssf(orders={4: True}))
    chk.raises("orders key must be an integer", TypeError, lambda: dssf(orders={"1": True}))
    chk.raises("orders[1] must be a bool, not a count", TypeError, lambda: dssf(orders={1: 5}))
    chk.raises("orders[2] must be a count, not a bool", TypeError,
               lambda: dssf(orders={2: True}))
    chk.raises("orders[2] must be an integer count, not a float", TypeError,
               lambda: dssf(orders={2: 20000.0}))
    chk.raises("orders[2] below the 10000-step minimum is refused", ValueError,
               lambda: dssf(orders={2: 9999}))
    chk.raises("orders must be a dict", TypeError, lambda: dssf(orders=[1]))

    # the DOS is defined per continuum: one n (2 or 3) and its own budget; DOS_LSW and DOS_GLSW alike, on the FM square
    # and the gapped chain (SU(N) at S=1/2 is the dipole, so the same numbers hold)
    with suppress_stdout():
        mcg = sptk.model_spin(S=0.5, mode="SU(N)", lattice=lc, verbose=False)
        add_xyz_shell(mcg, lc, [(1,)], sptk.Vec3(1.0, 1.0, 1.5))
        mcg.simplify(verbose=False).finalize_parameters(verbose=False)
        Zc, _ = mcg.optimize_spins_SUN(total_seeds=10)
        mcg.init_GLSW(Z_min=Zc)
    wd = np.linspace(1.5, 5.5, 161)
    methods = (("DOS_LSW", lambda **kw: sptk.DOS_LSW(model=model, R=R, k=[0.25, 0.25], omega_list=omega, **kw),
                lambda **kw: sptk.DOS_LSW(model=mc, R=Rc, k=[0.0], omega_list=wd.tolist(), maxeval=10000, **kw)),
               ("DOS_GLSW", lambda **kw: sptk.DOS_GLSW(model=model_g, k=[0.25, 0.25], omega_list=omega, **kw),
                lambda **kw: sptk.DOS_GLSW(model=mcg, k=[0.0], omega_list=wd.tolist(), maxeval=10000, **kw)))
    for name, dos, chain_dos in methods:
        for n in (2, 3):
            chk.truef(f"{name} accepts n={n}",
                      lambda n=n: len(dos(n=n, maxeval=10000, sigma=SIGMA).dos) == len(omega))
        chk.raises(f"{name} refuses n=1 (no continuum)", ValueError,
                   lambda: dos(n=1, maxeval=10000, sigma=SIGMA))
        chk.raises(f"{name} refuses n=4", ValueError, lambda: dos(n=4, maxeval=10000, sigma=SIGMA))
        chk.raises(f"{name} refuses a budget below 10000", ValueError,
                   lambda: dos(n=2, maxeval=9999, sigma=SIGMA))
        chk.raises(f"{name} maxeval must be an integer", TypeError,
                   lambda: dos(n=2, maxeval=10000.0, sigma=SIGMA))
        chk.raises(f"{name} refuses the dev-build orders= spelling (n and maxeval given, so orders= alone is wrong)",
                   TypeError, lambda: dos(n=2, maxeval=10000, orders={2: 10000}, sigma=SIGMA))
        chk.raises(f"{name} refuses orders= on its own too (no overload takes it)", TypeError,
                   lambda: dos(orders={2: 10000}, sigma=SIGMA))
        chk.raises(f"the 1.6.2 {name} call (maxeval_2magnon=, maxeval_3magnon=, broadening=, ...) is refused",
                   TypeError,
                   lambda: dos(maxeval_2magnon=10000, maxeval_3magnon=0, broadening="Gaussian", sigma_or_eta=SIGMA,
                               epsilon=1e-4))
        # each n is its own continuum: on the gapped chain at k=0 the 2- and 3-particle bands are disjoint (measured
        # [2.24, 3.00] and [3.35, 4.24]), and each broadened DOS lies within its own band edges
        band = {n: chain_dos(n=n) for n in (2, 3)}
        chk.true(f"{name}, chain at k=0: the 3-particle band lies above the 2-particle band",
                 band[2].omega_min < band[2].omega_max < band[3].omega_min < band[3].omega_max)
        for n in (2, 3):
            d = np.asarray(chain_dos(n=n, sigma=SIGMA).dos)
            within = (wd > band[n].omega_min - 4 * SIGMA) & (wd < band[n].omega_max + 4 * SIGMA)
            frac = float(np.sum(d[within]) / max(np.sum(d), 1e-300))
            chk.true(f"{name}: broadened n={n} DOS lies within its own band edges ({frac:.4f} of its weight)",
                     np.sum(d) > 0 and frac > 0.999)
        edges = dos(n=2, maxeval=10000)
        chk.true(f"{name} without broadening returns the band edges alone",
                 len(edges.dos) == 0 and edges.omega_min < edges.omega_max)
    # n selects the continuum: on a ferromagnetic chain gapped by a field (one-magnon gap 0.3 at k = 0),
    # the n-magnon continuum at total k = 0 starts at n x 0.3; DOS_LSW and DOS_GLSW alike
    with suppress_stdout():
        lc = sptk.lattice(name="chain", basis_A=[[1]], verbose=False)
        gapped = {}
        for mode in ("dipole", "SU(N)"):
            mg = sptk.model_spin(S=0.5, mode=mode, lattice=lc, verbose=False)
            mg.add_2spin_XYZ(J=sptk.Vec3(-1.0, -1.0, -1.0), site_i=0, site_j=0, rtilde_i=[0], rtilde_j=[1])
            mg.add_zeeman(b=sptk.Vec3(0.0, 0.0, 0.3), site=0)
            mg.simplify(verbose=False).finalize_parameters(verbose=False)
            if mode == "dipole":
                sg, _ = mg.optimize_spins_dipole(total_seeds=4)
                Rg = mg.init_LSW(s_min=sg, verbose=False)
                gapped["DOS_LSW"] = lambda mg=mg, Rg=Rg, **kw: sptk.DOS_LSW(model=mg, R=Rg, maxeval=10000, **kw)
            else:
                Zg, _ = mg.optimize_spins_SUN(total_seeds=4)
                mg.init_GLSW(Z_min=Zg)
                gapped["DOS_GLSW"] = lambda mg=mg, **kw: sptk.DOS_GLSW(model=mg, maxeval=10000, **kw)
    for name, dos_g in gapped.items():
        e2, e3 = (dos_g(k=[0.0], omega_list=[0.0], n=n) for n in (2, 3))
        chk.close(f"{name}: n=2 and n=3 lower edges are 2 and 3 times the gap", [e2.omega_min, e3.omega_min],
                  [0.6, 0.9], atol=1e-9)
        chk.true(f"{name}: DOSResult with equal (empty) dos and different edges compare unequal",
                 e2.dos == e3.dos == [] and (e2 != e3) and not (e2 == e3))
        # at total k = 1/2 every pair has w(q) + w(1/2 - q) = 2 x 0.3 + 2 = 2.6: the 2-magnon DOS is one Gaussian
        om = np.linspace(2.3, 2.9, 13)
        r2 = dos_g(k=[0.5], omega_list=list(om), n=2, sigma=0.1)
        d2 = np.array(r2.dos)
        chk.close(f"{name}, k = 1/2: the peak-normalized 2-magnon DOS is the Gaussian at 2.6", d2 / d2.max(),
                  np.exp(-(om - 2.6) ** 2 / (2 * 0.1 ** 2)), atol=1e-9)
        chk.close(f"{name}, k = 1/2: both 2-magnon edges are 2.6", [r2.omega_min, r2.omega_max], [2.6, 2.6], atol=1e-9)
        # eta gives a Lorentzian. A multi-particle one is cut off in its tail by design, so it may deviate slightly from
        # the exact kernel: only its peak-normalized core within 2 eta is compared, to 1e-2 (measured 1e-15 here; a
        # Gaussian of the same width misses by 0.11)
        oml = 2.6 + 0.1 * np.linspace(-2.0, 2.0, 9)
        d2l = np.array(dos_g(k=[0.5], omega_list=list(oml), n=2, eta=0.1).dos)
        chk.close(f"{name}, k = 1/2: eta gives the peak-normalized Lorentzian within 2 eta of 2.6", d2l / d2l.max(),
                  0.1 ** 2 / ((oml - 2.6) ** 2 + 0.1 ** 2), atol=1e-2)


def test_zero_temperature_thermal_order(chk):
    chk.section("orders[0] at T=0: warns that the thermal term is left out, rather than going quiet")
    _, model, R, _ = build_fm()
    _, model_g = build_fm_SUN()
    omega = [0.0, 1.0, 2.0, 3.0]

    def run(fn):   # stdout and stderr: the warning may go to either
        _, text = stdout_of(fn, include_stderr=True)
        return [ln.strip() for ln in text.splitlines()]

    def lsw(T):
        return lambda: sptk.DSSF_LSW(model=model, R=R, T=T, k=[0.25, 0.25], omega_list=omega,
                                     orders={1: True, 0: 20000}, sigma=SIGMA)

    def glsw(T):
        return lambda: sptk.DSSF_GLSW(model=model_g, T=T, k=[0.25, 0.25], omega_list=omega,
                                      orders={1: True, 0: 20000}, sigma=SIGMA)

    def order0(fn):
        return [ln for ln in run(fn) if "orders[0]" in ln]

    # one warning line naming the skipped order and its continuum (any wording, either stream)
    w_lsw, w_glsw = order0(lsw(0.0)), order0(glsw(0.0))
    chk.true("T=0 warns once that orders[0] (the 0-magnon continuum) is left out",
             len(w_lsw) == 1 and "0-magnon" in w_lsw[0])
    # SU(N) excitations are not necessarily magnons, so the wording follows the mode
    chk.true("the SU(N) warning says 0-boson, not 0-magnon",
             len(w_glsw) == 1 and "0-boson" in w_glsw[0] and "0-magnon" not in w_glsw[0])
    chk.true("T>0 does not warn about orders[0]", order0(lsw(0.5)) == [])
    # a warning, not an exception: one orders dict has to survive a sweep through T=0
    chk.truef("T=0 still returns a usable result", lambda: len(lsw(0.0)().Sxx) == len(omega))
    # only order 0 is left out: the one-magnon (one-boson) weight equals that of orders={1: True}
    for name, mixed, one in (
            ("LSW", lsw(0.0), lambda: sptk.DSSF_LSW(model=model, R=R, T=0.0, k=[0.25, 0.25], omega_list=omega,
                                                    orders={1: True}, sigma=SIGMA)),
            ("GLSW", glsw(0.0), lambda: sptk.DSSF_GLSW(model=model_g, T=0.0, k=[0.25, 0.25], omega_list=omega,
                                                       orders={1: True}, sigma=SIGMA))):
        a, _ = stdout_of(mixed)
        b = one()
        # the trace, since the SU(N) optimum may point along any axis
        chk.true(f"{name} T=0: the one-particle line carries weight",
                 max(np.asarray(b.Sxx) + np.asarray(b.Syy) + np.asarray(b.Szz)) > 1.0)
        chk.true(f"{name} T=0: orders={{1: True, 0: 20000}} == orders={{1: True}}, field by field (same lengths)",
                 all(len(getattr(a, f)) == len(getattr(b, f))
                     and np.allclose(getattr(a, f), getattr(b, f), rtol=0, atol=1e-12) for f in DSSF_FIELDS))


def test_call_style(chk):
    chk.section("keyword-only arguments, and integer arguments that refuse a float")
    latt, model, _, _ = build_fm()

    # every configuration entry point is keyword-only: a positional call is a caller bug, not a
    # convenience -- `simplify(False)` used to work and would now silently mean something else.
    fresh = sptk.model_spin(S=0.5, mode="dipole", lattice=latt, verbose=False)
    chk.raises("simplify() refuses a positional argument", TypeError, lambda: fresh.simplify(False))
    chk.raises("finalize_parameters() refuses a positional argument", TypeError,
               lambda: fresh.finalize_parameters(False))
    chk.raises("model_spin() refuses positional arguments", TypeError,
               lambda: sptk.model_spin(0.5, "dipole", latt))
    chk.raises("optimize_spins_dipole() refuses a positional argument", TypeError,
               lambda: model.optimize_spins_dipole(4))
    chk.truef("the keyword spelling works", lambda: model.optimize_spins_dipole(total_seeds=1)[1] < 0.0)

    chk.raises("total_seeds refuses a float", TypeError,
               lambda: model.optimize_spins_dipole(total_seeds=4.0, verbose=False))
    chk.raises("basis_A refuses floats", TypeError,
               lambda: sptk.lattice(name="square", basis_A=[[2.0, 0.0], [0.0, 2.0]], verbose=False))
    chk.raises("the removed l= keyword is refused", TypeError,
               lambda: sptk.lattice(name="square", l=[2, 2], verbose=False))
    # ...while an int where a float is wanted is fine (widening is not a mistake)
    chk.truef("an int is accepted where a float is wanted",
              lambda: sptk.model_spin(S=1, mode="dipole", lattice=latt,
                                      verbose=False) is not None)


def test_object_semantics(chk):
    chk.section("Vec3List views, VecZList copies, chainers return self, a finalized model is frozen")
    latt, model, _, _ = build_fm()

    # a caller that writes through v[i] expects the list to change; one that writes through
    # z[i] expects it not to. Both are relied on by the tutorials' spin-configuration loops.
    v = sptk.Vec3List(2, sptk.Vec3(1.0, 2.0, 3.0))
    v[0][0] = 99.0
    chk.true("Vec3List[i] is a live view", v[0][0] == 99.0)
    view = v[0]
    chk.raises("resizing while an element view is held raises BufferError", BufferError, lambda: v.resize(3))
    del view
    chk.truef("after the view is released the list resizes", lambda: (v.resize(3), len(v))[1] == 3)

    z = sptk.VecZList()
    z.resize(2)
    z[0] = [1 + 0j, 2 + 0j]
    zc = z[0]
    zc[0] = 42 + 0j
    chk.true("VecZList[i] is a plain-list copy",
             isinstance(zc, list) and z[0][0] == 1 + 0j)

    # the chainers must return the SAME model, not a configured copy -- otherwise
    # `model.simplify().finalize_parameters()` would configure a temporary and leave `model` unbuilt.
    fresh = sptk.model_spin(S=0.5, mode="dipole", lattice=latt, verbose=False)
    chk.raises("a model must be finalized before optimizing", RuntimeError,
               lambda: fresh.optimize_spins_dipole(total_seeds=1))
    chk.true("simplify() returns the same object", fresh.simplify(verbose=False) is fresh)
    chk.true("finalize_parameters() returns the same object",
             fresh.finalize_parameters(verbose=False) is fresh)
    # finalized parameters are frozen: later edits are refused, not silently dropped
    chk.raises("simplify() after finalize is refused", RuntimeError,
               lambda: model.simplify(verbose=False))
    chk.raises("a second finalize_parameters() is refused", RuntimeError,
               lambda: model.finalize_parameters(verbose=False))
    chk.raises("adding a coupling after finalize is refused", RuntimeError,
               lambda: model.add_2spin_XYZ(J=sptk.Vec3(1.0, 1.0, 1.0), site_i=0, site_j=0,
                                           rtilde_i=[0, 0], rtilde_j=[1, 0]))
    chk.true("build_mc_list() is gone", not hasattr(model, "build_mc_list"))


def main():
    chk = Checker("bindings")
    for fn in (test_version, test_result_types, test_broadening_arguments, test_orders_argument,
               test_zero_temperature_thermal_order, test_call_style, test_object_semantics):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
