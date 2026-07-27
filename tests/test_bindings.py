"""The Python-facing binding contract: named result types, argument validation, call style.

These are the properties a consumer's code depends on that are invisible to a physics check --
a rebuilt image can keep every number right and still break every caller by loosening the
keyword-only rule, silently accepting a mistyped ``orders`` entry, or handing back a plain tuple
where a named result is expected.  What is pinned here:

  * ``__version__`` -- present, and agreeing with the banner ``print_system_info()`` prints.
  * ``DSSFResult`` / ``DOSResult`` / ``SSSFResult`` -- the documented field names, the documented
    positional unpacking order, and that a pickle round-trip restores every field.
  * ``orders={n: ...}`` -- the accepted keys and value types, the minimum integration budget, the
    "exactly one continuum" rule the DOS needs (each order has its own band edges), and that an
    empty dict is refused rather than quietly yielding zeros.
  * ``eta`` / ``sigma`` -- at most one, strictly positive, and omitting both means "no structure
    factor, dispersion only" rather than a silent zero-width kernel.
  * keyword-only arguments, and integer arguments that refuse a float.
  * ``Vec3List[i]`` is a live view while ``VecZList[i]`` is a copy, and the configuration methods
    return the object itself so ``a.simplify().build_mc_list()`` chains on one model.

NOTE on ``==``: no SpinToolkit type defines value equality -- ``Vec3(1,2,3) == Vec3(1,2,3)`` is
False, and the result types are the same -- so the pickle checks compare fields elementwise
rather than the objects.
"""
import pickle
import sys

import spintoolkit_py as sptk

from _sptk_test_utils import Checker, add_xyz_shell, stdout_of, suppress_stdout

EPS = 1e-4
SIGMA = 0.05

# documented positional unpacking order of each result type
DSSF_FIELDS = ["disp", "Sxx", "Syy", "Szz", "SxyPyx_R", "SyzPzy_R", "SzxPxz_R",
               "SxyMyx_I", "SyzMzy_I", "SzxMxz_I"]
SSSF_FIELDS = DSSF_FIELDS[1:]
DOS_FIELDS = ["dos", "omega_min", "omega_max"]


def build_fm(l=(1, 1)):
    """Nearest-neighbor ferromagnetic square lattice (S=1/2, J=-1) + its LSW frames."""
    with suppress_stdout():
        latt = sptk.lattice(name="square", l=list(l), verbose=False)
        model = sptk.model_spin(S=0.5, mode="dipole", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(1, 0), (0, 1)], sptk.Vec3(-1.0, -1.0, -1.0))
        model.simplify(verbose=False).build_mc_list(verbose=False)
        s_min, _ = model.optimize_spins_dipole(total_seeds=4)
        R = model.init_LSW(s_min=s_min)
    return latt, model, R, s_min


def build_fm_SUN():
    """The same ferromagnet in SU(N) mode, for the DSSF_GLSW half of the argument checks."""
    with suppress_stdout():
        latt = sptk.lattice(name="square", l=[1, 1], verbose=False)
        model = sptk.model_spin(S=0.5, mode="SU(N)", lattice=latt, verbose=False)
        add_xyz_shell(model, latt, [(1, 0), (0, 1)], sptk.Vec3(-1.0, -1.0, -1.0))
        model.simplify(verbose=False).build_mc_list(verbose=False)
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
        model.simplify(verbose=False).build_mc_list(verbose=False)
        s_min, _ = model.optimize_spins_dipole(total_seeds=20)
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
    return type(rt) is type(res) and all(
        as_list(getattr(rt, n)) == as_list(getattr(res, n)) for n in fields)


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
    latt3, model3, R3, _ = build_120()
    omega = [0.0, 0.4, 0.8, 1.2, 1.6]
    k = [0.2, 0.13]   # generic, no residual symmetry between the components

    dssf = sptk.DSSF_LSW(model=model3, R=R3, T=0.0, k=k, omega_list=omega,
                         orders={1: True}, sigma=SIGMA, epsilon=EPS)
    latt, model, R, _ = build_fm()
    dos = sptk.DOS_LSW(model=model, R=R, k=k, omega_list=omega,
                       orders={2: 10000}, sigma=SIGMA, epsilon=EPS)
    # a random (not optimized) configuration: no symmetry left to make two components coincide
    with suppress_stdout():
        latt_r = sptk.lattice(name="square", l=[3, 3], verbose=False)
    s_rand = sptk.Vec3List(latt_r.total_sites(), sptk.Vec3(0.0, 0.0, 1.0))
    sptk.set_dipole_random(seed=7, s=s_rand)
    sssf = sptk.SSSF(lattice=latt_r, s=s_rand, k=k, sigma=SIGMA)

    for res, fields, kind in ((dssf, DSSF_FIELDS, "DSSFResult"),
                              (dos, DOS_FIELDS, "DOSResult"),
                              (sssf, SSSF_FIELDS, "SSSFResult")):
        chk.true(f"{kind} is a {kind}", type(res).__name__ == kind)
        chk.true(f"{kind} unpacks into {len(fields)} items", len(res) == len(fields))
        # every documented name must exist AND sit at its documented position: a reordered
        # binding would still unpack, just silently mislabel the components. The check only
        # bites while no two fields hold the same value, so pin that too.
        chk.true(f"{kind} fields are pairwise distinct (so the position check discriminates)",
                 n_duplicate_pairs(res, fields) == 0)
        for idx, name in enumerate(fields):
            chk.truef(f"{kind}[{idx}] is .{name}",
                      lambda r=res, i=idx, n=name: as_list(r[i]) == as_list(getattr(r, n)))
        chk.true(f"{kind} repr is informative", type(res).__name__ in repr(res))

    chk.true("DSSF disp has one entry per band", len(dssf.disp) == latt3.total_sites())
    chk.true("DSSF Sxx has one entry per omega", len(dssf.Sxx) == len(omega))
    chk.true("DOS dos has one entry per omega", len(dos.dos) == len(omega))
    chk.true("DOS band edges ordered", dos.omega_min < dos.omega_max)

    # pickling: the round-trip must restore every field (compared elementwise -- see the module
    # docstring: `==` on a SpinToolkit object is identity, so `rt == res` is False by design).
    for res, fields, kind in ((dssf, DSSF_FIELDS, "DSSFResult"),
                              (dos, DOS_FIELDS, "DOSResult"),
                              (sssf, SSSF_FIELDS, "SSSFResult")):
        chk.truef(f"{kind} survives a pickle round-trip with every field intact",
                  lambda r=res, f=fields: _pickle_intact(r, f))


def test_broadening_arguments(chk):
    chk.section("eta / sigma: at most one, strictly positive, both omitted = dispersion only")
    latt, model, R, s_min = build_fm()
    omega = [0.0, 1.0, 2.0, 3.0]

    def dssf(**kw):
        return sptk.DSSF_LSW(model=model, R=R, T=0.0, k=[0.25, 0.25], omega_list=omega,
                             orders={1: True}, epsilon=EPS, **kw)

    chk.raises("eta and sigma together are refused", TypeError,
               lambda: dssf(eta=SIGMA, sigma=SIGMA))
    chk.raises("sigma=0 is refused", ValueError, lambda: dssf(sigma=0.0))
    chk.raises("sigma<0 is refused", ValueError, lambda: dssf(sigma=-SIGMA))
    chk.raises("eta=0 is refused", ValueError, lambda: dssf(eta=0.0))
    chk.raises("eta<0 is refused", ValueError, lambda: dssf(eta=-SIGMA))

    bare = dssf()
    chk.true("no broadening: dispersion still returned", len(bare.disp) > 0)
    chk.true("no broadening: structure factor left empty", len(bare.Sxx) == 0)

    gau, lor = dssf(sigma=SIGMA), dssf(eta=SIGMA)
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
    chk.true("all broadened weights non-negative",
             min(gau.Sxx) >= 0.0 and min(lor.Sxx) >= 0.0)

    # SSSF takes the same pair, with "omit both" meaning the discrete Fourier transform
    chk.raises("SSSF refuses eta and sigma together", TypeError,
               lambda: sptk.SSSF(lattice=latt, s=s_min, k=[0.0, 0.0], eta=SIGMA, sigma=SIGMA))
    chk.truef("SSSF without broadening returns the discrete transform",
              lambda: len(sptk.SSSF(lattice=latt, s=s_min, k=[0.0, 0.0])) == 9)

    # fix-forward guard: the pre-nanobind spelling must stay gone, not silently ignored
    chk.raises("legacy broadening=/sigma_or_eta= keywords are refused", TypeError,
               lambda: sptk.DSSF_LSW(model=model, R=R, T=0.0, k=[0.25, 0.25], omega_list=omega,
                                     orders={1: True}, broadening="Gaussian",
                                     sigma_or_eta=SIGMA, epsilon=EPS))


def test_orders_argument(chk):
    chk.section("orders={n: ...}: accepted keys, value types, minimum budget, DOS's one-order rule")
    latt, model, R, _ = build_fm()
    omega = [0.0, 1.0, 2.0, 3.0]

    def dssf(**kw):
        return sptk.DSSF_LSW(model=model, R=R, T=0.0, k=[0.25, 0.25], omega_list=omega,
                             sigma=SIGMA, epsilon=EPS, **kw)

    # the default is the 1-magnon weight alone
    chk.truef("omitting orders == orders={1: True}",
              lambda: list(dssf().Sxx) == list(dssf(orders={1: True}).Sxx))
    # an empty dict names no order at all: refused, rather than handing back a full-length,
    # entirely-zero structure factor that reads like a converged null result.
    chk.raises("empty orders is refused", ValueError, lambda: dssf(orders={}))
    _, model_g = build_fm_SUN()
    chk.raises("empty orders is refused by the SU(N) entry point too", ValueError,
               lambda: sptk.DSSF_GLSW(model=model_g, T=0.0, k=[0.25, 0.25], omega_list=omega,
                                      orders={}, sigma=SIGMA, epsilon=EPS))
    # ...and {1: False} is the explicit spelling the refusal points at: the dispersion, with the
    # weight arrays present at full length and identically zero.
    quiet = dssf(orders={1: False})
    loud = dssf(orders={1: True})
    chk.true("orders={1: False} still returns the dispersion",
             list(quiet.disp) == list(loud.disp) and len(quiet.disp) > 0)
    chk.true("orders={1: False} zeroes the weight at full length",
             len(quiet.Sxx) == len(omega) and set(quiet.Sxx) == {0.0})
    chk.true("orders={1: True} does put weight there", max(loud.Sxx) > 0.0)

    chk.raises("unknown order key is refused", ValueError, lambda: dssf(orders={4: True}))
    chk.raises("orders key must be an integer", TypeError, lambda: dssf(orders={"1": True}))
    chk.raises("orders[1] must be a bool, not a count", TypeError, lambda: dssf(orders={1: 5}))
    chk.raises("orders[2] must be a count, not a bool", TypeError,
               lambda: dssf(orders={2: True}))
    chk.raises("orders[2] must be an integer count, not a float", TypeError,
               lambda: dssf(orders={2: 20000.0}))
    chk.raises("orders[2] below the 10000-step minimum is refused", ValueError,
               lambda: dssf(orders={2: 100}))
    chk.raises("orders must be a dict", TypeError, lambda: dssf(orders=[1]))
    # fix-forward guard: the pre-nanobind spelling must stay gone
    chk.raises("legacy eval_1magnon=/maxeval_2magnon= keywords are refused", TypeError,
               lambda: sptk.DSSF_LSW(model=model, R=R, T=0.0, k=[0.25, 0.25], omega_list=omega,
                                     eval_1magnon=True, maxeval_2magnon=0, sigma=SIGMA,
                                     epsilon=EPS))

    # the DOS is defined per continuum, so it takes exactly one of {2: ...} / {3: ...}
    def dos(orders):
        return sptk.DOS_LSW(model=model, R=R, k=[0.25, 0.25], omega_list=omega,
                            orders=orders, sigma=SIGMA, epsilon=EPS)

    chk.truef("DOS accepts a single 2-magnon order", lambda: len(dos({2: 10000}).dos) == len(omega))
    chk.raises("DOS refuses both 2- and 3-magnon at once", ValueError,
               lambda: dos({2: 10000, 3: 10000}))
    chk.raises("DOS refuses an empty orders", ValueError, lambda: dos({}))
    chk.raises("DOS refuses the 1-magnon order (no continuum)", ValueError,
               lambda: dos({1: True}))
    chk.truef("DOS without broadening returns the band edges alone",
              lambda: len(sptk.DOS_LSW(model=model, R=R, k=[0.25, 0.25], omega_list=omega,
                                       orders={2: 10000}, epsilon=EPS).dos) == 0)


def test_zero_temperature_thermal_order(chk):
    chk.section("orders[0] at T=0: warns that the thermal term is left out, rather than going quiet")
    _, model, R, _ = build_fm()
    _, model_g = build_fm_SUN()
    omega = [0.0, 1.0, 2.0, 3.0]

    def run(fn):
        _, text = stdout_of(fn)
        return text.lower()

    def lsw(T):
        return lambda: sptk.DSSF_LSW(model=model, R=R, T=T, k=[0.25, 0.25], omega_list=omega,
                                     orders={1: True, 0: 20000}, sigma=SIGMA, epsilon=EPS)

    def glsw(T):
        return lambda: sptk.DSSF_GLSW(model=model_g, T=T, k=[0.25, 0.25], omega_list=omega,
                                      orders={1: True, 0: 20000}, sigma=SIGMA, epsilon=EPS)

    cold = run(lsw(0.0))
    chk.true("T=0 warns that orders[0] carries no weight",
             "warning" in cold and "0-magnon" in cold)
    # SU(N) excitations are not necessarily magnons, so the wording follows the mode
    chk.true("the SU(N) warning says 0-boson, not 0-magnon",
             "0-boson" in run(glsw(0.0)))
    chk.true("T>0 does not warn", "warning" not in run(lsw(0.5)))
    # a warning, not an exception: one orders dict has to survive a sweep through T=0
    chk.truef("T=0 still returns a usable result", lambda: len(lsw(0.0)().Sxx) == len(omega))


def test_call_style(chk):
    chk.section("keyword-only arguments, and integer arguments that refuse a float")
    latt, model, _, _ = build_fm()

    # every configuration entry point is keyword-only: a positional call is a caller bug, not a
    # convenience -- `simplify(False)` used to work and would now silently mean something else.
    chk.raises("simplify() refuses a positional argument", TypeError,
               lambda: model.simplify(False))
    chk.raises("build_mc_list() refuses a positional argument", TypeError,
               lambda: model.build_mc_list(False))
    chk.raises("optimize_spins_dipole() refuses a positional argument", TypeError,
               lambda: model.optimize_spins_dipole(4))
    chk.truef("the keyword spellings work", lambda: model.simplify(verbose=False) is not None)

    chk.raises("total_seeds refuses a float", TypeError,
               lambda: model.optimize_spins_dipole(total_seeds=4.0, verbose=False))
    chk.raises("lattice size l refuses floats", TypeError,
               lambda: sptk.lattice(name="square", l=[2.0, 2.0], verbose=False))
    # ...while an int where a float is wanted is fine (widening is not a mistake)
    chk.truef("an int is accepted where a float is wanted",
              lambda: sptk.model_spin(S=1, mode="dipole", lattice=latt,
                                      verbose=False) is not None)


def test_object_semantics(chk):
    chk.section("Vec3List hands out views, VecZList hands out copies, chainers return self")
    latt, model, _, _ = build_fm()

    # a caller that writes through v[i] expects the list to change; one that writes through
    # z[i] expects it not to. Both are relied on by the tutorials' spin-configuration loops.
    v = sptk.Vec3List(2, sptk.Vec3(1.0, 2.0, 3.0))
    v[0][0] = 99.0
    chk.true("Vec3List[i] is a live view", v[0][0] == 99.0)

    z = sptk.VecZList()
    z.resize(2)
    z[0] = [1 + 0j, 2 + 0j]
    zc = z[0]
    zc[0] = 42 + 0j
    chk.true("VecZList[i] is a plain-list copy",
             isinstance(zc, list) and z[0][0] == 1 + 0j)

    # the chainers must return the SAME model, not a configured copy -- otherwise
    # `model.simplify().build_mc_list()` would configure a temporary and leave `model` unbuilt.
    chk.true("simplify() returns the same object", model.simplify(verbose=False) is model)
    chk.true("build_mc_list() returns the same object", model.build_mc_list(verbose=False) is model)


def main():
    chk = Checker("bindings")
    for fn in (test_version, test_result_types, test_broadening_arguments, test_orders_argument,
               test_zero_temperature_thermal_order, test_call_style, test_object_semantics):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
