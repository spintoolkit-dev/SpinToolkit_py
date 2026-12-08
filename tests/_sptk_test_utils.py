"""Shared, zero-dependency (numpy-only) helpers for the SpinToolkit_py test suite.

This module is imported by every ``test_*.py``. It provides:

  * converters between SpinToolkit matrix/vector types and numpy arrays, and
  * a tiny ``Checker`` reporter that records PASS/FAIL per assertion (each check is
    exception-safe, so one bad assertion never aborts the rest of a file).

No pytest dependency: the container ships numpy (the tutorials use it) but not a test
framework, so the harness stays intentionally minimal.
"""
from __future__ import annotations

import contextlib
import os
import sys
import tempfile

import numpy as np
import spintoolkit as sptk


@contextlib.contextmanager
def suppress_stdout():
    """Silence C++-level stdout (lattice build / optimizer banners) during noisy calls.

    ``contextlib.redirect_stdout`` does NOT catch prints from the compiled library, so we
    redirect file descriptor 1 itself (flushing Python's buffer first). See the skill's
    gotchas.md item 14.
    """
    sys.stdout.flush()
    saved = os.dup(1)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        yield
    finally:
        os.dup2(saved, 1)
        os.close(devnull)
        os.close(saved)


def stdout_of(fn, include_stderr=False):
    """Return ``(fn(), everything the library wrote to fd 1 while it ran)``; with
    ``include_stderr``, fd 2 goes to the same capture.

    Same fd-level mechanism as ``suppress_stdout`` (the compiled library's stream is bound at
    import time, so rebinding ``sys.stdout`` misses it) but capturing to a temp file instead of
    discarding, so the presence, absence, or wording of a banner or warning can be asserted.
    """
    fds = (1, 2) if include_stderr else (1,)
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(fd) for fd in fds]
    with tempfile.TemporaryFile(mode="w+") as tf:
        try:
            for fd in fds:
                os.dup2(tf.fileno(), fd)
            out = fn()
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            for fd, s in zip(fds, saved):
                os.dup2(s, fd)
                os.close(s)
        tf.seek(0)
        return out, tf.read()


# --------------------------------------------------------------------------------------
# converters:  SpinToolkit  <->  numpy
# --------------------------------------------------------------------------------------
def to_np(M):
    """Dense SpinToolkit matrix (MatrixD/MatrixZ/Mat3/Mat4) -> numpy array.

    MatrixZ elements are complex; everything else is real.  Mat3/Mat4 have a fixed
    size, MatrixD/MatrixZ expose ``n_rows()``/``n_cols()``.
    """
    if isinstance(M, sptk.MatrixZ):
        r, c, dtype = M.n_rows(), M.n_cols(), complex
    elif isinstance(M, sptk.MatrixD):
        r, c, dtype = M.n_rows(), M.n_cols(), float
    elif isinstance(M, sptk.Mat3):
        r = c = 3
        dtype = float
    elif isinstance(M, sptk.Mat4):
        r = c = 4
        dtype = float
    else:
        raise TypeError(f"to_np: unsupported type {type(M)!r}")
    out = np.empty((r, c), dtype=dtype)
    for i in range(r):
        for j in range(c):
            out[i, j] = M[i, j]
    return out


def to_MatrixD(a):
    """numpy array -> SpinToolkit MatrixD."""
    a = np.asarray(a, dtype=float)
    r, c = a.shape
    M = sptk.MatrixD(r, c)
    for i in range(r):
        for j in range(c):
            M[i, j] = float(a[i, j])
    return M


def to_MatrixZ(a):
    """numpy array -> SpinToolkit MatrixZ."""
    a = np.asarray(a, dtype=complex)
    r, c = a.shape
    M = sptk.MatrixZ(r, c)
    for i in range(r):
        for j in range(c):
            M[i, j] = complex(a[i, j])
    return M


def vec_to_np(v, n=3):
    """SpinToolkit Vec3/Vec4/Vec5/cx_Vec3 -> numpy array of length n."""
    return np.array([v[i] for i in range(n)])


def mat3_to_np(M):
    return np.array([[M[i, j] for j in range(3)] for i in range(3)])


# --------------------------------------------------------------------------------------
# reporter
# --------------------------------------------------------------------------------------
class Checker:
    """Accumulates PASS/FAIL results for one test module. Every check is guarded so an
    exception is recorded as a failure rather than crashing the run."""

    def __init__(self, name):
        self.name = name
        self.n_pass = 0
        self.n_fail = 0
        self.failures = []

    def _record(self, label, ok, detail=""):
        if ok:
            self.n_pass += 1
            print(f"  [PASS] {label}")
        else:
            self.n_fail += 1
            self.failures.append(label)
            print(f"  [FAIL] {label}" + (f"   {detail}" if detail else ""))

    def true(self, label, cond, detail=""):
        try:
            self._record(label, bool(cond), detail)
        except Exception as e:  # noqa: BLE001 - report, don't crash
            self._record(label, False, f"exception: {e!r}")

    def truef(self, label, fn, detail=""):
        """Like true(), but fn is a zero-arg callable evaluated INSIDE the guard. Use this when
        the value itself comes from a call that may raise on a buggy/older image (e.g. a not-yet-
        fixed overload): the exception is recorded as a clean failure instead of propagating and
        aborting the section."""
        try:
            ok = bool(fn())
        except Exception as e:  # noqa: BLE001
            self._record(label, False, f"raised {type(e).__name__}: {e}")
            return
        self._record(label, ok, "" if ok else detail)

    def raises(self, label, exc, fn):
        """Assert ``fn()`` raises ``exc``. Records the wrong exception, or none at all, as a
        failure. Used for the argument-validation checks, where *rejecting* bad input is the
        behavior under test."""
        try:
            fn()
        except exc:
            self._record(label, True)
            return
        except Exception as e:  # noqa: BLE001 - wrong exception type is still a failure
            self._record(label, False, f"raised {type(e).__name__} (wanted {exc.__name__}): {e}")
            return
        self._record(label, False, f"no exception (wanted {exc.__name__})")

    def close(self, label, got, ref, atol=1e-10, rtol=1e-8):
        """Assert two array-likes (or scalars) are elementwise close."""
        try:
            g = np.asarray(got)
            r = np.asarray(ref)
            # no broadcasting, except a scalar against a non-empty array
            if g.shape != r.shape and not ((g.ndim == 0 and r.size) or (r.ndim == 0 and g.size)):
                self._record(label, False, f"shape {g.shape} != {r.shape}")
                return
            ok = np.allclose(g, r, atol=atol, rtol=rtol)
            detail = ""
            if not ok:
                try:
                    detail = f"max|diff|={np.nanmax(np.abs(g - r)):.3e} (atol={atol:g}, rtol={rtol:g})"
                except Exception:  # noqa: BLE001
                    detail = f"got={g!r} ref={r!r}"
            self._record(label, ok, detail)
        except Exception as e:  # noqa: BLE001
            self._record(label, False, f"exception: {e!r}")

    def section(self, title):
        print(f"-- {title}")

    def run(self, fn):
        """Run one test-section function ``fn(self)`` with crash isolation: an exception
        raised outside a ``close``/``true`` guard (e.g. during a SpinToolkit call) is recorded
        as a single failure instead of aborting the rest of the module."""
        try:
            fn(self)
        except Exception as e:  # noqa: BLE001
            self.n_fail += 1
            self.failures.append(f"{fn.__name__} (crashed)")
            print(f"  [FAIL] {fn.__name__} crashed: {e!r}")

    def summary(self):
        total = self.n_pass + self.n_fail
        status = "OK" if self.n_fail == 0 else "FAIL"
        print(f"== {self.name}: {self.n_pass}/{total} passed  [{status}]")
        if self.failures:
            for f in self.failures:
                print(f"     failed: {f}")
        return self.n_fail


def diag_basis_A(l):
    """Diagonal superlattice matrix ``basis_A`` for an ``l[0] x l[1] x ...`` cluster of crystal cells."""
    return [[int(l[i]) if i == j else 0 for j in range(len(l))] for i in range(len(l))]


def make_rng(seed=0):
    return np.random.default_rng(seed)


# NumPy 2 renamed trapz -> trapezoid (the old spelling still works but is deprecated). The image
# tracks its base distro's NumPy, which crossed that boundary at Ubuntu 26.04, so bind whichever
# this image has rather than pinning the suite to one side of the rename.
trapezoid = getattr(np, "trapezoid", None) or np.trapz


# --------------------------------------------------------------------------------------
# model-building helper (shared by the LSW / GLSW / MC tests)
# --------------------------------------------------------------------------------------
def add_xyz_shell(model, latt, offsets, J, sub_src=0, sub_dst=0):
    """Add one bond shell of XYZ exchange over a magnetic cell.

    ``offsets`` are neighbor displacements in crystal-basis steps (raw coords are passed to
    both ``r2superlattice`` and ``coor2site`` -- they wrap). Each unordered bond is emitted
    once per site; ``simplify()`` merges duplicates.  ``J`` is an ``sptk.Vec3``.
    """
    for site_i in range(latt.total_sites()):
        coor_i, sub_i = latt.site2coor(site=site_i)
        if sub_i != sub_src:
            continue
        _, rti = latt.r2superlattice(coor=coor_i)
        for off in offsets:
            coor_j = [coor_i[d] + off[d] for d in range(len(off))]
            _, rtj = latt.r2superlattice(coor=coor_j)
            site_j = latt.coor2site(coor=coor_j, sub=sub_dst)
            model.add_2spin_XYZ(J=J, site_i=site_i, site_j=site_j, rtilde_i=rti, rtilde_j=rtj)
