"""Test driver for the installed SpinToolkit package.

Discovers every ``test_*.py`` in this directory and runs each **as its own subprocess**, so a
hard crash in one module (a C++ ``assert``/``abort`` or a segfault -- which a broken or older
image can trigger, and which a Python ``try/except`` cannot catch) is contained to that module
and reported as CRASH, while the remaining modules still run and a summary is still produced.
Each module prints ``[PASS]/[FAIL]`` lines and a ``== name: P/T passed`` line, and exits with its
failed-check count; the driver parses that, aggregates, and exits non-zero if anything failed.

Run a subset by naming modules:  ``python3 run_tests.py test_linear_algebra``.
Use this driver directly with a wheel, or use ``run_all_tests.sh`` to run it in a container.
"""
import glob
import os
import re
import subprocess
import sys

import spintoolkit as sptk

HERE = os.path.dirname(os.path.abspath(__file__))
SUMMARY_RE = re.compile(r"==\s+\S+:\s+(\d+)/(\d+)\s+passed")


def discover():
    files = sorted(glob.glob(os.path.join(HERE, "test_*.py")))
    return [os.path.splitext(os.path.basename(f))[0] for f in files]


def run_module(name):
    """Run one test_*.py in a fresh process. Returns (name, n_fail, status).

    n_fail is None when the module crashed before printing its summary (count unknown).
    """
    path = os.path.join(HERE, name + ".py")
    if not os.path.exists(path):
        print(f"  [ERROR] no such module file: {path}")
        return name, None, "MISSING"
    proc = subprocess.run([sys.executable, path], cwd=HERE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True)
    print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n")

    last = None
    for line in proc.stdout.splitlines():
        m = SUMMARY_RE.search(line)
        if m:
            last = m
    rc = proc.returncode
    if rc < 0:  # killed by a signal (SIGABRT from assert(), SIGSEGV, ...)
        return name, None, f"CRASH(sig {-rc})"
    if last is not None:
        passed, total = int(last.group(1)), int(last.group(2))
        n_fail = total - passed
        # a clean OK requires BOTH an all-passing summary AND a zero exit code; a module that
        # prints "all passed" but then exits non-zero is still a failure.
        return name, n_fail, ("OK" if (n_fail == 0 and rc == 0) else "FAIL")
    # A valid module always prints a "== name: P/T passed" summary. Its absence means the checks
    # never ran (missing __main__ guard, a native exit(), an early import error), so this is an
    # error regardless of the exit code -- never a silent OK.
    return name, None, ("NO-SUMMARY" if rc == 0 else f"CRASH(rc {rc})")


def main(argv):
    # banner: report the library version (do NOT hard-assert a tag, so this works on any image)
    try:
        sptk.print_system_info()
    except Exception:  # noqa: BLE001
        pass

    requested = argv[1:]
    modules = requested if requested else discover()

    print("\n" + "=" * 72)
    print(f"Running {len(modules)} test module(s): {', '.join(modules)}")
    print("=" * 72)

    results = [run_module(name) for name in modules]

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    total_fail = 0
    bad_modules = []
    for name, n_fail, status in results:
        shown = "?" if n_fail is None else n_fail
        print(f"  {name:<24} {status:<12} ({shown} failed)")
        if n_fail:
            total_fail += n_fail
        if status != "OK":  # ANY non-OK status fails the run (crash, missing summary, or FAIL)
            bad_modules.append(name)
    print("-" * 72)
    if not bad_modules:
        print("  ALL PASSED")
    else:
        parts = []
        if total_fail:
            parts.append(f"{total_fail} CHECK(S) FAILED")
        parts.append(f"{len(bad_modules)} MODULE(S) NOT OK: {', '.join(bad_modules)}")
        print("  " + "; ".join(parts))
    print("=" * 72)
    return 0 if not bad_modules else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
