"""In-container test driver for the SpinToolkit_py test suite.

Discovers every ``test_*.py`` in this directory, runs its ``main()`` (which returns the number
of failed checks), aggregates the results, prints a summary table, and exits non-zero if any
check failed.  Run a subset by naming modules:  ``python3 run_tests.py test_linear_algebra``.

This runs *inside* the container.  Use ``run_all_tests.sh`` from the host to launch it.
"""
import glob
import importlib
import os
import sys
import traceback

import spintoolkit_py as sptk

HERE = os.path.dirname(os.path.abspath(__file__))


def discover():
    files = sorted(glob.glob(os.path.join(HERE, "test_*.py")))
    return [os.path.splitext(os.path.basename(f))[0] for f in files]


def main(argv):
    sys.path.insert(0, HERE)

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

    results = []  # (module, n_fail, crashed)
    for name in modules:
        print(f"\n### {name}")
        try:
            mod = importlib.import_module(name)
        except Exception:  # noqa: BLE001
            print(f"  [ERROR] could not import {name}")
            traceback.print_exc()
            results.append((name, 1, True))
            continue
        try:
            n_fail = mod.main()
            results.append((name, int(n_fail), False))
        except Exception:  # noqa: BLE001
            print(f"  [ERROR] {name}.main() raised")
            traceback.print_exc()
            results.append((name, 1, True))

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    total_fail = 0
    for name, n_fail, crashed in results:
        status = "CRASH" if crashed else ("OK" if n_fail == 0 else "FAIL")
        print(f"  {name:<24} {status:<6} ({n_fail} failed)")
        total_fail += n_fail
    print("-" * 72)
    overall = "ALL PASSED" if total_fail == 0 else f"{total_fail} CHECK(S) FAILED"
    print(f"  {overall}")
    print("=" * 72)
    return 0 if total_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
