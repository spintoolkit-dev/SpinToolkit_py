#!/usr/bin/env bash
# run_all_tests.sh -- run the SpinToolkit_py test suite inside the container.
#
# Portable and self-contained: autodetects podman (else docker), mounts this tests/ folder,
# and runs run_tests.py inside the image.  The image tag is configurable so this doubles as a
# regression gate for a NEW image version -- point it at the new tag and everything must stay
# green.
#
# Usage:
#   bash run_all_tests.sh                          # default image spintoolkit:1.6.2, all tests
#   bash run_all_tests.sh spintoolkit:1.7.0        # check a new image build
#   bash run_all_tests.sh spintoolkit:1.6.2 test_linear_algebra test_lsw   # a subset
#   SPINTOOLKIT_IMAGE=localhost/spintoolkit:1.6.2 bash run_all_tests.sh     # tag via env var
#   ENGINE=docker bash run_all_tests.sh            # force the container engine
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- image tag: $1 (unless it names a test module) or $SPINTOOLKIT_IMAGE, else default ---
# Test module names always start with "test_" (run_tests.py globs test_*.py), so a first arg
# that is not "test_*" is taken as the image tag; everything else is a test-module subset list.
DEFAULT_IMAGE="spintoolkit:1.6.2"
IMAGE="${SPINTOOLKIT_IMAGE:-$DEFAULT_IMAGE}"
if [[ $# -ge 1 && "$1" != test_* ]]; then
  IMAGE="$1"; shift
fi
TESTS=("$@")   # optional list of test module names to pass through to run_tests.py

# --- engine: $ENGINE override, else podman -> docker ---
engine="${ENGINE:-}"
if [[ -z "$engine" ]]; then
  if   command -v podman >/dev/null 2>&1; then engine=podman
  elif command -v docker >/dev/null 2>&1; then engine=docker
  else echo "run_all_tests.sh: neither podman nor docker found on PATH" >&2; exit 127; fi
fi

# --- SELinux relabel only on Linux (drop ':z' on macOS/Windows) ---
zlabel=""
[[ "$(uname -s)" == "Linux" ]] && zlabel=":z"

threads="${OMP_NUM_THREADS:-$(nproc 2>/dev/null || echo 4)}"

echo "engine=$engine  image=$IMAGE  threads=$threads"
# NOTE: ${TESTS[@]+"${TESTS[@]}"} (not "${TESTS[@]}") so an empty array does not trip
# `set -u` on bash < 4.4 (e.g. macOS's stock /bin/bash 3.2) for the no-subset invocations.
exec "$engine" run --rm \
  -v "${SCRIPT_DIR}:/work${zlabel}" -w /work \
  -e OMP_NUM_THREADS="$threads" \
  "$IMAGE" python3 run_tests.py ${TESTS[@]+"${TESTS[@]}"}
