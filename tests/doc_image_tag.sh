#!/usr/bin/env bash
# doc_image_tag.sh -- print the one image tag this repo's setup instructions tell users to pull.
#
# CI runs the test suite against whatever this prints, so a green build means "everything checked
# in works with the image a new user is actually told to download" -- not merely "it works with
# whatever happened to be on the maintainer's machine". Releasing is then one checkable edit:
# bump the tag in the instruction files, and CI proves the result works.
#
# Fails, loudly and with file:line, if those files disagree with each other -- the drift that
# otherwise surfaces as a user filing "the tutorial raises TypeError".
#
#   bash tests/doc_image_tag.sh                              # -> 1.6.2
#   bash tests/run_all_tests.sh "ghcr.io/spintoolkit-dev/spintoolkit:$(bash tests/doc_image_tag.sh)"
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Only the files that tell a reader WHICH IMAGE TO RUN. CHANGELOG.md lists historical versions and
# tests/README.md uses illustrative tags; neither is an instruction, so neither is scanned.
DOCS=(README.md GETTING_STARTED.md CONTAINER_REF.md)

paths=()
for f in "${DOCS[@]}"; do
  if [[ ! -f "$ROOT/$f" ]]; then
    echo "doc_image_tag.sh: expected instruction file $f is missing" >&2
    exit 1
  fi
  paths+=("$ROOT/$f")
done

# Matches both spellings the docs use: bare `spintoolkit:TAG` and `ghcr.io/<org>/spintoolkit:TAG`.
PATTERN='spintoolkit:[A-Za-z0-9._-]+'
tags="$(grep -ohE "$PATTERN" "${paths[@]}" | sed 's/^spintoolkit://' | sort -u || true)"
n_tags="$(printf '%s' "$tags" | grep -c . || true)"

if [[ "$n_tags" -eq 0 ]]; then
  echo "doc_image_tag.sh: no 'spintoolkit:<tag>' found in ${DOCS[*]}" >&2
  exit 1
fi

if [[ "$n_tags" -gt 1 ]]; then
  {
    echo "doc_image_tag.sh: the setup instructions name more than one image tag:"
    printf '  %s\n' $tags
    echo
    echo "They must agree -- a reader follows one of these files, not all three. Occurrences:"
    (cd "$ROOT" && grep -nE "$PATTERN" "${DOCS[@]}" | sed 's/^/  /')
  } >&2
  exit 1
fi

# A published release, not a moving target: `latest` is a preview that is rebuilt in place (and is
# not even among the published tags), so instructions pointing at it are not reproducible and CI
# could not pull a known-good image. Relax this if a stable floating tag is ever published.
if [[ ! "$tags" =~ ^[0-9]+(\.[0-9]+)*$ ]]; then
  echo "doc_image_tag.sh: the instructions advertise '$tags', which is not a release version." >&2
  echo "  Setup instructions must name a published X.Y.Z tag so a reader gets a reproducible image." >&2
  exit 1
fi

printf '%s\n' "$tags"
