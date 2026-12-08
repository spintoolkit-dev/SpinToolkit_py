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
#   bash tests/doc_image_tag.sh                              # -> 1.7.0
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

# Every image reference is taken whole and verbatim (up to whitespace, a quote, a backtick or a bracket), so a malformed
# tag such as `1.7.0+dev`, a sentence's full stop glued to the tag, or another repository is seen and refused rather
# than guessed away. Allowed: the published image ghcr.io/spintoolkit-dev/spintoolkit:TAG (also as docker://...), which
# CI pulls, and the short local tag spintoolkit:TAG the instructions create from it.
PATTERN="[^][:space:]\`\"'<>()[]*spintoolkit:[^][:space:]\`\"'<>()[]+"
ALLOWED='^((docker://)?ghcr\.io/spintoolkit-dev/)?spintoolkit:[^/:]+$'   # docker:// only with the full GHCR path
for p in "${paths[@]}"; do
  grep -qE "$PATTERN" "$p" || { echo "doc_image_tag.sh: no 'spintoolkit:<tag>' in ${p#"$ROOT"/}" >&2; exit 1; }
done
# An image path with no tag (`.../spintoolkit` alone) pulls `latest`: refused as well.
untagged="$(cd "$ROOT" && grep -nE '/spintoolkit($|[^:A-Za-z0-9_.-])' "${DOCS[@]}" || true)"
if [[ -n "$untagged" ]]; then
  { echo "doc_image_tag.sh: image references without a tag (they would pull latest):"
    printf '%s\n' "$untagged" | sed 's/^/  /'; } >&2
  exit 1
fi
# The short name with no tag is refused too, but only as an image operand: in each container command (backslash
# continuations joined), the first whitespace-separated `spintoolkit[:TAG]` or `<path>/spintoolkit[:TAG]`, other than the
# value of --name or --hostname, is the image (for `tag`, both images) and must carry a tag; the container's command
# after it (or after an Apptainer .sif file) is not scanned, so `python3 -c "import spintoolkit"` there is no image.
untagged="$(cd "$ROOT" && awk '
  FNR == 1 { buf = "" }
  {
    if (buf == "") start = FNR
    s = $0; cont = (s ~ /\\[[:space:]]*$/); sub(/\\[[:space:]]*$/, "", s); buf = buf " " s
    if (cont) next
    if (buf ~ /(docker|podman)[[:space:]]+((container|image)[[:space:]]+)?(run|pull|create|tag)[[:space:]]|apptainer[[:space:]]+(pull|run|exec|shell|build)[[:space:]]/) {
      n = split(buf, w, /[[:space:]]+/); prev = ""; both = (buf ~ /(docker|podman)[[:space:]]+(image[[:space:]]+)?tag[[:space:]]/)   # tag SOURCE TARGET
      for (i = 1; i <= n; i++) {
        t = w[i]; gsub(/^[`"'"'"']+|[`"'"'"']+$/, "", t)
        if (prev != "--name" && prev != "--hostname") {
          u = t; sub(/^docker:\/\//, "", u)
          if (u ~ /\.sif$/) break
          if (u ~ /^([^[:space:]]*\/)?spintoolkit(:[^\/]*)?$/) {
            if (u ~ /spintoolkit$/) { print FILENAME ":" start ": " t; break }
            if (!both) break
          }
        }
        prev = t
      }
    }
    buf = ""
  }' "${DOCS[@]}")"
if [[ -n "$untagged" ]]; then
  { echo "doc_image_tag.sh: container commands whose image has no tag (they would use latest):"
    printf '%s\n' "$untagged" | sed 's/^/  /'; } >&2
  exit 1
fi
refs="$(grep -ohE "$PATTERN" "${paths[@]}" | sort -u || true)"
bad="$(printf '%s\n' "$refs" | grep -vE "$ALLOWED" | grep . || true)"
if [[ -n "$bad" ]]; then
  {
    echo "doc_image_tag.sh: image references other than ghcr.io/spintoolkit-dev/spintoolkit:TAG or spintoolkit:TAG:"
    printf '%s\n' "$bad" | while IFS= read -r r; do (cd "$ROOT" && grep -nF -- "$r" "${DOCS[@]}" | sed 's/^/  /'); done
  } >&2
  exit 1
fi
tags="$(printf '%s\n' "$refs" | sed 's/.*spintoolkit://' | sort -u)"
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
if [[ ! "$tags" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "doc_image_tag.sh: the instructions advertise '$tags', which is not a release version." >&2
  echo "  Setup instructions must name a published X.Y.Z tag so a reader gets a reproducible image." >&2
  exit 1
fi

printf '%s\n' "$tags"
