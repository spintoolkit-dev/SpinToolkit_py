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
export LC_ALL=C  # Image names and shell delimiters are ASCII, even in Unicode Markdown.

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

# Every image reference is taken whole and verbatim (up to whitespace, a quote, a backtick, a bracket or a shell
# separator character ; | &, none of which a tag can hold), so a malformed
# tag such as `1.7.0+dev`, a sentence's full stop glued to the tag, or another repository is seen and refused rather
# than guessed away. Allowed: the published image ghcr.io/spintoolkit-dev/spintoolkit:TAG (also as docker://...), which
# CI pulls, and the short local tag spintoolkit:TAG the instructions create from it.
PATTERN="[^][:space:]\`\"'<>();|&[]*spintoolkit:[^][:space:]\`\"'<>();|&[]*"   # an empty tag too: refused below
ALLOWED='^((docker://)?ghcr\.io/spintoolkit-dev/)?spintoolkit:[^/:]+$'   # docker:// only with the full GHCR path
for p in "${paths[@]}"; do
  grep -qE "$PATTERN" "$p" || { echo "doc_image_tag.sh: no 'spintoolkit:<tag>' in ${p#"$ROOT"/}" >&2; exit 1; }
done
# An image path with no tag (`.../spintoolkit` alone) pulls `latest`: refused as well.
untagged="$(cd "$ROOT" && awk '{
  text = $0
  # A web link can end in /spintoolkit/. Keep any image elsewhere on the same line.
  gsub(/https?:\/\/[^][[:space:]<>()`";|]+/, "", text)
  if (text ~ /\/spintoolkit($|[^:A-Za-z0-9_.-])/) print FILENAME ":" FNR ":" $0
}' "${DOCS[@]}")"
if [[ -n "$untagged" ]]; then
  { echo "doc_image_tag.sh: image references without a tag (they would pull latest):"
    printf '%s\n' "$untagged" | sed 's/^/  /'; } >&2
  exit 1
fi
# The short name with no tag is refused too, but only as an image operand. Each line (backslash continuations joined)
# is read as shell words: quotes group a word, and unquoted ; | && ( ) separate commands. A command substitution
# $(...) or `...` (markdown inline code too) is checked as a command of its own and stays a word in its place, so
# "$(pwd):/work" is one argument. A container command starts at `docker|podman [GLOBAL OPTIONS] [container|image]
# run|pull|create|tag` or `apptainer|singularity pull|run|exec|shell|build`; its options are skipped with the value of
# each option that takes one (VALUE_OPTS), and the first remaining word is its image (for `tag`, the first two). A
# `spintoolkit` or `<path>/spintoolkit` image there must carry a tag; the container's own arguments after it
# (`python3 -c "import spintoolkit"`) are not images.
VALUE_OPTS="-a --attach --add-host --annotation --arch --authfile --blkio-weight --blkio-weight-device -c --cap-add
  --cap-drop --cert-dir --cgroup-parent --cgroupns --cidfile --conmon-pidfile --cpu-period --cpu-quota --cpu-shares
  --cpus --cpuset-cpus --cpuset-mems --creds --decryption-key --detach-keys --device --device-cgroup-rule
  --device-read-bps --device-read-iops --device-write-bps --device-write-iops --dns --dns-option --dns-search
  --domainname -e --entrypoint --env --env-file --expose --gidmap --gpus --group-add -h --health-cmd
  --health-interval --health-retries --health-start-period --health-timeout --hostname --ip --ip6 --ipc --isolation
  -l --label --label-file --link --log-driver --log-opt -m --mac-address --memory --memory-reservation --memory-swap
  --memory-swappiness --mount --name --network --net --network-alias --oom-score-adj --os -p --pid --pids-limit
  --platform --pod --publish --pull --restart --runtime --secret --security-opt --shm-size --stop-signal
  --stop-timeout --storage-opt --sysctl --tmpfs --tz -u --uidmap --ulimit --umask --user --userns --uts -v
  --variant --volume --volume-driver --volumes-from -w --workdir
  -B --bind -H --home -o --overlay --pwd --app --network-args --security -S --scratch -W --build-arg --section --dir
  --library"
GLOBAL_OPTS="--config --context -H --host --log-level --tlscacert --tlscert --tlskey --cgroup-manager --conmon
  --connection --events-backend --hooks-dir --identity --imagestore --module --network-cmd-path --network-config-dir
  --root --runroot --runtime-flag --ssh --storage-driver --storage-opt --tmpdir --url --volumepath"
untagged="$(cd "$ROOT" && VALUE_OPTS="$VALUE_OPTS" GLOBAL_OPTS="$GLOBAL_OPTS" awk '
  BEGIN {
    n = split(ENVIRON["VALUE_OPTS"], o, /[[:space:]]+/); for (i = 1; i <= n; i++) if (o[i] != "") val[o[i]] = 1
    n = split(ENVIRON["GLOBAL_OPTS"], o, /[[:space:]]+/); for (i = 1; i <= n; i++) if (o[i] != "") gval[o[i]] = 1
  }
  function flush() { if (has) tok[++nt] = cur; cur = ""; has = 0 }
  function words(line,   c, ch, q) {   # shell words into tok[1..nt]; ";" stands for every separator
    nt = 0; cur = ""; has = 0; q = ""
    for (c = 1; c <= length(line); c++) {
      ch = substr(line, c, 1)
      if (q != "") { if (ch == q) q = ""; else cur = cur ch; continue }
      if (ch == "\"" || ch == "'"'"'") { q = ch; has = 1; continue }
      if (ch ~ /[[:space:]]/) { flush(); continue }
      if (ch ~ /[;|()]/) { flush(); tok[++nt] = ";"; continue }
      if (ch == "&" && substr(line, c + 1, 1) == "&") { flush(); tok[++nt] = ";"; c++; continue }
      cur = cur ch; has = 1
    }
    flush(); tok[nt + 1] = ""; tok[nt + 2] = ""; tok[nt + 3] = ""
  }
  function check(line,   i, j, left, u) {
    words(line); left = 0
    for (i = 1; i <= nt; i++) {
      if (tok[i] == "docker" || tok[i] == "podman") {
        j = i + 1
        while (tok[j] ~ /^-/) { if (tok[j] !~ /=/ && (tok[j] in gval)) j++; j++ }
        if (tok[j] == "container" || tok[j] == "image") j++
        if (tok[j] ~ /^(run|pull|create|tag)$/) { left = (tok[j] == "tag") ? 2 : 1; i = j; continue }
      }
      if ((tok[i] == "apptainer" || tok[i] == "singularity") && tok[i + 1] ~ /^(pull|run|exec|shell|build)$/) {
        left = 1; i++; continue
      }
      if (tok[i] == ";") { left = 0; continue }
      if (!left) continue
      if (tok[i] ~ /^-/) { if (tok[i] !~ /=/ && (tok[i] in val)) i++; continue }
      u = tok[i]; sub(/^docker:\/\//, "", u); left--
      if (u ~ /^([^[:space:]]*\/)?spintoolkit:?$/) print FILENAME ":" start ": " tok[i]
    }
  }
  FNR == 1 { buf = "" }
  {
    if (buf == "") start = FNR
    s = $0; cont = (s ~ /\\[[:space:]]*$/); sub(/\\[[:space:]]*$/, "", s); buf = buf " " s
    if (cont) next
    while (match(buf, /\$\([^()]*\)|`[^`]*`/)) {   # innermost substitution or inline code first
      inner = substr(buf, RSTART, RLENGTH); sub(/^(\$\(|`)/, "", inner); sub(/(\)|`)$/, "", inner)
      check(inner)
      buf = substr(buf, 1, RSTART - 1) "SUBST" substr(buf, RSTART + RLENGTH)
    }
    check(buf)
    buf = ""
  }' "${DOCS[@]}")"
if [[ -n "$untagged" ]]; then
  { echo "doc_image_tag.sh: container commands whose image has no tag (they would use latest):"
    printf '%s\n' "$untagged" | sed 's/^/  /'; } >&2
  exit 1
fi
# `NAME:/path` (a volume or directory mounted at /path) is no image: a tag cannot start with a slash
refs="$(grep -ohE "$PATTERN" "${paths[@]}" | grep -v 'spintoolkit:/' | sort -u || true)"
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
