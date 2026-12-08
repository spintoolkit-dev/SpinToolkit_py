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
untagged="$(cd "$ROOT" && grep -nE '/spintoolkit($|[^:A-Za-z0-9_.-])' "${DOCS[@]}" || true)"
if [[ -n "$untagged" ]]; then
  { echo "doc_image_tag.sh: image references without a tag (they would pull latest):"
    printf '%s\n' "$untagged" | sed 's/^/  /'; } >&2
  exit 1
fi
# The short name with no tag is refused too, but only as an image operand. Each line (backslash continuations joined)
# is split into words, every shell separator (; | && || ( ) $( and the backtick) its own word even when glued. A
# container command starts at `docker|podman [GLOBAL OPTIONS] [container|image] run|pull|create|tag` or
# `apptainer|singularity pull|run|exec|shell|build`; its options are skipped with the value of each option that takes
# one (VALUE_OPTS), and the first remaining word is its image (for `tag`, the first two). A `spintoolkit` or
# `<path>/spintoolkit` image there must carry a tag; the container's own arguments after it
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
untagged="$(cd "$ROOT" && awk -v VALUE_OPTS="$VALUE_OPTS" -v GLOBAL_OPTS="$GLOBAL_OPTS" '
  BEGIN {
    n = split(VALUE_OPTS, o, /[[:space:]]+/); for (i = 1; i <= n; i++) if (o[i] != "") val[o[i]] = 1
    n = split(GLOBAL_OPTS, o, /[[:space:]]+/); for (i = 1; i <= n; i++) if (o[i] != "") gval[o[i]] = 1
  }
  FNR == 1 { buf = "" }
  {
    if (buf == "") start = FNR
    s = $0; cont = (s ~ /\\[[:space:]]*$/); sub(/\\[[:space:]]*$/, "", s); buf = buf " " s
    if (cont) next
    gsub(/\$\(|&&|\|\||[;|()`]/, " ; ", buf)
    n = split(buf, w, /[[:space:]]+/)
    for (i = 1; i <= n + 3; i++) { v[i] = (i <= n) ? w[i] : ""; gsub(/^["'"'"']+|["'"'"']+$/, "", v[i]) }
    left = 0
    for (i = 1; i <= n; i++) {
      if (v[i] == "docker" || v[i] == "podman") {
        j = i + 1
        while (v[j] ~ /^-/) { if (v[j] !~ /=/ && (v[j] in gval)) j++; j++ }
        if (v[j] == "container" || v[j] == "image") j++
        if (v[j] ~ /^(run|pull|create|tag)$/) { left = (v[j] == "tag") ? 2 : 1; i = j; continue }
      }
      if ((v[i] == "apptainer" || v[i] == "singularity") && v[i + 1] ~ /^(pull|run|exec|shell|build)$/) {
        left = 1; i++; continue
      }
      if (v[i] == ";") { left = 0; continue }
      if (!left || v[i] == "") continue
      if (v[i] ~ /^-/) { if (v[i] !~ /=/ && (v[i] in val)) i++; continue }
      u = v[i]; sub(/^docker:\/\//, "", u); left--
      if (u ~ /^([^[:space:]]*\/)?spintoolkit:?$/) print FILENAME ":" start ": " v[i]
    }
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
