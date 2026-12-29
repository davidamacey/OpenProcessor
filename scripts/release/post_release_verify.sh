#!/bin/bash
# =============================================================================
# post_release_verify.sh - the checklist's "Post-release verification", scripted
# =============================================================================
# Usage: scripts/release/post_release_verify.sh --version vX.Y.Z [--repo OWNER/NAME]
#                                               [--lock PATH] [--namespace NAME] [--promoted]
#
#   --version    release tag (required)
#   --repo       GitHub repository (default: gh repo view, else the installer's OP_GH_REPO default)
#   --lock       the committed images.lock of the release (default: images.lock)
#   --namespace  Docker Hub namespace (default: build_and_publish.sh's OP_IMAGE_NAMESPACE default)
#   --promoted   run after build_and_publish.sh --promote: also check that :latest is the released image
#
# Checks, printing PASS or FAIL for each:
#   1. the GitHub release exists, is not a draft and has 4 assets;
#   2. setup-openprocessor.sh and SHA256SUMS download and verify;
#   3. the installer --dry-run into a scratch --dir succeeds;
#   4. the api and cropwright digests pulled from the registry equal their images.lock lines;
#   5. every published image (the "build" rows of scripts/lib/image_keys.sh, the table
#      build_and_publish.sh uses) exists at the version, and with --promoted its :latest has the
#      digest of its images.lock line.
# Exits 1 on any FAIL, 2 on a usage error. Touches no running stack; scratch files live in a
# mktemp dir that is removed on exit. Needs gh, curl, jq, docker (with buildx).
# =============================================================================
set -uo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../lib/image_keys.sh
source "${SRC}/scripts/lib/image_keys.sh"

VERSION=""
REPO=""
LOCK="images.lock"
NAMESPACE=""
PROMOTED=false

usage() { awk '/^# ====/ { n++; next } n == 2 { sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"; }
die() {
    echo "post_release_verify: $*" >&2; exit 2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --version)
            VERSION="${2:?--version needs vX.Y.Z}"; shift 2
            ;;
        --repo)
            REPO="${2:?--repo needs OWNER/NAME}"; shift 2
            ;;
        --lock)
            LOCK="${2:?--lock needs a path}"; shift 2
            ;;
        --namespace)
            NAMESPACE="${2:?--namespace needs a name}"; shift 2
            ;;
        --promoted)
            PROMOTED=true; shift
            ;;
        -h | --help)
            usage; exit 0
            ;;
        *) die "unknown argument: $1 (see --help)" ;;
    esac
done

[[ -n "$VERSION" ]] || die "--version vX.Y.Z is required"
[[ "$VERSION" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "version '$VERSION' is not vX.Y.Z"
[[ -f "$LOCK" ]] || die "no images.lock at $LOCK"
TAG="${VERSION#v}"

# The namespace and repo defaults come from the scripts that own them, not from a copy here.
if [[ -z "$NAMESPACE" ]]; then
    # shellcheck disable=SC2016  # the pattern matches a literal ${...} in the other script
    NAMESPACE="$(sed -n 's/^OP_IMAGE_NAMESPACE="\${OP_IMAGE_NAMESPACE:-\([^}]*\)}"$/\1/p' \
        "${SRC}/scripts/release/build_and_publish.sh" | head -1)"
    [[ -n "$NAMESPACE" ]] || die "cannot read the default namespace; pass --namespace"
fi
if [[ -z "$REPO" ]]; then
    REPO="$(timeout 30 gh repo view --json nameWithOwner --jq .nameWithOwner 2> /dev/null || true)"
    [[ -n "$REPO" ]] || REPO="$(sed -n 's/^#   OP_GH_REPO .*(default \([^)]*\))$/\1/p' "${SRC}/setup-openprocessor.sh" | head -1)"
    [[ -n "$REPO" ]] || die "cannot work out the repository; pass --repo"
fi

D="$(mktemp -d)"
trap 'rm -rf "$D"' EXIT
fail=0
res() {
    if [[ "$1" == 0 ]]; then echo "PASS $2"; else
        echo "FAIL $2"
        fail=1
    fi
}

echo "post_release_verify: $REPO $VERSION namespace=$NAMESPACE lock=$LOCK"

# 1. the release: 4 assets, not a draft
if j="$(timeout 60 gh release view "$VERSION" --repo "$REPO" --json assets,isDraft 2>&1)"; then
    if [[ "$(jq '.assets | length' <<< "$j")" == 4 && "$(jq .isDraft <<< "$j")" == false ]]; then
        res 0 "release has 4 assets, not draft"
    else
        res 1 "release has 4 assets, not draft"
    fi
else
    echo "$j" >&2
    res 1 "release has 4 assets, not draft"
fi

# 2 and 3. installer and checksums, then the installer's dry run
base="https://github.com/${REPO}/releases/download/${VERSION}"
if timeout 120 curl -fsSL -o "$D/setup-openprocessor.sh" "$base/setup-openprocessor.sh" \
    && timeout 120 curl -fsSL -o "$D/SHA256SUMS" "$base/SHA256SUMS"; then
    sums="$(cd "$D" && sha256sum --check --ignore-missing SHA256SUMS 2> /dev/null || true)"
    grep -q 'setup-openprocessor.sh: OK' <<< "$sums"
    res $? "installer matches SHA256SUMS"
    timeout 600 bash "$D/setup-openprocessor.sh" --version "$VERSION" --dry-run --dir "$D/op-verify" > "$D/dry.log" 2>&1
    res $? "installer --dry-run"
else
    res 1 "download installer and SHA256SUMS"
fi

# 4. the api and cropwright digests equal their images.lock lines
lockref() { sed -n "s/^$1=//p" "$LOCK" | head -1; }
for key in api cropwright; do
    image="$(image_key_field "$key" image)"
    want="$(lockref "$key")"
    want="${want##*@}"
    if [[ -n "$want" ]] && timeout 900 docker pull -q "${NAMESPACE}/${image}:${TAG}" > /dev/null 2>&1; then
        digests="$(docker image inspect "${NAMESPACE}/${image}:${TAG}" --format '{{range .RepoDigests}}{{println .}}{{end}}' || true)"
        grep -q -F "$want" <<< "$digests"
        res $? "${image}:${TAG} digest equals images.lock ${key}"
    else
        res 1 "${image}:${TAG} pull / lock entry '${key}'"
    fi
done

# 5. every published image at the version and, once promoted, at latest
n=0
for key in $(image_keys build); do
    image="$(image_key_field "$key" image)"
    timeout 120 docker buildx imagetools inspect "${NAMESPACE}/${image}:${TAG}" > /dev/null 2>&1
    res $? "hub ${image}:${TAG}"
    if [[ "$PROMOTED" == true ]]; then
        want="$(lockref "$key")"
        want="${want##*@}"
        found="$(timeout 120 docker buildx imagetools inspect "${NAMESPACE}/${image}:latest" \
            --format '{{.Manifest.Digest}}' 2> /dev/null)"
        [[ -n "$want" && "$found" == "$want" ]]
        res $? "hub ${image}:latest is the released image"
    fi
    n=$((n + 1))
done

if [[ "$fail" != 0 ]]; then
    echo "post_release_verify FAILED"
    exit 1
fi
echo "post_release_verify OK: ${n} images at ${TAG}$([[ "$PROMOTED" == false ]] || echo ' and latest')"
