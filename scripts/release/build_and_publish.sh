#!/bin/bash
# Local release script for OpenProcessor's published images.
#
# Owner decision (the installer design
# §11.1 item 2): no CI image builds. This script, run by hand on this host
# (or via `make release`), builds every published image with the Docker
# build cache and gates on a Trivy CRITICAL,HIGH scan. What is published is what
# was tested: a build records its image IDs (--record), and --push builds
# nothing, pushes the version tags of those images and writes images.lock (plus
# images.lock.sha256) for the installer to verify against. :latest moves last,
# by --promote, once the published version is verified. images.lock pins every
# image an install can pull: the ones built here and the third-party ones (vLLM,
# MLflow, monitoring), whose upstream tags are resolved to digests at release
# time. Key names come from scripts/lib/image_keys.sh, the same table the
# installer reads.
#
# It never touches release-manifest.txt: that is the installer's file list,
# read by scripts/release/build_deploy_bundle.sh.
#
# Modeled on Cropwright's local multi-arch release scripts, trimmed to
# this project's single-arch (linux/amd64, GPU) image set.
#
# Usage:
#   scripts/release/build_and_publish.sh --dry-run
#   scripts/release/build_and_publish.sh --dry-run --record built-images.tsv   (and record what was built)
#   scripts/release/build_and_publish.sh --retag --record built-images.tsv     (name the record for the release)
#   scripts/release/build_and_publish.sh --push --record built-images.tsv      (publish what was recorded)
#   scripts/release/build_and_publish.sh --push --record built-images.tsv --only api,frame_engine
#   scripts/release/build_and_publish.sh --promote            (point :latest at the digests of images.lock)
#   scripts/release/build_and_publish.sh --third-party-only   (add the third-party keys images.lock lacks)
#   scripts/release/build_and_publish.sh --scan-only   (scan images already built, build nothing)
#   scripts/release/build_and_publish.sh --sizes-only   (size check of images already built)
#   scripts/release/build_and_publish.sh --dry-run --os-refresh 2026-11-24T1500   (pin the OS refresh)
#
# Warm cache, fresh OS packages: every Dockerfile that runs an OS package upgrade declares
# `ARG OS_PACKAGES_REFRESH` before that RUN. A RUN's cache key includes the ARG values declared
# before it, so a new value re-runs the upgrade (and the layers after it) while the layers above
# stay cached. This script passes the UTC date by default, so a security fix published since the
# last build reaches the next release build without --no-cache; --os-refresh pins a value (a
# reproducible rebuild, or a second refresh on the same day).
#
# Every image is built from a clean export of the committed tree (--rev, default HEAD),
# never from the working directory, so untracked local files cannot reach an image.
#
# Exit codes: 0 ok · 1 a gate failed (build/scan/push) · 2 misuse · 3 precondition unmet

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
BOLD='\033[1m'
NC='\033[0m'
log() { echo -e "${BLUE}[release]${NC} $*" >&2; }
ok() { echo -e "${GREEN}[release] OK${NC} $*" >&2; }
warn() { echo -e "${YELLOW}[release] !${NC} $*" >&2; }
err() { echo -e "${RED}${BOLD}[release] X${NC} $*" >&2; }

EXIT_GATE=1
EXIT_MISUSE=2
EXIT_PRECONDITION=3

# ── configuration ────────────────────────────────────────────────────────────

OP_IMAGE_NAMESPACE="${OP_IMAGE_NAMESPACE:-davidamacey}"
DOCKER_BIN="${DOCKER_BIN:-docker}"
TRIVY_BIN="${TRIVY_BIN:-trivy}"
TRIVY_TIMEOUT="${TRIVY_TIMEOUT:-30m}"
# Trivy's own default cache folder (https://trivy.dev/docs/latest/guide/configuration/cache/)
TRIVY_CACHE="${TRIVY_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/trivy}"
RELEASE_JOBS="${RELEASE_JOBS:-5}" # images worked on at a time
ALLOWLIST_FILE="${TRIVY_ALLOWLIST_FILE:-$SCRIPT_DIR/trivy-allowlist.txt}"
LOCK_FILE="${IMAGES_LOCK_FILE:-$REPO_ROOT/images.lock}"
BUDGETS_FILE="${IMAGE_BUDGETS_FILE:-$SCRIPT_DIR/image_budgets.tsv}"
# the size of every image layer measured so far (image_footprint.py --layer-cache)
LAYER_CACHE_FILE="${IMAGE_LAYER_CACHE_FILE:-${XDG_CACHE_HOME:-$HOME/.cache}/openprocessor/image_layers.tsv}"
LOCK_SUMS_FILE="${IMAGES_LOCK_SUMS_FILE:-${LOCK_FILE}.sha256}"
if [[ "$(basename "$LOCK_SUMS_FILE")" == release-manifest.txt || "$(basename "$LOCK_FILE")" == release-manifest.txt ]]; then
    err "release-manifest.txt is the installer's file list; the release script never writes it"
    exit "$EXIT_MISUSE"
fi

# shellcheck source=../lib/image_keys.sh
source "$REPO_ROOT/scripts/lib/image_keys.sh"

# service_key -> "dockerfile|build_context|image_name|target", from the shared table.
# image_name is the repo-local part; the pushed tag is
# "${OP_IMAGE_NAMESPACE}/${image_name}:${VERSION}".
declare -A IMAGE_SPECS=()
for _key in $(image_keys build); do
    # Every image builds from the repo root except the Cropwright frontend, its own build
    # context (frontend/).
    _ctx="."
    [[ "$_key" == cropwright ]] && _ctx="frontend"
    IMAGE_SPECS[$_key]="$(image_key_field "$_key" dockerfile)|${_ctx}|$(image_key_field "$_key" image)|$(image_key_field "$_key" target)"
done
ALL_SERVICES="$(image_keys build | tr '\n' ' ')"
THIRD_PARTY_KEYS="$(image_keys third | tr '\n' ' ')"

# ── args ──────────────────────────────────────────────────────────────────

MODE="" # "dry-run", "retag", "push", "promote", "third-party", "scan" or "sizes"
ONLY=""
VERSION_OVERRIDE=""
ALLOW_DIRTY=false
LOCAL_TAG_SUFFIX=""
BUILD_REV=""                  # --rev; a build takes HEAD without it
RECORD_FILE=""                # --record: written by a build, read by --retag and --push
SCAN_SEVERITY="CRITICAL,HIGH" # the gate: the same severity as the CI image scan (security-scan.yml)
NO_SCAN=false                 # --no-scan: dry-run only, the round scans in a step of its own (--scan-only)
NO_SIZES=false                # --no-sizes: dry-run only, the round checks the sizes in a step of its own (--sizes-only)
REPORT_DIR=""
SCAN_RESULTS=""
OS_REFRESH="" # value of the OS_PACKAGES_REFRESH build arg; default: today (UTC)

usage() {
    cat >&2 << 'EOF'
Usage: build_and_publish.sh (--dry-run|--retag|--push|--promote|--third-party-only|--scan-only|--sizes-only) [--only svc1,svc2] [--version vX.Y.Z]
                             [--namespace NAME] [--allow-dirty] [--local-tag-suffix SUF] [--rev REV]
                             [--scan-severity LIST] [--no-scan] [--no-sizes] [--report-dir DIR] [--scan-results FILE]
                             [--os-refresh VALUE] [--record FILE]

  --dry-run           build + scan every selected image, never push
  --retag             tag the images of --record under their release names; builds, scans and pushes nothing
  --push              tag the images of --record, scan them, push the version tags, resolve third-party digests,
                      write images.lock; builds nothing
  --record FILE       with --dry-run: write `service<TAB>image ID<TAB>commit` of every image built, and hold each
                      as op-local/<image>:<version>-tested. With --retag and --push (required): the images to take;
                      refused unless every selected one is recorded, was built from HEAD and is unchanged
  --promote           point :latest at the images images.lock pins, in the registry (builds, pulls and pushes
                      no layers); refused unless each version tag there still has the digest of its lock line
  --third-party-only  add the third-party keys images.lock lacks (pull, resolve the digest) and rewrite
                      images.lock.sha256; every existing line stays as released; builds, scans and pushes
                      nothing. Use it when a key was added to scripts/lib/image_keys.sh after the release push
  --scan-only         scan the images already built under these tags and namespace; builds and pushes nothing
  --sizes-only        check the sizes of the images already built under these tags and namespace; takes no --only
  --only LIST         comma-separated subset of: api,server,export,ml,segmenter,frame_engine,trainer,library_render,cropwright,postgres
  --version vX.Y.Z    override the VERSION file (must equal it unless --allow-dirty)
  --namespace NAME    override OP_IMAGE_NAMESPACE (default: davidamacey)
  --allow-dirty       skip the VERSION match of --version (local testing only; refused with --push)
  --rev REV           committed revision to build from (default HEAD); never the working tree
  --local-tag-suffix  append -SUF to every local tag, for a throwaway proof build
  --scan-severity L   Trivy severities whose fixable findings fail the gate (default CRITICAL,HIGH, as CI; --push needs CRITICAL)
  --os-refresh VALUE  value of the OS_PACKAGES_REFRESH build arg (default: today's UTC date); a new value
                      re-runs the OS package upgrade in every image despite a warm build cache
  --no-scan           skip the Trivy gate and reports (only with --dry-run: a push always scans)
  --no-sizes          skip the size check (only with --dry-run)
  --report-dir DIR    also write a CRITICAL,HIGH Trivy JSON report per image (never gates)
  --scan-results FILE also write `image key<TAB>0` (passed) or a non-zero number per scanned image

Images are built and scanned side by side, RELEASE_JOBS (environment, default 5) at a time. Trivy unpacks each image it
has not seen under TMPDIR: name a folder with about 60 GB free.

A build of every image (no --only) also checks each image's size against scripts/release/image_budgets.tsv
(scripts/release/image_footprint.py --budgets) and reports an image that has grown past its bar; it never stops
the build (owner, 17 Dec 2026: sizes are cleaned up after the release, as long as no unneeded package goes in).
EOF
}

[[ $# -eq 0 ]] && {
    usage; exit "$EXIT_MISUSE"
}

while (($# > 0)); do
    case "$1" in
        --dry-run)
            MODE="dry-run"; shift
            ;;
        --retag)
            MODE="retag"; shift
            ;;
        --push)
            MODE="push"; shift
            ;;
        --promote)
            MODE="promote"; shift
            ;;
        --third-party-only)
            MODE="third-party"; shift
            ;;
        --scan-only)
            MODE="scan"; shift
            ;;
        --sizes-only)
            MODE="sizes"; shift
            ;;
        --only)
            ONLY="$2"; shift 2
            ;;
        --version)
            VERSION_OVERRIDE="$2"; shift 2
            ;;
        --namespace)
            OP_IMAGE_NAMESPACE="$2"; shift 2
            ;;
        --allow-dirty)
            ALLOW_DIRTY=true; shift
            ;;
        --rev)
            BUILD_REV="$2"; shift 2
            ;;
        --local-tag-suffix)
            LOCAL_TAG_SUFFIX="$2"; shift 2
            ;;
        --scan-severity)
            SCAN_SEVERITY="$2"; shift 2
            ;;
        --no-scan)
            NO_SCAN=true; shift
            ;;
        --no-sizes)
            NO_SIZES=true; shift
            ;;
        --report-dir)
            REPORT_DIR="$2"; shift 2
            ;;
        --scan-results)
            SCAN_RESULTS="$2"; shift 2
            ;;
        --record)
            RECORD_FILE="${2-}"; shift 2
            ;;
        --os-refresh)
            OS_REFRESH="${2-}"
            [[ -n "$OS_REFRESH" ]] || {
                err "--os-refresh needs a non-empty value"; exit "$EXIT_MISUSE"
            }; shift 2
            ;;
        -h | --help)
            usage; exit 0
            ;;
        *)
            err "unknown option: $1"
            usage; exit "$EXIT_MISUSE"
            ;;
    esac
done

[[ -n "$MODE" ]] || {
    err "one of --dry-run, --retag, --push, --promote, --third-party-only, --scan-only or --sizes-only is required"; exit "$EXIT_MISUSE"
}
[[ "$MODE" == third-party && -n "$ONLY" ]] && {
    err "--third-party-only takes no --only: it touches no image of ours"; exit "$EXIT_MISUSE"
}
case "$MODE" in
    retag | push)
        [[ -n "$RECORD_FILE" ]] || {
            err "--$MODE needs --record FILE: it takes the images a build recorded"; exit "$EXIT_MISUSE"
        }
        [[ -z "$OS_REFRESH" && -z "$BUILD_REV" ]] || {
            err "--os-refresh and --rev are build options: --$MODE builds nothing"; exit "$EXIT_MISUSE"
        }
        ;;
    dry-run) ;;
    *)
        [[ -z "$RECORD_FILE" ]] || {
            err "--record goes with --dry-run, --retag or --push"; exit "$EXIT_MISUSE"
        }
        ;;
esac
BUILD_REV="${BUILD_REV:-HEAD}"
OS_REFRESH="${OS_REFRESH:-$(date -u +%Y-%m-%d)}"
# --scan-severity may widen the gate for a push, never drop CRITICAL from it.
if [[ "$MODE" == push && ",${SCAN_SEVERITY}," != *",CRITICAL,"* ]]; then
    err "--push needs CRITICAL in --scan-severity (got '$SCAN_SEVERITY')"
    exit "$EXIT_MISUSE"
fi

if [[ "$MODE" == push && "$ALLOW_DIRTY" == true ]]; then
    err "--push does not take --allow-dirty: a pushed release must pass the clean-worktree and tag gates"
    exit "$EXIT_MISUSE"
fi
if [[ "$NO_SCAN" == true && "$MODE" != dry-run ]]; then
    err "--no-scan is valid only with --dry-run: a push always scans"
    exit "$EXIT_MISUSE"
fi
if [[ "$NO_SIZES" == true && "$MODE" != dry-run ]]; then
    err "--no-sizes is valid only with --dry-run"
    exit "$EXIT_MISUSE"
fi
[[ "$MODE" == sizes && -n "$ONLY" ]] && {
    err "--sizes-only takes no --only: an image is compared with its parent"; exit "$EXIT_MISUSE"
}

if [[ -n "$ONLY" ]]; then
    IFS=',' read -r -a SERVICES <<< "$ONLY"
    for svc in "${SERVICES[@]}"; do
        [[ -n "${IMAGE_SPECS[$svc]:-}" ]] || {
            err "unknown service in --only: $svc"; exit "$EXIT_MISUSE"
        }
    done
else
    read -r -a SERVICES <<< "$ALL_SERVICES"
fi

# ── version / preflight ─────────────────────────────────────────────────────

VERSION_FILE="$REPO_ROOT/VERSION"
[[ -f "$VERSION_FILE" ]] || {
    err "no VERSION file at $VERSION_FILE"; exit "$EXIT_PRECONDITION"
}
FILE_VERSION="$(tr -d '[:space:]' < "$VERSION_FILE")"

if [[ -n "$VERSION_OVERRIDE" ]]; then
    VERSION="${VERSION_OVERRIDE#v}"
    if [[ "$VERSION" != "$FILE_VERSION" && "$ALLOW_DIRTY" != true ]]; then
        err "--version $VERSION_OVERRIDE does not match VERSION file ($FILE_VERSION)"
        exit "$EXIT_GATE"
    fi
else
    VERSION="$FILE_VERSION"
fi

if [[ ! "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    err "VERSION '$VERSION' is not a plain X.Y.Z semver"
    exit "$EXIT_GATE"
fi

if [[ "$MODE" == "push" ]]; then
    if [[ -n "$(git -C "$REPO_ROOT" status --porcelain)" ]]; then
        err "worktree is dirty -- a pushed release must be reproducible from a committed tree"
        exit "$EXIT_GATE"
    fi
    tag="v$VERSION"
    if git -C "$REPO_ROOT" rev-parse "$tag" > /dev/null 2>&1; then
        head_sha="$(git -C "$REPO_ROOT" rev-parse HEAD)"
        tag_sha="$(git -C "$REPO_ROOT" rev-parse "${tag}^{commit}")"
        if [[ "$head_sha" != "$tag_sha" ]]; then
            err "tag $tag exists but does not point at HEAD ($head_sha != $tag_sha)"
            exit "$EXIT_GATE"
        fi
    fi
fi

# The build context is the committed tree at BUILD_REV, never the working directory.
BUILD_COMMIT="$(git -C "$REPO_ROOT" rev-parse --verify --quiet "${BUILD_REV}^{commit}" 2> /dev/null || true)"
if [[ -z "$BUILD_COMMIT" ]]; then
    err "'$BUILD_REV' is not a committed revision; refusing to build"
    exit "$EXIT_GATE"
fi
REVISION="${BUILD_COMMIT:0:7}"
BUILD_DATE="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

log "version=$VERSION namespace=$OP_IMAGE_NAMESPACE mode=$MODE services=${SERVICES[*]}"
[[ "$MODE" != dry-run ]] \
    || log "OS_PACKAGES_REFRESH=$OS_REFRESH (a new value re-runs each image's OS package upgrade)"

command -v "$DOCKER_BIN" > /dev/null 2>&1 || {
    err "$DOCKER_BIN not found"; exit "$EXIT_PRECONDITION"
}

# Only a build needs a build context.
if [[ "$MODE" == dry-run ]]; then
    EXPORT_DIR="$(mktemp -d)"
    trap 'rm -rf "$EXPORT_DIR"' EXIT
    git -C "$REPO_ROOT" archive --format=tar "$BUILD_COMMIT" | tar -x -C "$EXPORT_DIR" \
        || {
            err "could not export $BUILD_REV from the repository"; exit "$EXIT_GATE"
        }
    log "build context: committed tree ${BUILD_COMMIT:0:12} exported to $EXPORT_DIR"
    if [[ -n "$(git -C "$REPO_ROOT" status --porcelain 2> /dev/null)" ]]; then
        warn "worktree has uncommitted or untracked changes; they are NOT in the build context"
    fi
fi

HAVE_TRIVY=true
if [[ "$MODE" != sizes && "$MODE" != retag && "$MODE" != promote ]] && ! command -v "$TRIVY_BIN" > /dev/null 2>&1; then
    if [[ "$MODE" == "push" || "$MODE" == scan ]]; then
        err "$TRIVY_BIN not found: no push and no --scan-only without the scan gate (install trivy)"
        exit "$EXIT_PRECONDITION"
    fi
    warn "$TRIVY_BIN not found -- scan gate skipped (install trivy to enforce it)"
    HAVE_TRIVY=false
fi

# ── trivy allowlist -> ignorefile ───────────────────────────────────────────
# ALLOWLIST_FILE format: one CVE per line, "CVE-XXXX-XXXXX # reason". Blank
# lines and lines starting with # are comments. A CVE with no reason after
# '#' is rejected -- every accepted CVE must record why.

build_trivy_ignorefile() {
    local ignorefile="$1"
    : > "$ignorefile"
    [[ -f "$ALLOWLIST_FILE" ]] || return 0
    local lineno=0
    while IFS= read -r line || [[ -n "$line" ]]; do
        lineno=$((lineno + 1))
        [[ -z "${line// /}" ]] && continue
        [[ "$line" =~ ^[[:space:]]*# ]] && continue
        local cve="${line%%#*}"
        local reason="${line#*#}"
        cve="$(echo "$cve" | tr -d '[:space:]')"
        reason="$(echo "$reason" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
        [[ "$cve" == "$line" ]] && reason=""
        if [[ -z "$reason" ]]; then
            err "$ALLOWLIST_FILE:$lineno: '$cve' has no reason -- every allowlisted CVE needs '# reason'"
            return 1
        fi
        echo "$cve" >> "$ignorefile"
    done < "$ALLOWLIST_FILE"
    return 0
}

# version_tag SVC -> the image's tag of this version
version_tag() {
    local image_name
    IFS='|' read -r _ _ image_name _ <<< "${IMAGE_SPECS[$1]}"
    echo "${OP_IMAGE_NAMESPACE}/${image_name}:${VERSION}${LOCAL_TAG_SUFFIX}"
}

# ── build ────────────────────────────────────────────────────────────────────

# prepare_ffmpeg_base: the local image the root Dockerfile takes ffmpeg from (built without
# libfdk-aac), once before the builds. FFMPEG_BASE_IMAGE names a published one instead.
prepare_ffmpeg_base() {
    local svc
    [[ -z "${FFMPEG_BASE_IMAGE:-}" ]] || return 0
    for svc in "${SERVICES[@]}"; do
        [[ "$(image_key_field "$svc" dockerfile)" != Dockerfile ]] || {
            bash "$SCRIPT_DIR/build_ffmpeg_base.sh" >&2
            return
        }
    done
}

build_image() {
    local svc="$1"
    IFS='|' read -r dockerfile context image_name target <<< "${IMAGE_SPECS[$svc]}"
    local repo="${OP_IMAGE_NAMESPACE}/${image_name}"
    local version_tag
    version_tag="$(version_tag "$svc")"

    # The frontend Dockerfile names its build args VERSION and REVISION (OCI labels); the
    # other Dockerfiles take OP_BUILD_SHA.
    local -a build_args=(--build-arg "OP_BUILD_SHA=${REVISION}")
    [[ "$svc" == cropwright ]] && build_args=(--build-arg "VERSION=${VERSION}" --build-arg "REVISION=${REVISION}")
    # The root Dockerfile's api image serves the About facts: release and build time (OCI labels
    # org.opencontainers.image.version/created beside the revision).
    [[ "$dockerfile" == Dockerfile ]] && build_args+=(--build-arg "OP_BUILD_VERSION=${VERSION}" --build-arg "OP_BUILD_DATE=${BUILD_DATE}")
    build_args+=(--build-arg "OS_PACKAGES_REFRESH=${OS_REFRESH}")
    [[ "$dockerfile" == Dockerfile && -n "${FFMPEG_BASE_IMAGE:-}" ]] \
        && build_args+=(--build-arg "FFMPEG_BASE_IMAGE=${FFMPEG_BASE_IMAGE}")

    local -a target_args=()
    [[ -n "$target" ]] && target_args=(--target "$target")
    # The frontend build reads the generated contracts/ts outside its context: named build context.
    local -a ctx_args=()
    [[ "$svc" == cropwright ]] && ctx_args=(--build-context "contracts=$EXPORT_DIR/contracts")
    # The api image (its op-server-build stage) and the server image embed the retired-variable list and the
    # frame engine its wire contract; the root .dockerignore keeps contracts/ out of the main context:
    # named build context.
    [[ "$svc" == api || "$svc" == server || "$svc" == frame_engine || "$svc" == segmenter ]] && ctx_args=(--build-context "contracts_json=$EXPORT_DIR/contracts/json")

    log "building $svc -> $version_tag (cache on, $dockerfile${target:+ target $target})"
    "$DOCKER_BIN" build \
        --file "$EXPORT_DIR/$dockerfile" \
        "${target_args[@]}" \
        "${ctx_args[@]}" \
        --tag "$version_tag" \
        "${build_args[@]}" \
        --label "org.opencontainers.image.revision=${REVISION}" \
        --label "org.opencontainers.image.version=${VERSION}" \
        "$EXPORT_DIR/$context" || return 1
    ok "built $version_tag"
}

# ── pre-publish audit ───────────────────────────────────────────────────────

# audit_image SVC TAG: the files inside the built image must be tracked in git at BUILD_COMMIT
# and carry no model artifacts (third guard behind the git-tree context and .dockerignore).
audit_image() {
    local svc="$1" tag="$2" dockerfile context target
    IFS='|' read -r dockerfile context _ target <<< "${IMAGE_SPECS[$svc]}"
    local -a target_args=()
    [[ -n "$target" ]] && target_args=(--target "$target")
    log "auditing $svc ($tag) against the committed tree"
    python3 "$SCRIPT_DIR/audit_image_files.py" \
        --image "$tag" \
        --dockerfile "$EXPORT_DIR/$dockerfile" \
        --context "$context" \
        --repo "$REPO_ROOT" \
        --rev "$BUILD_COMMIT" \
        "${target_args[@]}" \
        --docker-bin "$DOCKER_BIN" \
        --allowlist "$SCRIPT_DIR/image_audit_allowlist.txt" || {
            err "image audit failed for $svc; nothing will be pushed"; return 1
        }
    ok "audit clean: $svc"
}

# smoke_cropwright TAG: nginx must accept every config the Cropwright entrypoint can render
# (the entrypoint edits the config at container start, so only the built image shows a bad one).
smoke_cropwright() {
    local tag="$1"
    log "smoke-testing cropwright ($tag): entrypoint render + nginx -t per config variant"
    DOCKER_BIN="$DOCKER_BIN" bash "$SCRIPT_DIR/smoke_cropwright_nginx.sh" "$tag" \
        || {
            err "nginx rejects a Cropwright config variant; nothing will be pushed"; return 1
        }
    ok "smoke clean: cropwright"
}

# build_service SVC: build, audit and smoke-test one image. The images share stages of the root Dockerfile:
# BuildKit joins equal steps of builds that run at the same time (moby/buildkit solver/index.go, "edge collisions").
build_service() {
    local svc="$1" tag rc=0
    tag="$(version_tag "$svc")"
    build_image "$svc" || return 1
    audit_image "$svc" "$tag" || rc=1
    [[ "$svc" != cropwright ]] || smoke_cropwright "$tag" || rc=1
    return "$rc"
}

# ── build record ─────────────────────────────────────────────────────────────
# --record names, per service, the image a build made and the commit it was built from. --retag and
# --push take those images and build nothing: a second build would give other image IDs (the build date
# and the OS package upgrade are part of an image). The recorded images are also held under a tag of
# their own, so that removing the build's tags (the test round's cleanup) does not remove them.

hold_tag() { echo "op-local/$(image_key_field "$1" image):${VERSION}-tested"; }

image_id() { "$DOCKER_BIN" image inspect "$1" --format '{{.Id}}' 2> /dev/null; }

write_record() {
    local svc id rows=""
    for svc in "${SERVICES[@]}"; do
        id="$(image_id "$(version_tag "$svc")")" && "$DOCKER_BIN" tag "$id" "$(hold_tag "$svc")" || {
            err "could not record the image of $svc"; return 1
        }
        rows+="${svc}"$'\t'"${id}"$'\t'"${BUILD_COMMIT}"$'\n'
    done
    printf '%s' "$rows" > "$RECORD_FILE" || return 1
    ok "recorded ${#SERVICES[@]} image(s) of commit ${BUILD_COMMIT:0:12} in $RECORD_FILE"
}

# name_recorded: tag every selected image of the record with its release name. Nothing is tagged unless
# every one of them is recorded, was built from HEAD and is still the image it was.
name_recorded() {
    local svc id commit head bad=false
    local -A recorded=()
    head="$(git -C "$REPO_ROOT" rev-parse HEAD)"
    for svc in "${SERVICES[@]}"; do
        id="" commit=""
        [[ ! -f "$RECORD_FILE" ]] || read -r _ id commit < <(grep "^${svc}"$'\t' "$RECORD_FILE") || true
        if [[ -z "$id" ]]; then
            err "$svc: no record in $RECORD_FILE"
            bad=true
        elif [[ "$commit" != "$head" ]]; then
            err "$svc: recorded build is of commit ${commit:0:12}, HEAD is ${head:0:12}"
            bad=true
        elif [[ "$(image_id "$(hold_tag "$svc")")" != "$id" ]]; then
            err "$svc: $(hold_tag "$svc") is not the recorded image $id"
            bad=true
        else
            recorded[$svc]="$id"
        fi
    done
    [[ "$bad" == false ]] || return 1
    for svc in "${SERVICES[@]}"; do
        "$DOCKER_BIN" tag "${recorded[$svc]}" "$(version_tag "$svc")" || return 1
        ok "$(version_tag "$svc") is the recorded image ${recorded[$svc]}"
    done
}

# ── scan ─────────────────────────────────────────────────────────────────────

# scan_image SVC TAG CACHE_DIR IGNOREFILE: the gate of one image.
scan_image() {
    local svc="$1" tag="$2" cache="$3" ignorefile="$4" rc=0
    # --exit-code 10 is reserved for "findings": any other non-zero exit (timeout, ...) is a
    # scanner error, not a finding. Vuln scanner only: the secret scanner walks the baked model seed.
    log "scanning $svc ($tag) -- fail on a fixable $SCAN_SEVERITY (timeout $TRIVY_TIMEOUT)"
    # --ignore-unfixed, as in the CI scan: the gate blocks what a rebuild or a pin can fix. A
    # finding with no upstream fix yet cannot be acted on here; the report below still lists it.
    "$TRIVY_BIN" image --cache-dir "$cache" --skip-db-update --scanners vuln --severity "$SCAN_SEVERITY" \
        --ignore-unfixed --exit-code 10 --timeout "$TRIVY_TIMEOUT" --ignorefile "$ignorefile" "$tag" || rc=$?
    case "$rc" in
        0)
            ok "$tag -- no fixable un-allowlisted $SCAN_SEVERITY findings"; return 0
            ;;
        10)
            err "$tag has a fixable $SCAN_SEVERITY finding not in $ALLOWLIST_FILE"; return 1
            ;;
        *)
            err "$tag: Trivy scan ERROR (exit $rc, e.g. timeout) -- the image was NOT assessed; raise TRIVY_TIMEOUT or fix the scanner"; return 1
            ;;
    esac
}

# report_image SVC TAG CACHE_DIR IGNOREFILE: CRITICAL+HIGH JSON report (fixed and unfixed) for the
# record; never gates. It reads the analysis the gate left in the cache folder.
report_image() {
    local svc="$1" tag="$2" cache="$3" ignorefile="$4" report
    [[ -n "$REPORT_DIR" ]] || return 0
    report="$REPORT_DIR/$(image_key_field "$svc" image).json"
    mkdir -p "$REPORT_DIR"
    log "writing the CRITICAL,HIGH report for $svc -> $report"
    "$TRIVY_BIN" image --cache-dir "$cache" --skip-db-update --scanners vuln --severity CRITICAL,HIGH \
        --timeout "$TRIVY_TIMEOUT" --ignorefile "$ignorefile" --format json -o "$report" "$tag" \
        || warn "report for $svc failed (the gate is unaffected)"
}

# scan_service SVC: gate and report of one image, in a Trivy cache folder of its own that links to the
# one vulnerability database. Trivy's scan cache is a BoltDB file that one process holds at a time;
# a cache folder per process is the documented way to run several and keep the cache
# (https://trivy.dev/docs/latest/guide/references/troubleshooting/, "Running in parallel takes same lock").
scan_service() {
    local svc="$1" tag cache rc=0
    tag="$(version_tag "$svc")"
    "$DOCKER_BIN" image inspect "$tag" > /dev/null 2>&1 || {
        err "$tag is not built: nothing to scan"; return 1
    }
    cache="$TRIVY_CACHE/images/$(image_key_field "$svc" image)"
    mkdir -p "$cache" && ln -sfn "$TRIVY_CACHE/db" "$cache/db" || return 1
    scan_image "$svc" "$tag" "$cache" "$SCAN_IGNOREFILE" || rc=1
    report_image "$svc" "$tag" "$cache" "$SCAN_IGNOREFILE"
    return "$rc"
}

# side_by_side FUNC: `FUNC SVC` for every selected image, RELEASE_JOBS at a time. What one prints is
# shown whole when it ends. RESULT[SVC] is its exit status; one that failed sets FAILED.
declare -A RESULT=()
side_by_side() {
    local func="$1" logs svc pid rc
    local -a queue=("${SERVICES[@]}")
    local -A svc_of=()
    logs="$(mktemp -d)"
    while ((${#queue[@]} + ${#svc_of[@]} > 0)); do
        if ((${#queue[@]} > 0 && ${#svc_of[@]} < RELEASE_JOBS)); then
            svc="${queue[0]}"
            queue=("${queue[@]:1}")
            "$func" "$svc" > "$logs/$svc" 2>&1 &
            svc_of[$!]="$svc"
            continue
        fi
        rc=0
        wait -n -p pid "${!svc_of[@]}" || rc=$?
        svc="${svc_of[$pid]}"
        unset "svc_of[$pid]"
        cat "$logs/$svc" >&2
        RESULT[$svc]=$rc
        ((rc == 0)) || FAILED=true
    done
    rm -rf "$logs"
}

# scan_images: every selected image through the gate and the report; a failure sets FAILED.
scan_images() {
    local svc skipped=""
    [[ "$HAVE_TRIVY" == true ]] || skipped="trivy not installed"
    [[ "$NO_SCAN" != true ]] || skipped="--no-scan (dry-run only)"
    if [[ -n "$skipped" ]]; then
        warn "Trivy scan skipped for ${SERVICES[*]}: $skipped"
        return 0
    fi
    SCAN_IGNOREFILE="$(mktemp)"
    # one update before the scans, which then all read the same database
    if ! build_trivy_ignorefile "$SCAN_IGNOREFILE"; then
        FAILED=true
    elif ! "$TRIVY_BIN" image --cache-dir "$TRIVY_CACHE" --download-db-only --timeout "$TRIVY_TIMEOUT" >&2; then
        err "Trivy scan ERROR: the vulnerability database could not be updated -- no image was assessed"
        FAILED=true
    else
        side_by_side scan_service
    fi
    rm -f "$SCAN_IGNOREFILE"
    [[ -z "$SCAN_RESULTS" ]] || for svc in "${SERVICES[@]}"; do
        printf '%s\t%s\n' "$svc" "${RESULT[$svc]:-1}"
    done > "$SCAN_RESULTS"
}

# ── push + digest capture ───────────────────────────────────────────────────

push_image() {
    local svc="$1" tag="$2"

    log "pushing $tag"
    "$DOCKER_BIN" push "$tag" >&2

    local digest
    digest="$("$DOCKER_BIN" image inspect "$tag" --format '{{index .RepoDigests 0}}' 2> /dev/null)"
    [[ -n "$digest" ]] || {
        err "could not read a pushed digest for $tag"; return 1
    }
    # RepoDigests is "repo@sha256:...": strip the repo, we already know it.
    echo "${digest##*@}"
}

# ── third-party digests ─────────────────────────────────────────────────────

# resolve_third_party KEY -> sha256 digest of the key's upstream image
resolve_third_party() {
    local key="$1" src digest
    src="$(image_key_field "$key" source)"
    log "resolving $key ($src)"
    "$DOCKER_BIN" pull "$src" >&2 || {
        err "could not pull $src"; return 1
    }
    digest="$("$DOCKER_BIN" image inspect "$src" --format '{{index .RepoDigests 0}}' 2> /dev/null)"
    [[ "$digest" == *@sha256:* ]] || {
        err "no repo digest for $src"; return 1
    }
    echo "${digest##*@}"
}

# ── lock writers ─────────────────────────────────────────────────────────────

write_images_lock() {
    local -n digests_ref="$1"
    local key
    : > "$LOCK_FILE"
    for svc in "${SERVICES[@]}"; do
        IFS='|' read -r _ _ image_name _ <<< "${IMAGE_SPECS[$svc]}"
        echo "${svc}=${OP_IMAGE_NAMESPACE}/${image_name}:${VERSION}@${digests_ref[$svc]}" >> "$LOCK_FILE"
    done
    for key in $THIRD_PARTY_KEYS; do
        echo "${key}=$(image_key_field "$key" source)@${digests_ref[$key]}" >> "$LOCK_FILE"
    done
    sort -o "$LOCK_FILE" "$LOCK_FILE"
    ok "wrote $LOCK_FILE"
}

write_lock_sums() {
    local sha
    sha="$(sha256sum "$LOCK_FILE" | awk '{print $1}')"
    printf '%s  %s\n' "$sha" "$(basename "$LOCK_FILE")" > "$LOCK_SUMS_FILE"
    ok "wrote $LOCK_SUMS_FILE"
}

# repin_third_party -- complete the third-party lines of the existing lock. A line that is already
# there is kept as released (its digest is what the release was tested with; a mutable upstream tag
# may have moved since); a key the lock lacks is pulled and resolved. Every line of our own images is
# kept exactly (they are already pushed; rebuilding would change their digests).
repin_third_party() {
    local key line tmp digest
    [[ -f "$LOCK_FILE" ]] || {
        err "no $LOCK_FILE to update; --third-party-only completes an existing lock"; return 1
    }
    tmp="$(mktemp)"
    for key in $ALL_SERVICES; do
        grep "^${key}=" "$LOCK_FILE" >> "$tmp" || {
            err "$LOCK_FILE has no '${key}' line; run the full release (make release) instead"
            rm -f "$tmp"; return 1
        }
    done
    for key in $THIRD_PARTY_KEYS; do
        line="$(grep "^${key}=" "$LOCK_FILE" || true)"
        if [[ -n "$line" ]]; then
            echo "$line" >> "$tmp"
            log "kept the existing $key line"
            continue
        fi
        digest="$(resolve_third_party "$key")" || {
            rm -f "$tmp"; return 1
        }
        echo "${key}=$(image_key_field "$key" source)@${digest}" >> "$tmp"
    done
    sort -o "$tmp" "$tmp"
    cat "$tmp" > "$LOCK_FILE"
    rm -f "$tmp"
    ok "completed the third-party lines of $LOCK_FILE"
    write_lock_sums
}

# ── promote ──────────────────────────────────────────────────────────────────

# promote_latest -- point each image's :latest at the digest images.lock pins, with a registry-side
# copy of the manifest (https://docs.docker.com/reference/cli/docker/buildx/imagetools/create/;
# --prefer-index=false keeps it the same manifest, not an index around it). Nothing moves unless the
# version tag of every selected image still is that digest.
promote_latest() {
    local svc line ref repo digest found bad=false
    local -a moves=()
    for svc in "${SERVICES[@]}"; do
        line="$(grep -s "^${svc}=" "$LOCK_FILE" || true)"
        ref="${line#*=}"
        ref="${ref%@*}"
        digest="${line##*@}"
        if [[ "$line" != *@sha256:* ]]; then
            err "$svc: no line in $LOCK_FILE"
            bad=true
        elif [[ "$ref" != *":$VERSION" ]]; then
            err "$svc: $ref in $LOCK_FILE is not version $VERSION"
            bad=true
        else
            found="$("$DOCKER_BIN" buildx imagetools inspect "$ref" --format '{{.Manifest.Digest}}' || true)"
            if [[ "$found" != "$digest" ]]; then
                err "$svc: $ref is '${found:-unreadable}' in the registry, which is not the released $digest"
                bad=true
            else
                moves+=("${ref%:*}@${digest}")
            fi
        fi
    done
    [[ "$bad" == false ]] || return 1
    for ref in "${moves[@]}"; do
        repo="${ref%@*}"
        "$DOCKER_BIN" buildx imagetools create --prefer-index=false -t "${repo}:latest" "$ref" >&2 || return 1
        ok "${repo}:latest is ${ref##*@}"
    done
}

if [[ "$MODE" == promote ]]; then
    promote_latest || {
        err "promotion stopped"; exit "$EXIT_GATE"
    }
    exit 0
fi

if [[ "$MODE" == third-party ]]; then
    command -v "$DOCKER_BIN" > /dev/null 2>&1 || {
        err "$DOCKER_BIN not found"; exit "$EXIT_PRECONDITION"
    }
    repin_third_party || exit "$EXIT_GATE"
    exit 0
fi

# ── main ─────────────────────────────────────────────────────────────────────

declare -A DIGESTS=()
FAILED=false

if [[ "$MODE" == scan ]]; then
    scan_images
    $FAILED && {
        err "one or more images failed the Trivy gate"; exit "$EXIT_GATE"
    }
    ok "scanned ${#SERVICES[@]} image(s)"
    exit 0
fi

# size budgets: only a build of every image can be compared (an --only subset lacks the parents)
check_size_budgets() {
    local -a refs=()
    local svc
    for svc in "${SERVICES[@]}"; do
        refs+=("${svc}=$(version_tag "$svc")")
    done
    log "checking image sizes against $BUDGETS_FILE"
    python3 "$SCRIPT_DIR/image_footprint.py" --docker-bin "$DOCKER_BIN" --budgets "$BUDGETS_FILE" \
        --layer-cache "$LAYER_CACHE_FILE" "${refs[@]}" >&2 \
        || {
            warn "an image is over its size budget (or could not be measured); reported, the build goes on"; return 0
        }
    ok "image sizes within budget"
}

if [[ "$MODE" == sizes ]]; then
    check_size_budgets
    exit 0
fi

if [[ "$MODE" == dry-run ]]; then
    # a record left by an earlier build must not outlive a build that fails
    [[ -z "$RECORD_FILE" ]] || rm -f "$RECORD_FILE"
    prepare_ffmpeg_base || {
        err "the ffmpeg base image could not be made"; exit "$EXIT_GATE"
    }
    side_by_side build_service
    $FAILED && {
        err "one or more builds failed"; exit "$EXIT_GATE"
    }
    [[ -z "$RECORD_FILE" ]] || write_record || {
        rm -f "$RECORD_FILE"; exit "$EXIT_GATE"
    }
else
    name_recorded || {
        err "nothing was published"; exit "$EXIT_GATE"
    }
    [[ "$MODE" != retag ]] || exit 0
fi
[[ -z "$ONLY" && "$NO_SIZES" != true ]] && check_size_budgets

scan_images

$FAILED && {
    err "one or more images failed the Trivy gate"; exit "$EXIT_GATE"
}

if [[ "$MODE" == "dry-run" ]]; then
    ok "dry-run complete: built ${#SERVICES[@]} image(s)$([[ "$NO_SCAN" == true ]] || echo " + scanned"), nothing pushed"
    exit 0
fi

for svc in "${SERVICES[@]}"; do
    digest="$(push_image "$svc" "$(version_tag "$svc")")" || {
        FAILED=true; continue
    }
    # shellcheck disable=SC2034  # read via the write_images_lock nameref
    DIGESTS["$svc"]="$digest"
done

$FAILED && {
    err "one or more pushes failed"; exit "$EXIT_GATE"
}

for key in $THIRD_PARTY_KEYS; do
    digest="$(resolve_third_party "$key")" || {
        FAILED=true; continue
    }
    # shellcheck disable=SC2034  # read via the write_images_lock nameref
    DIGESTS["$key"]="$digest"
done

$FAILED && {
    err "one or more third-party digests could not be resolved"; exit "$EXIT_GATE"
}

write_images_lock DIGESTS
write_lock_sums

ok "release complete: ${#SERVICES[@]} image(s) pushed as v${VERSION}; images.lock pins them and $(wc -w <<< "$THIRD_PARTY_KEYS") third-party images"
