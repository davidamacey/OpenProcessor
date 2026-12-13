#!/usr/bin/env bash
# build_ffmpeg_base.sh: build the local image the root Dockerfile takes ffmpeg from
# (build argument FFMPEG_BASE_IMAGE, stage ffmpeg-base), without libfdk-aac.
#
# Why: the jellyfin-ffmpeg release binary links the Fraunhofer AAC library, which the FFmpeg legal
# page lists as incompatible with the GPL (https://ffmpeg.org/general.html#Fraunhofer-AAC-library),
# so it cannot ship in an AGPL image. jellyfin publishes no build without it. This script builds
# one from jellyfin's own builder (https://github.com/jellyfin/jellyfin-ffmpeg/tree/v8.1.3-2/builder):
# the builder reads every file of builder/scripts.d, so deleting
# scripts.d/50-fdk-aac-stripped.sh removes both the library layer and --enable-libfdk-aac. Nothing
# else of the builder is changed. The native `aac` encoder replaces the library; the CUDA filters
# (tonemap_cuda, transpose_cuda) that BtbN's GPL build lacks stay.
#
# What it does (each step bounded by `timeout`):
#   1. clones the pinned tag, checks the commit, deletes the fdk-aac script
#   2. builder/makeimage.sh linux64 gpl (the toolchain and dependency image; about 1 h 40 on 12 CPUs)
#   3. builder/build.sh linux64 gpl (the ffmpeg compile; about 9 min)
#   4. checks `ffmpeg -buildconf` has no fdk-aac and no nonfree, then builds the FROM-scratch image
#      holding /ffmpeg, /ffprobe and /COPYING.GPLv3 under the local tag
# An image of that tag that already exists is kept (exit 0, no work) unless --force is given.
#
# Usage: build_ffmpeg_base.sh [--force] [--prepare-only] [--package-only TARBALL] [--help]
#   --prepare-only        stop after step 1 and print the prepared source folder
#   --package-only FILE   skip steps 2 and 3; FILE is the builder's portable tar.xz
# Env:   FFMPEG_BASE_IMAGE      the local tag (default op-local/ffmpeg-base:8.1.3-2-nofdk-probe)
#        OP_FFMPEG_BUILD_DIR    work folder (default <repo>/cache/ffmpeg-build; about 5 GB; git-ignored)
#        OP_FFMPEG_BUILD_TIMEOUT  seconds allowed per builder step (default 21600)
#        DOCKER_BIN             docker client (default docker)
# Exit:  0 the image exists, 1 a step or a check failed, 2 usage error.
set -euo pipefail

TAG="v8.1.3-2"
VERSION="8.1.3-2"
COMMIT="7250de8375a4959ac1c25c139ce9789fdac199fb"
GPL_SHA256="8ceb4b9ee5adedde47b31e975c1d90c73ad27b6b165a1dcd80c7c545eb65b903"
STRIPPED_SCRIPT="builder/scripts.d/50-fdk-aac-stripped.sh"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DOCKER_BIN="${DOCKER_BIN:-docker}"
IMAGE="${FFMPEG_BASE_IMAGE:-op-local/ffmpeg-base:${VERSION}-nofdk-probe}"
WORK="${OP_FFMPEG_BUILD_DIR:-$REPO_ROOT/cache/ffmpeg-build}"
STEP_TIMEOUT="${OP_FFMPEG_BUILD_TIMEOUT:-21600}"

FORCE=false
PREPARE_ONLY=false
TARBALL=""

log() { printf '[ffmpeg-base] %s\n' "$*" >&2; }
die() {
    log "FAIL  $*"
    exit 1
}

usage() {
    sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --force) FORCE=true ;;
        --prepare-only) PREPARE_ONLY=true ;;
        --package-only)
            [[ $# -ge 2 && -f "$2" ]] || {
                log "--package-only needs the path of the tar.xz"
                exit 2
            }
            TARBALL="$(readlink -f "$2")"
            shift
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            log "unknown argument: $1"
            exit 2
            ;;
    esac
    shift
done

if ! $FORCE && ! $PREPARE_ONLY && "$DOCKER_BIN" image inspect "$IMAGE" > /dev/null 2>&1; then
    log "$IMAGE exists; nothing to build (--force rebuilds)"
    exit 0
fi

SRC="$WORK/src"

prepare_source() {
    mkdir -p "$WORK"
    if [[ ! -d "$SRC/.git" ]]; then
        git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$TAG" https://github.com/jellyfin/jellyfin-ffmpeg.git "$SRC"
    fi
    [[ "$(git -C "$SRC" rev-parse HEAD)" == "$COMMIT" ]] \
        || die "$SRC is not jellyfin-ffmpeg $TAG at $COMMIT (delete it and run again)"
    rm -f "$SRC/$STRIPPED_SCRIPT"
    [[ ! -e "$SRC/$STRIPPED_SCRIPT" ]] || die "could not remove $STRIPPED_SCRIPT"
    local sum
    sum="$(sha256sum "$SRC/COPYING.GPLv3" | cut -d' ' -f1)"
    [[ "$sum" == "$GPL_SHA256" ]] || die "COPYING.GPLv3 hash $sum differs from the pinned $GPL_SHA256"
}

compile() {
    (
        cd "$SRC/builder"
        log "makeimage.sh linux64 gpl (toolchain and dependencies; timeout ${STEP_TIMEOUT}s)"
        nice -n 19 timeout "$STEP_TIMEOUT" ./makeimage.sh linux64 gpl
        log "build.sh linux64 gpl (the ffmpeg compile; timeout ${STEP_TIMEOUT}s)"
        nice -n 19 timeout "$STEP_TIMEOUT" ./build.sh linux64 gpl
    )
    TARBALL="$(find "$SRC/builder/artifacts" -maxdepth 1 -name "jellyfin-ffmpeg_${VERSION}_portable_linux64-gpl.tar.xz" | head -n 1)"
    [[ -n "$TARBALL" ]] || die "the builder left no portable tar.xz in $SRC/builder/artifacts"
}

package() {
    local pkg="$WORK/pkg"
    rm -rf "$pkg"
    mkdir -p "$pkg"
    # ffmpeg and ffprobe are kept: the video burn-in of shares (plan 15 section 4.11) reads packet timestamps,
    # keyframe flags and payload hashes with ffprobe, which no stored fact holds (stream facts come from ExifTool).
    local tool
    for tool in ffmpeg ffprobe; do
        python3 -I -c "import sys, tarfile; tarfile.open(sys.argv[1]).extract(sys.argv[3], sys.argv[2], filter='data')" \
            "$TARBALL" "$pkg" "$tool"
        [[ -x "$pkg/$tool" ]] || die "$TARBALL has no executable $tool"
    done
    cp "$SRC/COPYING.GPLv3" "$pkg/COPYING.GPLv3"

    local conf
    conf="$("$pkg/ffmpeg" -hide_banner -buildconf)" || die "the built ffmpeg does not run on this host"
    "$pkg/ffprobe" -hide_banner -version > /dev/null || die "the built ffprobe does not run on this host"
    if grep -qiE 'fdk|nonfree' <<< "$conf"; then
        die "the built ffmpeg still names fdk-aac or nonfree in its configuration"
    fi
    grep -q -- '--enable-gpl' <<< "$conf" || die "the built ffmpeg is not a GPL build"
    local encoders
    encoders="$("$pkg/ffmpeg" -hide_banner -encoders)" || die "the built ffmpeg cannot list its encoders"
    if grep -q libfdk_aac <<< "$encoders"; then
        die "the built ffmpeg lists the libfdk_aac encoder"
    fi

    cat > "$pkg/Dockerfile" << EOF
FROM scratch
LABEL org.opencontainers.image.title="ffmpeg-base" \\
      org.opencontainers.image.description="jellyfin-ffmpeg ${VERSION} portable linux64-gpl, built without libfdk-aac" \\
      org.opencontainers.image.source="https://github.com/jellyfin/jellyfin-ffmpeg" \\
      org.opencontainers.image.version="${VERSION}" \\
      org.opencontainers.image.revision="${COMMIT}" \\
      org.opencontainers.image.licenses="GPL-3.0-or-later" \\
      io.openprocessor.ffmpeg.tag="${TAG}" \\
      io.openprocessor.ffmpeg.builder-commit="${COMMIT}" \\
      io.openprocessor.ffmpeg.build="linux64 gpl, built without libfdk-aac (${STRIPPED_SCRIPT} removed)"
COPY ffmpeg /ffmpeg
COPY ffprobe /ffprobe
COPY COPYING.GPLv3 /COPYING.GPLv3
EOF
    "$DOCKER_BIN" build --tag "$IMAGE" "$pkg"
    log "built $IMAGE (ffmpeg sha256 $(sha256sum "$pkg/ffmpeg" | cut -d' ' -f1))"
}

prepare_source
if $PREPARE_ONLY; then
    printf '%s\n' "$SRC"
    exit 0
fi
[[ -n "$TARBALL" ]] || compile
package
