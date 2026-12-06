#!/usr/bin/env bash
# smoke_image_binaries.sh: checks on the binaries of a built image that only the built image shows.
#
# Checks (first argument):
#   triton-libs  every shared library the Triton server, its library and the TensorRT backend load
#                resolves. The slim image is composed from a min base (Dockerfile.triton); a
#                runtime package the base lacks shows only as "error while loading shared
#                libraries" at start. `ldd` lists each missing one as "not found"
#                (https://man7.org/linux/man-pages/man1/ldd.1.html).
#
# The server finds libtritonserver.so by its RUNPATH ($ORIGIN/../lib) and the backend by the copy the
# server already loaded, so the check puts that folder on the search path for the backend's ldd.
# The checks start no GPU work: the image's own entrypoint is replaced by `sh`.
#
# Usage: smoke_image_binaries.sh CHECK IMAGE
# Env:   DOCKER_BIN  docker client to use (default: docker)
# Exit:  0 the check passes, 1 it fails (or saw nothing), 2 usage error.
set -euo pipefail

DOCKER_BIN="${DOCKER_BIN:-docker}"
USAGE="usage: ${0##*/} triton-libs IMAGE"

if [[ $# -ne 2 || "$2" == -* ]]; then
    echo "$USAGE" >&2
    exit 2
fi
CHECK="$1"
IMAGE="$2"

TRITON_BINARIES=(
    /opt/tritonserver/bin/tritonserver
    /opt/tritonserver/lib/libtritonserver.so
    /opt/tritonserver/backends/tensorrt/libtriton_tensorrt.so
)

check_triton_libs() {
    local out
    # ldd exits 1 for a file it cannot read; the loop's own status carries that through `set -e`
    out="$("$DOCKER_BIN" run --rm --entrypoint sh "$IMAGE" -c \
        "export LD_LIBRARY_PATH=/opt/tritonserver/lib:\$LD_LIBRARY_PATH; for f in ${TRITON_BINARIES[*]}; do ldd \"\$f\" || exit 1; done" 2>&1)" || {
            echo "[smoke] FAIL  ldd could not run on ${TRITON_BINARIES[*]} in $IMAGE" >&2
            printf '%s\n' "$out" | sed 's/^/[smoke]   /' >&2
            return 1
        }
    # the three binaries each print a header line; nothing printed means nothing was checked
    if ! grep -q 'libtritonserver' <<< "$out"; then
        echo "[smoke] FAIL  ldd printed no library list for $IMAGE" >&2
        return 1
    fi
    if grep -q 'not found' <<< "$out"; then
        echo "[smoke] FAIL  $IMAGE has shared libraries the server cannot load:" >&2
        grep 'not found' <<< "$out" | sort -u | sed 's/^/[smoke]   /' >&2
        return 1
    fi
    echo "[smoke] $IMAGE: every shared library of the Triton binaries resolves"
}

case "$CHECK" in
    triton-libs) check_triton_libs ;;
    *)
        echo "$USAGE" >&2; exit 2
        ;;
esac
