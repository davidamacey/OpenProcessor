#!/bin/bash
# =============================================================================
# build_deploy_bundle.sh - build the installer's release assets
# =============================================================================
# Usage: scripts/release/build_deploy_bundle.sh vX.Y.Z [SRC_DIR] [OUT_DIR]
#
# Produces, in OUT_DIR (default <SRC_DIR>/dist/release-vX.Y.Z):
#   openprocessor-deploy-vX.Y.Z.tar.gz  every file release-manifest.txt lists
#   SHA256SUMS                           sha256 of the tarball and of every file
#   setup-openprocessor.sh               the tagged installer (bootstrap target)
#   release-manifest.txt
# Upload these as GitHub Release assets of the tag (installer plan 3.1).
#
# SHA256SUMS is an integrity check against a corrupted or truncated
# download, fetched from the same origin as the files it covers; it is not
# an authenticity signature (see the README's paranoid-install section).
#
# The ONNX asset set of the default models (scripts/release/publish_onnx_assets.py) goes into the same
# tarball under onnx_assets/, and into SHA256SUMS, so the installer verifies it with everything else and
# the export container reads it from there (OP_ONNX_ASSET_SOURCE=/app/onnx_assets). The set is a folder
# built locally; its source is the env var ONNX_ASSETS_DIR (default <SRC_DIR>/artifacts_local/onnx_assets/
# <version>). The set must pass `publish_onnx_assets.py --verify` (every model of the table, or the models
# named in ONNX_ASSETS_ONLY, space separated); a set that fails stops the build. With no set the bundle is
# built without one and says so: its install reports the plate detector group unavailable.
#
# The verifier imports numpy, pydantic and safetensors: it runs with $PYTHON, else the checkout's
# .venv/bin/python when it exists (the Makefile's rule), else python3.
#
# Refuses an images.lock that is not fully digest-pinned, or that lacks a key of
# scripts/lib/image_keys.sh, unless ALLOW_UNPINNED_LOCK=1 (used only by the test
# fixtures and the local proof builds, which install by --image-tag).
# =============================================================================
set -euo pipefail

ref="${1:?usage: build_deploy_bundle.sh vX.Y.Z [SRC_DIR] [OUT_DIR]}"
src="$(cd "${2:-$(dirname "${BASH_SOURCE[0]}")/../..}" && pwd)"
out="${3:-${src}/dist/release-${ref}}"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x "${repo_root}/.venv/bin/python" ]]; then PYTHON="${repo_root}/.venv/bin/python"; else PYTHON=python3; fi
fi

[[ "$ref" =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?$ ]] || {
    echo "ref must look like v1.2.3" >&2; exit 2
}
[[ -f "${src}/release-manifest.txt" ]] || {
    echo "no release-manifest.txt in ${src}" >&2; exit 1
}

if [[ "${ALLOW_UNPINNED_LOCK:-0}" != 1 ]]; then
    while IFS= read -r line; do
        [[ -z "$line" || "$line" == \#* ]] && continue
        if [[ ! "$line" =~ ^[a-z0-9_-]+=[a-z0-9][a-z0-9._/-]*(:[A-Za-z0-9._-]+)?@sha256:[0-9a-f]{64}$ || "$line" == *:latest@* ]]; then
            echo "images.lock is not fully digest-pinned: ${line}" >&2
            exit 1
        fi
    done < "${src}/images.lock"
    # A lock that misses a key the tree's table names (a release that predates an image, or a partial
    # `--only` push) would die at install time with "images.lock has no '<key>' entry".
    [[ -f "${src}/scripts/lib/image_keys.sh" ]] || {
        echo "no scripts/lib/image_keys.sh in ${src}" >&2; exit 1
    }
    # shellcheck source=../lib/image_keys.sh
    source "${src}/scripts/lib/image_keys.sh"
    for key in $(image_keys); do
        if ! grep -q "^${key}=" "${src}/images.lock"; then
            echo "images.lock has no '${key}' entry (scripts/lib/image_keys.sh lists it); run make release to rewrite the lock" >&2
            exit 1
        fi
    done
fi

assets="${ONNX_ASSETS_DIR:-${src}/artifacts_local/onnx_assets/${ref#v}}"
asset_files=()
if [[ -f "${assets}/manifest.json" ]]; then
    only=()
    read -r -a only <<< "${ONNX_ASSETS_ONLY:-}"
    verify_args=(--verify "$assets")
    ((${#only[@]})) && verify_args+=(--only "${only[@]}")
    "$PYTHON" "$(dirname "${BASH_SOURCE[0]}")/publish_onnx_assets.py" "${verify_args[@]}" || {
        echo "the ONNX asset set in ${assets} failed verification; nothing was built" >&2
        exit 1
    }
    while IFS= read -r f; do
        asset_files+=("$f")
    done < <(cd "$assets" && find . -maxdepth 1 -type f -printf '%f\n' | sort)
else
    echo "WARNING: NO ONNX ASSET SET at ${assets} (set ONNX_ASSETS_DIR, build one with scripts/release/publish_onnx_assets.py)." >&2
    echo "         This bundle carries no ONNX files: its install reports the plate detector group unavailable until" >&2
    echo "         OP_ONNX_ASSET_SOURCE names an asset set or a release carries it." >&2
fi

mkdir -p "$out"
list="$(mktemp)"
trap 'rm -f "$list"' EXIT

while read -r path flags; do
    [[ -z "$path" || "$path" == \#* ]] && continue
    if [[ "$path" == *'**' ]]; then
        prefix="${path%%\*\*}"
        if [[ -d "${src}/${prefix}" ]]; then
            (cd "$src" && find "${prefix%/}" -type f -print) >> "$list"
        fi
        continue
    fi
    if [[ -f "${src}/${path}" ]]; then
        echo "$path" >> "$list"
    elif [[ "${flags:-}" != *optional* ]]; then
        echo "manifest lists a missing file: ${path}" >&2
        exit 1
    fi
done < "${src}/release-manifest.txt"
sort -u -o "$list" "$list"

tarball="openprocessor-deploy-${ref}.tar.gz"
asset_args=()
if ((${#asset_files[@]})); then
    asset_args=(-C "$assets" --transform='s,^\./,onnx_assets/,')
    for f in "${asset_files[@]}"; do asset_args+=("./${f}"); done
fi
tar -czf "${out}/${tarball}" --owner=0 --group=0 --numeric-owner --sort=name \
    --mtime='@0' -C "$src" -T "$list" "${asset_args[@]}"

(
    cd "$src"
    while IFS= read -r f; do
        sha256sum "$f"
    done < "$list"
) > "${out}/SHA256SUMS"
for f in "${asset_files[@]}"; do
    printf '%s  onnx_assets/%s\n' "$(sha256sum < "${assets}/${f}" | cut -d' ' -f1)" "$f" >> "${out}/SHA256SUMS"
done
(cd "$out" && sha256sum "$tarball") >> "${out}/SHA256SUMS"

cp "${src}/setup-openprocessor.sh" "${src}/release-manifest.txt" "$out/"

echo "release assets for ${ref} written to ${out}"
