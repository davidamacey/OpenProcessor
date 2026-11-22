#!/bin/bash
# =============================================================================
# retired_env.sh - refuse a .env that still sets a renamed variable
# =============================================================================
# Sourced by the deploy CLI (openprocessor) and by setup-openprocessor.sh from the verified
# release. A retired name is not read any more, so leaving it in .env would look like a working
# config that silently does nothing; the compose stack's cropwright entrypoint refuses it too
# (frontend/docker-entrypoint.sh). tests/installer/test_retired_cropwright_env.py keeps the
# three lists in step.

[[ -n "${_RETIRED_ENV_SH_LOADED:-}" ]] && return 0
_RETIRED_ENV_SH_LOADED=1

# Renamed to OP_<name> (the Cropwright variables joined the OP_ prefix).
RETIRED_ENV_NAMES=(
    CROPWRIGHT_IMAGE
    CROPWRIGHT_BIND_ADDRESS
    CROPWRIGHT_PORT
    CROPWRIGHT_INGEST_MAX_REQUEST_MB
    CROPWRIGHT_DATASET_UPLOAD_MAX_MB
)

# Removed with no replacement of the same meaning: a value left in .env would look like a working
# setting that does nothing. Each entry is NAME|what to do instead.
RETIRED_REMOVED_ENV=(
    "OP_INGEST_GPU_MIN_MEGAPIXELS|the frame engine decodes every image; OP_FRAME_ENGINE_MIN_MEGAPIXELS sets where its nvJPEG route starts"
    "OP_FRAME_ENGINE_SWITCH_INTERVAL_MS|the engine is native and has no interpreter lock to tune"
    "OP_INGEST_READ_THREADS|the front hashes a photo and the engine reads it by key; the API reads no photo file"
    "OP_SEARCH_IMAGE_MAX_PIXELS|the engine's size limit answers the 413"
    "OP_INGEST_INFLIGHT_MB|the engine decodes every photo; the API holds no decoded pixels to bound"
    "OP_INGEST_GPU_DECODE|the frame engine decodes every photo; the API has no host stage to fall back to"
    "OP_CROP_CACHE_DIR|derived files live in the store; there is no crop cache"
    "OP_CROP_CACHE_MAX_BYTES|derived files live in the store; there is no crop cache"
    "OP_PROJECT_INDEX_PREFIX|projects own no search index; see docs-site/docs/operations/storage.mdx"
    "OP_SHARDS_PER_HEAP_GB|there is no per-project index, so there is no shard budget"
)

# refuse_retired_env FILE -- exit 2 naming the new variable for every retired name set in FILE
refuse_retired_env() {
    local file="$1" name entry found=0
    [[ -f "$file" ]] || return 0
    for name in "${RETIRED_ENV_NAMES[@]}"; do
        if awk -v k="$name" '{ i = index($0, "=") } i > 1 && substr($0, 1, i - 1) == k { f = 1 } END { exit !f }' "$file"; then
            echo "[ERROR] ${name} was renamed to OP_${name}: update ${file}" >&2
            found=1
        fi
    done
    for entry in "${RETIRED_REMOVED_ENV[@]}"; do
        name="${entry%%|*}"
        if awk -v k="$name" '{ i = index($0, "=") } i > 1 && substr($0, 1, i - 1) == k { f = 1 } END { exit !f }' "$file"; then
            echo "[ERROR] ${name} was removed: ${entry#*|}; delete the line from ${file}" >&2
            found=1
        fi
    done
    (( found == 0 )) || exit 2
    refuse_retired_opensearch_data "$file"
}

# refuse_retired_opensearch_data FILE -- exit 2 when FILE sets OP_OPENSEARCH_DATA. It chose the
# OpenSearch data directory and OP_DATA_DIR replaced it; ignoring it would start OpenSearch on
# the empty default volume while the index sits where the old value points.
refuse_retired_opensearch_data() {
    local file="$1" value
    [[ -f "$file" ]] || return 0
    value="$(awk '{ i = index($0, "=") } i > 1 && substr($0, 1, i - 1) == "OP_OPENSEARCH_DATA" { v = substr($0, i + 1); f = 1 } END { if (f) print v; exit !f }' "$file")" || return 0
    if [[ "$value" == /* ]]; then
        echo "[ERROR] OP_OPENSEARCH_DATA=${value} is no longer read: OpenSearch would start on an empty volume and your index stays at ${value}." >&2
        echo "[ERROR] Stop the stack, set OP_DATA_DIR=<dir> in ${file} so that <dir>/opensearch is that data (move it there, or choose <dir> so the path is already <dir>/opensearch), then delete the OP_OPENSEARCH_DATA line. Steps: docs-site/docs/operations/storage.mdx" >&2
    else
        echo "[ERROR] OP_OPENSEARCH_DATA=${value} is no longer read: OpenSearch would start on the default volume <project>_opensearch_data instead of ${value}." >&2
        echo "[ERROR] To keep a custom volume, mount it in docker-compose.local.yml (opensearch service, target /usr/share/opensearch/data), or copy its data into the default volume or into <OP_DATA_DIR>/opensearch (docs-site/docs/operations/storage.mdx); then delete the OP_OPENSEARCH_DATA line." >&2
    fi
    exit 2
}

# refuse_control_plane_only_install DIR -- exit 2 for an install made with the retired
# --control-plane-only mode (its docker-compose.cpu.yml moves Triton to a dead profile)
refuse_control_plane_only_install() {
    [[ -f "$1/docker-compose.cpu.yml" ]] || return 0
    echo "[ERROR] this install was made with --control-plane-only, which no longer exists in 0.7.0: every service needs its dependencies and the API refuses to start without Triton. Reinstall on a host with an NVIDIA GPU, or stay on 0.6.0." >&2
    exit 2
}
