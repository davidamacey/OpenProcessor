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
    "OP_LOAD_PROFILE|OP_MODEL_PRELOAD lists the models the engine loads at start and OP_MODEL_ON_DEMAND=true loads every other model on first use"
    "OP_TRITON_URL|the models are served by the frame engine; OP_FRAME_ENGINE_URL is its address"
    "TRITON_URL|the models are served by the frame engine; OP_FRAME_ENGINE_URL is its address"
    "TRITON_METRICS_URL|the models are served by the frame engine; OP_FRAME_ENGINE_URL is its address"
    "OP_TRITON_HTTP_URL|the engine has no HTTP model server; a promoted model is loaded through its repository calls at OP_FRAME_ENGINE_URL"
    "OP_TRITON_IMAGE|there is no Triton image; OP_FRAME_ENGINE_IMAGE names the engine that serves the models"
    "TRITON_HTTP_PORT|there is no Triton server to publish; FRAME_ENGINE_METRICS_PORT publishes the engine's metrics"
    "TRITON_GRPC_PORT|there is no Triton server to publish; FRAME_ENGINE_METRICS_PORT publishes the engine's metrics"
    "TRITON_METRICS_PORT|there is no Triton server to publish; FRAME_ENGINE_METRICS_PORT publishes the engine's metrics"
    "OP_FRAME_ENGINE_TRITON_URL|the frame engine runs every model in its own process; there is no model server to reach"
    "OP_FRAME_ENGINE_TRITON_CHANNELS|the frame engine runs every model in its own process; there is no model server to reach"
    "OP_FRAME_ENGINE_TRITON_DEVICE_ID|the frame engine runs every model in its own process; there is no model server to reach"
    "OP_FRAME_ENGINE_TRANSPORT|the frame engine runs every model in its own process; the inputs never leave the card"
    "OP_FRAME_ENGINE_INSTANCE|it named the engine's shared-memory region for the model server, which is gone"
    "OP_FRAME_ENGINE_NATIVE_FAMILIES|every model family runs in the frame engine; OP_MODEL_PRELOAD lists the models it loads at start"
    "SEGMENTER_INSTANCES|the segmenter runs one model behind a bounded queue; there is no instance pool"
    "SEGMENTER_SHARED_WEIGHTS|the segmenter runs one model behind a bounded queue; there is no instance pool"
    "SEGMENTER_COMPILE|the segmenter is native Rust; there is no torch.compile"
    "SEGMENTER_ENABLE_MASKS|the segmenter always produces masks"
    "SEGMENTER_DEVICE|the segmenter uses the first visible GPU; SEGMENTER_GPU_ID places it"
    "OP_ONNX_ASSET_SOURCE|every model is its publisher file, downloaded and converted on the machine; the plate detector, which is not published, is supplied as pytorch_models/plate_detector/plate_detector.pt"
    "OP_STOP_GRACE_HOME|the combined container stops its members in order within the grace its image sets"
    "OP_HOME_BULK_MEM_LIMIT|the home layout has one memory limit for the combined container: OP_HOME_APP_MEM_LIMIT"
    "OP_HOME_FAST_MEM_LIMIT|the home layout has one memory limit for the combined container: OP_HOME_APP_MEM_LIMIT"
    "OP_HOME_API_MEM_LIMIT|the home layout has one memory limit for the combined container: OP_HOME_APP_MEM_LIMIT"
    "OP_HOME_CURATION_QUEUES|the curation tier is derived from COMPOSE_PROFILES as OP_HOME_CURATION; set the tier with the installer"
    "OP_INGEST_PRIMARY_DETECTOR_OUTPUT|every detector answers fused rows; the suppression is set per model on the model routes"
    "OP_INGEST_SECONDARY_DETECTOR_OUTPUT|every detector answers fused rows; the suppression is set per model on the model routes"
    "OP_REGION_DETECTION_DETECTOR_OUTPUT|every detector answers fused rows; the suppression is set per model on the model routes"
    "OP_TRT_BUILD_TARGET|no TensorRT engine is built; a model is converted natively into weights the frame engine loads"
    "OP_TRT_WORKSPACE_GB|no TensorRT engine is built; a model is converted natively into weights the frame engine loads"
    "OP_VIDEO_TRACKER|the video tracker is one profile file; OP_VIDEO_TRACKER_PROFILE names a shipped profile or a file"
    "OP_VIDEO_TRACKER_FEATURE_LEVEL|the video tracker is one profile file; OP_VIDEO_TRACKER_PROFILE names a shipped profile or a file"
    "OP_VIDEO_FACE_TRACKING|the video tracker is one profile file; OP_VIDEO_TRACKER_PROFILE names a shipped profile or a file"
)

# Renamed with the same meaning and value (the engine serves the models in process; Triton is gone). Each entry
# is OLD|NEW. The upgrade (migrate_retired_env) renames them in an existing .env; the refusal names
# the new variable for any that is left.
RETIRED_RENAMED_ENV=(
    "OP_TRITON_PRELOAD|OP_MODEL_PRELOAD"
    "OP_TRITON_ON_DEMAND|OP_MODEL_ON_DEMAND"
    "OP_TRITON_IDLE_UNLOAD_S|OP_MODEL_IDLE_UNLOAD_S"
    "OP_TRITON_MODEL_REPO|OP_MODEL_REPO"
    "OP_HOME_TRITON_MEM_RESERVATION|OP_HOME_ENGINE_MEM_RESERVATION"
    "TRITON_GPU_ID|FRAME_ENGINE_GPU_ID"
    "OP_FRAME_ENGINE_REGION_MIB|OP_FRAME_ENGINE_INPUT_MIB"
    "OP_FRAME_ENGINE_TRITON_TIMEOUT_SECONDS|OP_FRAME_ENGINE_CALL_TIMEOUT_SECONDS"
    "OP_IDENTITY_TEXT_MAX_MODE|OP_PLATE_TEXT_MAX_MODE"
    "OP_INGEST_PRIMARY_IDENTITY_TEXT|OP_INGEST_PRIMARY_PLATE_TEXT"
    "OP_INGEST_SECONDARY_IDENTITY_TEXT|OP_INGEST_SECONDARY_PLATE_TEXT"
    "OP_REGION_DETECTION_IDENTITY_TEXT|OP_REGION_DETECTION_PLATE_TEXT"
)

# The removed names the upgrade deletes from an existing .env: each only configured a part that no
# longer exists, so no value is lost. Every other removed name stays refused until the person decides.
RETIRED_STRIPPED_ENV=(
    OP_TRITON_URL
    TRITON_URL
    TRITON_METRICS_URL
    OP_TRITON_HTTP_URL
    OP_TRITON_IMAGE
    TRITON_HTTP_PORT
    TRITON_GRPC_PORT
    TRITON_METRICS_PORT
    SEGMENTER_INSTANCES
    SEGMENTER_SHARED_WEIGHTS
    SEGMENTER_COMPILE
    SEGMENTER_ENABLE_MASKS
    SEGMENTER_DEVICE
    OP_FRAME_ENGINE_TRITON_URL
    OP_FRAME_ENGINE_TRITON_CHANNELS
    OP_FRAME_ENGINE_TRITON_DEVICE_ID
    OP_FRAME_ENGINE_TRANSPORT
    OP_FRAME_ENGINE_INSTANCE
    OP_FRAME_ENGINE_NATIVE_FAMILIES
    OP_ONNX_ASSET_SOURCE
    OP_STOP_GRACE_HOME
    OP_HOME_BULK_MEM_LIMIT
    OP_HOME_FAST_MEM_LIMIT
    OP_HOME_API_MEM_LIMIT
    OP_HOME_CURATION_QUEUES
    OP_INGEST_PRIMARY_DETECTOR_OUTPUT
    OP_INGEST_SECONDARY_DETECTOR_OUTPUT
    OP_REGION_DETECTION_DETECTOR_OUTPUT
    OP_TRT_BUILD_TARGET
    OP_TRT_WORKSPACE_GB
)

_retired_env_has() { # FILE NAME: the file assigns NAME (a commented line does not)
    awk -v k="$2" '{ i = index($0, "=") } i > 1 && substr($0, 1, i - 1) == k { f = 1 } END { exit !f }' "$1"
}

# migrate_retired_env FILE [--dry-run] -- the 0.8.0 upgrade of an existing .env: rename the renamed
# names, delete the stripped ones, keep the old file as FILE.pre-0.8.0 (mode 600, the first one
# kept). A value already under the new name wins over the old one. A file that needs nothing is not
# touched and gets no backup.
migrate_retired_env() {
    local file="$1" dry="${2:-}" entry old new name need=0 tmp
    [[ -f "$file" ]] || return 0
    for entry in "${RETIRED_RENAMED_ENV[@]}"; do
        _retired_env_has "$file" "${entry%%|*}" && need=1
    done
    for name in "${RETIRED_STRIPPED_ENV[@]}"; do
        _retired_env_has "$file" "$name" && need=1
    done
    ((need == 1)) || return 0
    if [[ "$dry" == --dry-run ]]; then
        echo "DRY: would upgrade ${file}: rename the Triton-era names, remove the retired ones, keep ${file}.pre-0.8.0" >&2
        return 0
    fi
    if [[ ! -e "${file}.pre-0.8.0" ]]; then
        (
            umask 077
            cp -p "$file" "${file}.pre-0.8.0"
        )
        chmod 600 "${file}.pre-0.8.0"
    fi
    tmp="$(mktemp "${file}.XXXXXX")"
    cp -p "$file" "$tmp"
    for entry in "${RETIRED_RENAMED_ENV[@]}"; do
        old="${entry%%|*}"
        new="${entry#*|}"
        _retired_env_has "$tmp" "$old" || continue
        if _retired_env_has "$tmp" "$new"; then
            awk -v k="$old" '{ i = index($0, "=") } !(i > 1 && substr($0, 1, i - 1) == k)' "$tmp" > "${tmp}.n"
        else
            awk -v k="$old" -v n="$new" '{ i = index($0, "=") } i > 1 && substr($0, 1, i - 1) == k { print n substr($0, i); next } { print }' "$tmp" > "${tmp}.n"
        fi
        mv -f "${tmp}.n" "$tmp"
        echo "[INFO] ${file}: ${old} is now ${new}" >&2
    done
    for name in "${RETIRED_STRIPPED_ENV[@]}"; do
        _retired_env_has "$tmp" "$name" || continue
        awk -v k="$name" '{ i = index($0, "=") } !(i > 1 && substr($0, 1, i - 1) == k)' "$tmp" > "${tmp}.n"
        mv -f "${tmp}.n" "$tmp"
        echo "[INFO] ${file}: removed ${name}, which no longer exists" >&2
    done
    mv -f "$tmp" "$file"
}

# refuse_retired_env FILE [--migratable-ok] -- exit 2 naming the new variable for every retired name
# set in FILE. --migratable-ok (a dry run, which does not rewrite the file) leaves out the names
# migrate_retired_env renames or deletes.
refuse_retired_env() {
    local file="$1" skip="${2:-}" name entry found=0
    [[ -f "$file" ]] || return 0
    for name in "${RETIRED_ENV_NAMES[@]}"; do
        if awk -v k="$name" '{ i = index($0, "=") } i > 1 && substr($0, 1, i - 1) == k { f = 1 } END { exit !f }' "$file"; then
            echo "[ERROR] ${name} was renamed to OP_${name}: update ${file}" >&2
            found=1
        fi
    done
    for entry in "${RETIRED_RENAMED_ENV[@]}"; do
        name="${entry%%|*}"
        [[ "$skip" == --migratable-ok ]] && continue
        if _retired_env_has "$file" "$name"; then
            echo "[ERROR] ${name} was renamed to ${entry#*|}: update ${file}, or run ./openprocessor upgrade" >&2
            found=1
        fi
    done
    for entry in "${RETIRED_REMOVED_ENV[@]}"; do
        name="${entry%%|*}"
        if [[ "$skip" == --migratable-ok && " ${RETIRED_STRIPPED_ENV[*]} " == *" ${name} "* ]]; then
            continue
        fi
        if awk -v k="$name" '{ i = index($0, "=") } i > 1 && substr($0, 1, i - 1) == k { f = 1 } END { exit !f }' "$file"; then
            echo "[ERROR] ${name} was removed: ${entry#*|}; delete the line from ${file}" >&2
            found=1
        fi
    done
    ((found == 0)) || exit 2
}

# refuse_control_plane_only_install DIR -- exit 2 for an install made with the retired
# --control-plane-only mode (its docker-compose.cpu.yml moves Triton to a dead profile)
refuse_control_plane_only_install() {
    [[ -f "$1/docker-compose.cpu.yml" ]] || return 0
    echo "[ERROR] this install was made with --control-plane-only, which no longer exists in 0.7.0: every service needs its dependencies and the API refuses to start without Triton. Reinstall on a host with an NVIDIA GPU, or stay on 0.6.0." >&2
    exit 2
}
