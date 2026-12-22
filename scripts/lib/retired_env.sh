#!/bin/bash
# =============================================================================
# retired_env.sh - refuse a .env that still sets a renamed variable
# =============================================================================
# Sourced by the deploy CLI (openprocessor) and by setup-openprocessor.sh from the verified
# release. A retired name is not read any more, so leaving it in .env would look like a working
# config that silently does nothing; tests/installer/test_retired_env_refusal.py covers the refusals.

[[ -n "${_RETIRED_ENV_SH_LOADED:-}" ]] && return 0
_RETIRED_ENV_SH_LOADED=1

# The library directory by expansion: no `dirname` process per sourced file (a bare name has no slash).
_RETIRED_ENV_SH_DIR="${BASH_SOURCE[0]}"
[[ "$_RETIRED_ENV_SH_DIR" == */* ]] && _RETIRED_ENV_SH_DIR="${_RETIRED_ENV_SH_DIR%/*}" || _RETIRED_ENV_SH_DIR=.
# shellcheck source=secrets_control_plane.sh
source "${_RETIRED_ENV_SH_DIR}/secrets_control_plane.sh"

# Removed with no replacement of the same meaning: a value left in .env would look like a working
# setting that does nothing. Each entry is NAME|what to do instead.
RETIRED_REMOVED_ENV=(
    "OP_FRAME_ENGINE_SWITCH_INTERVAL_MS|the engine is native and has no interpreter lock to tune"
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
    "OP_CLUSTER_GPU_DEVICE|clustering runs on the CPU; the GPU clustering overlay is gone"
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
    "GPU_ID|nothing read it; the per-service GPU ids (FRAME_ENGINE_GPU_ID and the others) place each service"
    "OP_EMBEDDING_DIM|the vector width is a property of the model and cannot be set"
    "OP_ENCODER_EMBEDDING_DIM|the vector width is a property of the model and cannot be set"
    "OP_API_PREFIX|the curation routes are always under /curation"
    "PUBLIC_API_PREFIX|the curation routes are always under /curation"
    "OP_API_TAG|the OpenAPI tag of the curation routes is always Curation"
    "OP_MODEL_ON_DEMAND|every model the start list leaves out loads on first use; delete the line"
    "OP_TRITON_ON_DEMAND|every model the start list leaves out loads on first use; delete the line"
    "OP_DB_SSLROOTCERT|the Rust database client and job runner are not part of this release; Celery runs every job"
    "OP_JOB_DRAIN_S|the Rust database client and job runner are not part of this release; Celery runs every job"
    "OP_JOB_MAX_RUNNING|the Rust database client and job runner are not part of this release; Celery runs every job"
    "OP_JOB_POLL_INTERVAL_S|the Rust database client and job runner are not part of this release; Celery runs every job"
)

# Removed settings that became a constant: each entry is NAME|the constant. The upgrade deletes the line when its value
# is the constant (nothing is lost) and leaves it, refused, when it is another value: that install served the API
# under another prefix and needs the person's decision.
RETIRED_FIXED_ENV=(
    "OP_API_PREFIX|/curation"
    "PUBLIC_API_PREFIX|/curation"
    "OP_API_TAG|Curation"
)

# Renamed with the same meaning and value (the engine serves the models in process; Triton is gone). Each entry
# is OLD|NEW. The upgrade (migrate_retired_env) renames them in an existing .env; the refusal names
# the new variable for any that is left.
RETIRED_RENAMED_ENV=(
    "OP_TRITON_PRELOAD|OP_MODEL_PRELOAD"
    "OP_TRITON_IDLE_UNLOAD_S|OP_MODEL_IDLE_UNLOAD_S"
    "OP_TRITON_MODEL_REPO|OP_MODEL_REPO"
    "OP_HOME_TRITON_MEM_RESERVATION|OP_HOME_ENGINE_MEM_RESERVATION"
    "TRITON_GPU_ID|FRAME_ENGINE_GPU_ID"
    "PUBLIC_TRITON_API_URL|PUBLIC_API_URL"
    "OP_FRAME_ENGINE_REGION_MIB|OP_FRAME_ENGINE_INPUT_MIB"
    "OP_FRAME_ENGINE_TRITON_TIMEOUT_SECONDS|OP_FRAME_ENGINE_CALL_TIMEOUT_SECONDS"
    "OP_PE_TEXT_TRITON_MODEL|PE_TEXT_MODEL"
    "OP_IDENTITY_TEXT_MAX_MODE|OP_PLATE_TEXT_MAX_MODE"
    "OP_INGEST_PRIMARY_IDENTITY_TEXT|OP_INGEST_PRIMARY_PLATE_TEXT"
    "OP_INGEST_SECONDARY_IDENTITY_TEXT|OP_INGEST_SECONDARY_PLATE_TEXT"
    "OP_REGION_DETECTION_IDENTITY_TEXT|OP_REGION_DETECTION_PLATE_TEXT"
)

# The removed names the upgrade deletes from an existing .env: each only configured a part that no
# longer exists, so no value is lost. Every other removed name stays refused until the person decides.
RETIRED_STRIPPED_ENV=(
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
    OP_CLUSTER_GPU_DEVICE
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
    GPU_ID
    OP_EMBEDDING_DIM
    OP_ENCODER_EMBEDDING_DIM
    OP_MODEL_ON_DEMAND
    OP_TRITON_ON_DEMAND
    OP_DB_SSLROOTCERT
    OP_JOB_DRAIN_S
    OP_JOB_MAX_RUNNING
    OP_JOB_POLL_INTERVAL_S
)

# Reset: the name is kept, but a value the installer computed does not carry over: 0.8.0 computes it again. The
# upgrade deletes the .env line that equals the line of .install/managed.env (a computed value 0.7.0 copied into both
# files, which would hide the installer's next one); a person's own value differs and stays.
RETIRED_RESET_ENV=("OP_MODEL_PRELOAD")

# Moved into the app (plan 25 section 4.4): each entry is NAME|where it lives now. The upgrade
# (migrate_retired_env) copies the uncommented value to .install/settings-import.env, which the installer imports
# into the database after the migrations (python -m src.services.settings_import), and removes the line from .env.
# A card that moves a setting adds its names here; src/config/retired_env.py then refuses the name.
RETIRED_MOVED_ENV=(
    "OP_PASSWORD_SIGN_IN|Settings > Server settings > Sign-in"
    "OP_PASSWORD_MIN_LENGTH|Settings > Server settings > Sign-in"
    "OP_OIDC_ISSUER|Settings > Server settings > Sign-in"
    "OP_OIDC_CLIENT_ID|Settings > Server settings > Sign-in"
    "OP_OIDC_SCOPES|Settings > Server settings > Sign-in"
    "OP_OIDC_ROLE_CLAIM|Settings > Server settings > Sign-in"
    "OP_OIDC_QUOTA_CLAIM|Settings > Server settings > Sign-in"
    "OP_OIDC_ADMIN_GROUP|Settings > Server settings > Sign-in"
    "OP_OIDC_ALLOW_HTTP|Settings > Server settings > Sign-in"
    "OP_OIDC_AUTO_CREATE|Settings > Server settings > Sign-in"
    "OP_OIDC_BUTTON_TEXT|Settings > Server settings > Sign-in"
    'OP_SCORES_ENABLED|Project settings > Features > Item scores'
    'OP_SCORES_SHADOW|Project settings > Features > Item scores'
    'OP_SEMANTIC_SEARCH_ENABLED|Project settings > Features > Search by meaning'
    'OP_VIZ_PROJECTION_ENABLED|Project settings > Features > Map of the vectors'
    'OP_SELECT_DIVERSE_ENABLED|Project settings > Features > Diverse selection'
    'OP_NEW_CLASS_GENERIC_TERMS|Project settings > Features > Too-general class names'
    'OP_NEW_CLASS_NON_OBJECT_TERMS|Project settings > Features > Names that are not an object'
    'OP_PROBE_ACTIONABLE_MIN_CONFIDENCE|Project settings > Features > Confidence to offer the model class'
    'OP_SMTP_HOST|Settings > Server settings > Email'
    'OP_SMTP_PORT|Settings > Server settings > Email'
    'OP_SMTP_SECURITY|Settings > Server settings > Email'
    'OP_SMTP_USERNAME|Settings > Server settings > Email'
    'OP_SMTP_FROM|Settings > Server settings > Email'
    'OP_PHONE_HINTS|Settings > Server settings > Phones'
    'OP_PHONE_TITLE_DRAFTS|Settings > Server settings > Phones'
    'OP_MEDIA_TRANSCODE|Settings > Server settings > Videos'
    'OP_EXPORT_KEEP_LAST|Settings > Server settings > Exports'
    'OP_REGION_PROFILE|the Region profiles screen, where the upgrade made your profile a document'
    'OP_REGION_PROFILE_PATH|the Region profiles screen, where the upgrade made your profile a document'
    'OP_ITEM_TEXT_ENABLED|Region profiles > Item text'
    'OP_ITEM_TEXT_MIN_CONFIDENCE|Region profiles > Item text'
    'OP_PROMPT_PACK_PATH|the Prompt packs screen'
    'OP_PROMPT_PACK_PATHS|the Prompt packs screen'
)

# Moved names that are a pattern: every name that starts with the prefix is moved (PREFIX|where it lives now). The
# exact names above and the renamed or stripped lists are handled first, so a name in both is treated there.
RETIRED_MOVED_ENV_PREFIXES=(
    'OP_REGION_DETECTION_|the Region profiles screen, where the upgrade made your profile a document'
)

# Secrets that were environment values: each entry is NAME|secret file under secrets/|the variable that replaces
# it. The upgrade writes the value to the file (mode 600, never printed) and removes the line from .env.
RETIRED_SECRET_ENV=(
    "HF_TOKEN|huggingface/token|HF_TOKEN_PATH"
    "GF_SECURITY_ADMIN_PASSWORD|grafana/admin_password|GF_SECURITY_ADMIN_PASSWORD__FILE"
    "OP_TRANSCRIBE_PASSWORD|transcribe/password|OP_TRANSCRIBE_PASSWORD_FILE"
    "OP_VLM_API_KEY|vlm/env_endpoint|the key of the built-in VLM endpoint"
)

# _retired_env_prefixed FILE PREFIX: the names the file assigns that start with PREFIX, one per line.
_retired_env_prefixed() {
    awk -v p="$2" '{ i = index($0, "=") } i > 1 && index(substr($0, 1, i - 1), p) == 1 { print substr($0, 1, i - 1) }' "$1" | sort -u
}

# _retired_env_load_names FILE: read the names FILE assigns once, into _RETIRED_ENV_NAMES (key "n:NAME"), for the
# read-only checks that ask about many names (one pass, no process per name). The file must not change while the
# table is used; the functions that rewrite a file keep asking _retired_env_has.
declare -gA _RETIRED_ENV_NAMES=()
_retired_env_load_names() {
    local line
    _RETIRED_ENV_NAMES=()
    while IFS= read -r line || [[ -n "$line" ]]; do
        [[ "$line" == *=* && -n "${line%%=*}" ]] && _RETIRED_ENV_NAMES["n:${line%%=*}"]=1
    done < "$1"
    return 0
}

# _retired_env_loaded_has NAME: the loaded file assigns NAME (same answer as _retired_env_has)
_retired_env_loaded_has() {
    [[ -n "${_RETIRED_ENV_NAMES["n:${1}"]+set}" ]]
}

# _retired_env_loaded_prefixed PREFIX: the loaded names that start with PREFIX, one per line, sorted
# (same answer as _retired_env_prefixed).
_retired_env_loaded_prefixed() {
    local key
    local -a hits=()
    for key in "${!_RETIRED_ENV_NAMES[@]}"; do
        [[ "${key#n:}" == "$1"* ]] && hits+=("${key#n:}")
    done
    if ((${#hits[@]} > 0)); then printf '%s\n' "${hits[@]}" | sort -u; fi
    return 0
}

_retired_env_has() { # FILE NAME: the file assigns NAME (a commented line does not)
    awk -v k="$2" '{ i = index($0, "=") } i > 1 && substr($0, 1, i - 1) == k { f = 1 } END { exit !f }' "$1"
}

# _retired_env_value FILE NAME: the text after the first = of the line that assigns NAME (the last one wins), as
# written. Prints it for a redirect: callers never pass a value in an argument.
_retired_env_value() {
    awk -v k="$2" '{ i = index($0, "=") } i > 1 && substr($0, 1, i - 1) == k { v = substr($0, i + 1); f = 1 } END { if (f) print v; exit !f }' "$1"
}

# _retired_env_is_fixed FILE NAME: NAME is a fixed setting (RETIRED_FIXED_ENV) and FILE sets it to the constant, with or
# without the quotes of the .env syntax.
_retired_env_is_fixed() {
    local entry value
    for entry in "${RETIRED_FIXED_ENV[@]}"; do
        [[ "${entry%%|*}" == "$2" ]] || continue
        value="$(_retired_env_value "$1" "$2")" || return 1
        case "$value" in
            \"*\" | \'*\') value="${value:1:${#value}-2}" ;;
        esac
        [[ "$value" == "${entry#*|}" ]]
        return
    done
    return 1
}

# _retired_env_drop FILE NAME: FILE without the lines that assign NAME.
_retired_env_drop() {
    awk -v k="$2" '{ i = index($0, "=") } !(i > 1 && substr($0, 1, i - 1) == k)' "$1" > "$1.n" && mv -f "$1.n" "$1"
}

# _retired_env_move_value FILE NAME ROOT: write NAME=value to ROOT/.install/settings-import.env (mode 600). An entry for
# NAME already there is replaced: after a refused import and a corrected .env, the corrected value is the one to import.
_retired_env_move_value() {
    local dir imp
    dir="${3}/.install"
    imp="$dir/settings-import.env"
    (
        umask 077
        mkdir -p "$dir"
        [[ -f "$imp" ]] && _retired_env_drop "$imp" "$2"
        {
            printf '%s=' "$2"
            _retired_env_value "$1" "$2"
        } >> "$imp"
    )
    chmod 600 "$imp"
}

# _retired_env_move_secret FILE NAME SECRET_FILE ROOT: write the value to ROOT/secrets/SECRET_FILE (mode 600,
# the quotes of the .env syntax removed). Docker Compose reads an env file with more rules than this strips: inline
# " #" comments, $ interpolation, escapes in double quotes, trimmed unquoted whitespace
# (https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation/ and the env_file syntax
# rules). A value that uses any of them would be written as something Compose never passed, so it is refused, and so
# is a secret file that holds another value than the .env line: both fail closed, naming the variable, never the value.
# Returns 1 on a refusal and writes nothing.
_retired_env_move_secret() {
    local dir value quoted=0
    dir="${4}/secrets"
    value="$(_retired_env_value "$1" "$2")"
    case "$value" in
        \"*\" | \'*\')
            value="${value:1:${#value}-2}"
            quoted=1
            ;;
    esac
    if [[ "$value" == *[\$\\\"\']* || "$value" == *[[:blank:]]\#* ]] || { ((quoted == 0)) && [[ "$value" == [[:blank:]]* || "$value" == *[[:blank:]] ]]; }; then
        echo "[ERROR] ${2}: its value in .env uses a character Docker Compose reads specially (\$, a backslash, a quote, ' #' or edge whitespace): write the value Compose reads to secrets/${3}, then delete the line from .env" >&2
        return 1
    fi
    # 0.7.0 read secrets/vlm/env ahead of OP_VLM_API_KEY: that file is the key in use, so it takes the place of
    # the built-in's file first, and a different .env value is then refused below instead of replacing it.
    [[ "$3" == vlm/env_endpoint ]] && { _cp_ensure_vlm_env_key "$dir" || return 1; }
    if [[ -s "$dir/$3" ]]; then
        [[ "$(< "$dir/$3")" == "$value" ]] && return 0
        echo "[ERROR] ${2}: secrets/${3} already holds another value than the .env line: keep one, then delete the line from .env" >&2
        return 1
    fi
    (
        umask 077
        mkdir -p "$(dirname "$dir/$3")"
        printf '%s' "$value" > "$dir/$3"
    )
    chmod 600 "$dir/$3"
}

# _retired_env_repeats_managed FILE COPY NAME ROOT: FILE is the install's .env (not managed.env itself), and its
# working COPY assigns NAME the same text as ROOT/.install/managed.env does.
_retired_env_repeats_managed() {
    local managed="${4}/.install/managed.env" own theirs
    [[ "$1" != "$managed" && -f "$managed" ]] || return 1
    own="$(_retired_env_value "$2" "$3")" || return 1
    theirs="$(_retired_env_value "$managed" "$3")" || return 1
    [[ "$own" == "$theirs" ]]
}

# _retired_env_tidy_list FILE NAME: NAME's comma list in FILE without spaces, empty items, repeated names and an
# unquoted trailing comment. 0.7.0's Triton start script skipped all of those; the engine refuses to start on an
# empty or a repeated name. 0 when the file changed, 1 when there was nothing to tidy.
_retired_env_tidy_list() {
    local file="$1" name="$2"
    awk -v k="$name" '
        { i = index($0, "=") }
        i > 1 && substr($0, 1, i - 1) == k {
            v = substr($0, i + 1); q = substr(v, 1, 1)
            if (q == "\"" || q == "\047") {
                v = substr(v, 2); e = index(v, q)
                if (e) v = substr(v, 1, e - 1)
            } else {
                q = ""; sub(/[[:space:]]+#.*$/, "", v)
            }
            n = split(v, tok, ","); out = ""; split("", seen)
            for (j = 1; j <= n; j++) {
                t = tok[j]; gsub(/^[[:space:]]+|[[:space:]]+$/, "", t)
                if (t == "" || (t in seen)) continue
                seen[t] = 1; out = out (out == "" ? "" : ",") t
            }
            print k "=" q out q; next
        }
        { print }
    ' "$file" > "${file}.n"
    if cmp -s "$file" "${file}.n"; then
        rm -f -- "${file}.n"
        return 1
    fi
    mv -f "${file}.n" "$file"
}

# _retired_env_migrate_file FILE ROOT DRY: the upgrade of one env file of the install in ROOT: rename the renamed
# names, delete the stripped ones, move the settings that now live in the app to ROOT/.install/settings-import.env and
# the secrets to their files under ROOT/secrets/ (values never printed), drop from .env a reset name that only repeats
# the computed value, keep the old file as FILE.pre-0.8.0 (mode 600,
# the first one kept). A value already under the new name wins over the old one. A file that needs nothing is not
# touched and gets no backup.
_retired_env_migrate_file() {
    local file="$1" root="$2" dry="$3" entry old new name rest need=0 tmp
    [[ -f "$file" ]] || return 0
    _retired_env_load_names "$file"
    for entry in "${RETIRED_RENAMED_ENV[@]}"; do
        _retired_env_loaded_has "${entry%%|*}" && need=1
    done
    for name in "${RETIRED_STRIPPED_ENV[@]}"; do
        _retired_env_loaded_has "$name" && need=1
    done
    for entry in "${RETIRED_FIXED_ENV[@]}"; do
        _retired_env_loaded_has "${entry%%|*}" && _retired_env_is_fixed "$file" "${entry%%|*}" && need=1
    done
    for entry in ${RETIRED_MOVED_ENV[@]+"${RETIRED_MOVED_ENV[@]}"} ${RETIRED_SECRET_ENV[@]+"${RETIRED_SECRET_ENV[@]}"}; do
        _retired_env_loaded_has "${entry%%|*}" && need=1
    done
    for entry in ${RETIRED_MOVED_ENV_PREFIXES[@]+"${RETIRED_MOVED_ENV_PREFIXES[@]}"}; do
        [[ -n "$(_retired_env_loaded_prefixed "${entry%%|*}")" ]] && need=1
    done
    ((need == 1)) || return 0
    if [[ "$dry" == --dry-run ]]; then
        echo "DRY: would upgrade ${file}: rename the Triton-era names, remove the retired ones, move the settings that now live in the app and the secrets, keep ${file}.pre-0.8.0" >&2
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
    if _retired_env_tidy_list "$tmp" OP_MODEL_PRELOAD; then
        echo "[INFO] ${file}: OP_MODEL_PRELOAD tidied: spaces, empty items and repeated names are gone (the engine refuses them)" >&2
    fi
    for name in "${RETIRED_RESET_ENV[@]}"; do
        _retired_env_repeats_managed "$file" "$tmp" "$name" "$root" || continue
        _retired_env_drop "$tmp" "$name"
        echo "[INFO] ${file}: removed ${name}, which only repeats the installer's value: it is computed again" >&2
    done
    for name in "${RETIRED_STRIPPED_ENV[@]}"; do
        _retired_env_has "$tmp" "$name" || continue
        awk -v k="$name" '{ i = index($0, "=") } !(i > 1 && substr($0, 1, i - 1) == k)' "$tmp" > "${tmp}.n"
        mv -f "${tmp}.n" "$tmp"
        echo "[INFO] ${file}: removed ${name}, which no longer exists" >&2
    done
    for entry in "${RETIRED_FIXED_ENV[@]}"; do
        name="${entry%%|*}"
        _retired_env_is_fixed "$tmp" "$name" || continue
        _retired_env_drop "$tmp" "$name"
        echo "[INFO] ${file}: removed ${name}, which is fixed at ${entry#*|}" >&2
    done
    for entry in ${RETIRED_MOVED_ENV[@]+"${RETIRED_MOVED_ENV[@]}"}; do
        name="${entry%%|*}"
        _retired_env_has "$tmp" "$name" || continue
        _retired_env_move_value "$tmp" "$name" "$root"
        _retired_env_drop "$tmp" "$name"
        echo "[INFO] ${file}: ${name} now lives in ${entry#*|}; your value is imported" >&2
    done
    for entry in ${RETIRED_MOVED_ENV_PREFIXES[@]+"${RETIRED_MOVED_ENV_PREFIXES[@]}"}; do
        while IFS= read -r name; do
            [[ -n "$name" ]] || continue
            _retired_env_move_value "$tmp" "$name" "$root"
            _retired_env_drop "$tmp" "$name"
            echo "[INFO] ${file}: ${name} now lives in ${entry#*|}; your value is imported" >&2
        done < <(_retired_env_prefixed "$tmp" "${entry%%|*}")
    done
    for entry in ${RETIRED_SECRET_ENV[@]+"${RETIRED_SECRET_ENV[@]}"}; do
        name="${entry%%|*}"
        _retired_env_has "$tmp" "$name" || continue
        rest="${entry#*|}"
        _retired_env_move_secret "$tmp" "$name" "${rest%%|*}" "$root" || {
            rm -f "$tmp" "${tmp}.n"
            return 1
        }
        _retired_env_drop "$tmp" "$name"
        echo "[INFO] ${file}: ${name} is now the file secrets/${rest%%|*} (${rest#*|})" >&2
    done
    mv -f "$tmp" "$file"
}

# migrate_retired_env FILE [--dry-run] -- the 0.8.0 upgrade of an existing .env AND of the .install/managed.env beside
# it: 0.7.0 wrote every installer value to both files, and every container loads managed.env, so a retired name left
# there stops the stack as surely as one in .env. The same tables apply to both (see _retired_env_migrate_file). The
# managed file goes first, so a moved value of .env, the file that wins, is the one imported, and a renamed computed
# value ends up under the same new name in both files, where the upgrade's comparison finds them equal.
migrate_retired_env() {
    local file="$1" dry="${2:-}" root
    [[ -f "$file" ]] || return 0
    root="$(dirname "$file")"
    _retired_env_migrate_file "${root}/.install/managed.env" "$root" "$dry" || return 1
    _retired_env_migrate_file "$file" "$root" "$dry"
}

# _refuse_retired_env_in FILE SKIP: print a refusal for every retired name FILE sets; status 1 when there was one.
_refuse_retired_env_in() {
    local file="$1" skip="$2" name entry found=0
    [[ -f "$file" ]] || return 0
    _retired_env_load_names "$file"
    for entry in "${RETIRED_RENAMED_ENV[@]}"; do
        name="${entry%%|*}"
        [[ "$skip" == --migratable-ok ]] && continue
        if _retired_env_loaded_has "$name"; then
            echo "[ERROR] ${name} was renamed to ${entry#*|}: update ${file}, or run ./openprocessor upgrade" >&2
            found=1
        fi
    done
    for entry in "${RETIRED_REMOVED_ENV[@]}"; do
        name="${entry%%|*}"
        if [[ "$skip" == --migratable-ok && " ${RETIRED_STRIPPED_ENV[*]} " == *" ${name} "* ]]; then
            continue
        fi
        if [[ "$skip" == --migratable-ok ]] && _retired_env_loaded_has "$name" && _retired_env_is_fixed "$file" "$name"; then
            continue
        fi
        if _retired_env_loaded_has "$name"; then
            echo "[ERROR] ${name} was removed: ${entry#*|}; delete the line from ${file}" >&2
            found=1
        fi
    done
    for entry in ${RETIRED_MOVED_ENV[@]+"${RETIRED_MOVED_ENV[@]}"}; do
        name="${entry%%|*}"
        [[ "$skip" == --migratable-ok ]] && continue
        if _retired_env_loaded_has "$name"; then
            echo "[ERROR] ${name} now lives in ${entry#*|}: delete the line from ${file}, or run ./openprocessor upgrade, which imports your value" >&2
            found=1
        fi
    done
    for entry in ${RETIRED_MOVED_ENV_PREFIXES[@]+"${RETIRED_MOVED_ENV_PREFIXES[@]}"}; do
        [[ "$skip" == --migratable-ok ]] && continue
        while IFS= read -r name; do
            [[ -n "$name" ]] || continue
            echo "[ERROR] ${name} now lives in ${entry#*|}: delete the line from ${file}, or run ./openprocessor upgrade, which imports your value" >&2
            found=1
        done < <(_retired_env_loaded_prefixed "${entry%%|*}")
    done
    for entry in ${RETIRED_SECRET_ENV[@]+"${RETIRED_SECRET_ENV[@]}"}; do
        name="${entry%%|*}"
        [[ "$skip" == --migratable-ok ]] && continue
        if _retired_env_loaded_has "$name"; then
            echo "[ERROR] ${name} is now a secret file (${entry#*|}): delete the line from ${file}, or run ./openprocessor upgrade" >&2
            found=1
        fi
    done
    ((found == 0))
}

# refuse_retired_env FILE [--migratable-ok] -- exit 2 naming the new variable for every retired name set in FILE, and
# in the .install/managed.env beside it when FILE is an install's .env (every container loads both).
# --migratable-ok (a dry run, which does not rewrite the file) leaves out the names migrate_retired_env renames or
# deletes.
refuse_retired_env() {
    local file="$1" skip="${2:-}" found=0
    _refuse_retired_env_in "$file" "$skip" || found=1
    if [[ "${file##*/}" == .env ]]; then
        _refuse_retired_env_in "$(dirname "$file")/.install/managed.env" "$skip" || found=1
    fi
    ((found == 0)) || exit 2
}

# refuse_control_plane_only_install DIR -- exit 2 for an install made with the retired
# --control-plane-only mode (its docker-compose.cpu.yml moves Triton to a dead profile)
refuse_control_plane_only_install() {
    [[ -f "$1/docker-compose.cpu.yml" ]] || return 0
    echo "[ERROR] this install was made with --control-plane-only, which no longer exists in 0.7.0: every service needs its dependencies and the API refuses to start without the frame engine. Reinstall on a host with an NVIDIA GPU, or stay on 0.6.0." >&2
    exit 2
}
