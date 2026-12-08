#!/bin/bash
# =============================================================================
# trt_settings.sh - TensorRT build target and workspace for the shell builds
# =============================================================================
# The shell twin of export/trt_build_settings.py (a test keeps the rules
# equal; both read trt_engine_batch.tsv): trtexec builds and the engine build stamp need the same answers the
# Python exporters give.
#   OP_TRT_BUILD_TARGET  default|small|micro (GPU_PROFILE=minimal or small implies small: the profiles whose
#                        card has no room for the default workspace pools; GPU_PROFILE=micro implies micro:
#                        the tiny footprint's 4 to 6 GB card, a 1 GB workspace and a max batch of 4)
#   OP_TRT_WORKSPACE_GB  whole number >= 1, overrides every model

[[ -n "${_TRT_SETTINGS_SH_LOADED:-}" ]] && return 0
_TRT_SETTINGS_SH_LOADED=1
_TRT_SETTINGS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# export/trt_build_settings.py holds the same max batch (a test keeps them equal).
_TRT_MICRO_MAX_BATCH=4

# trt_target: prints default, small or micro; returns 1 (message on stderr) for any other value.
trt_target() {
    case "${OP_TRT_BUILD_TARGET:-}" in
        "") case "${GPU_PROFILE:-}" in minimal | small) echo small ;; micro) echo micro ;; *) echo default ;; esac ;;
        default | small | micro) echo "$OP_TRT_BUILD_TARGET" ;;
        *)
            echo "OP_TRT_BUILD_TARGET must be default, small or micro, got '${OP_TRT_BUILD_TARGET}'" >&2; return 1
            ;;
    esac
}

# trt_workspace_gb MODEL: whole GB for the workspace pool limit of MODEL. The workspace is the builder's
# memory-pool limit for tactic selection, not a requirement: a smaller limit only excludes tactics that
# need more scratch memory (TensorRT IBuilderConfig.set_memory_pool_limit, MemoryPoolType.WORKSPACE).
trt_workspace_gb() {
    local model="$1" target
    if [[ -n "${OP_TRT_WORKSPACE_GB:-}" ]]; then
        if [[ ! "$OP_TRT_WORKSPACE_GB" =~ ^[0-9]+$ ]] || ((OP_TRT_WORKSPACE_GB < 1)); then
            echo "OP_TRT_WORKSPACE_GB must be a whole number >= 1, got '${OP_TRT_WORKSPACE_GB}'" >&2
            return 1
        fi
        echo "$((10#$OP_TRT_WORKSPACE_GB))"
        return 0
    fi
    target="$(trt_target)" || return 1
    if [[ "$target" == micro ]]; then
        echo 1; return 0
    fi
    if [[ "$target" == small ]]; then
        echo 2; return 0
    fi
    case "$model" in
        pe_image_encoder | paddleocr_rec_trt_uint8) echo 8 ;;
        *) echo 4 ;;
    esac
}

# trt_engine_default_batch MODEL: the default-target max batch of MODEL's engine from trt_engine_batch.tsv
# (the table export/trt_build_settings.py reads too); prints nothing for a model with a fixed batch of its own.
trt_engine_default_batch() {
    awk -F'\t' -v m="$1" '$1 !~ /^#/ && $1 == m { print $2; exit }' "${_TRT_SETTINGS_DIR}/trt_engine_batch.tsv"
}

# trt_max_batch MODEL: the max batch MODEL's engine is built with; halved on the small target, never
# below the small profile's Triton max_batch_size (16) and never above the default; at most 4 on the micro
# target. Returns 1 for a model that is not in the table.
trt_max_batch() {
    local default target half floor=16
    default="$(trt_engine_default_batch "$1")"
    [[ -n "$default" ]] || {
        echo "no engine max batch for '$1' in trt_engine_batch.tsv" >&2; return 1
    }
    target="$(trt_target)" || return 1
    if [[ "$target" == micro ]]; then
        ((default > _TRT_MICRO_MAX_BATCH)) && echo "$_TRT_MICRO_MAX_BATCH" || echo "$default"
        return 0
    fi
    if [[ "$target" != small ]]; then
        echo "$default"; return 0
    fi
    half=$((default / 2))
    ((half < floor)) && half=$floor
    ((half > default)) && half=$default
    echo "$half"
}

# trt_cap_batch MODEL VALUE: VALUE, lowered to the max batch MODEL's engine was built with. Triton refuses to
# load an engine whose config.pbtxt max_batch_size is above its profile's max (Triton model configuration:
# max_batch_size). A model without a table row has a fixed batch, so VALUE is kept.
trt_cap_batch() {
    local built
    if [[ -z "$(trt_engine_default_batch "$1")" ]]; then
        echo "$2"; return 0
    fi
    built="$(trt_max_batch "$1")" || return 1
    (($2 > built)) && echo "$built" || echo "$2"
}

# trt_config_max_batch FILE: the top-level max_batch_size of a config.pbtxt, empty when absent.
trt_config_max_batch() {
    sed -n -E 's/^max_batch_size:[[:space:]]*([0-9]+).*$/\1/p' "$1" | head -n1
}

# trt_set_config_max_batch FILE VALUE: rewrites the max_batch_size line and drops every dynamic batching
# preferred_batch_size above it (Triton rejects a preferred size above max_batch_size); a list left empty
# becomes [ VALUE ]. Nothing else changes.
trt_set_config_max_batch() {
    local tmp
    tmp="$(mktemp "$1.XXXXXX")"
    awk -v max="$2" '
    /^max_batch_size:[[:space:]]*[0-9]+/ { print "max_batch_size: " max; next }
    /preferred_batch_size:[[:space:]]*\[/ {
        line = $0
        sub(/.*\[/, "", line); sub(/\].*/, "", line)
        n = split(line, parts, ","); kept = ""; dropped = 0
        for (i = 1; i <= n; i++) {
            v = parts[i] + 0
            if (v > max) { dropped = 1 } else if (v > 0) { kept = kept (kept == "" ? "" : ", ") v }
        }
        if (dropped) {
            if (kept == "") kept = max
            sub(/\[.*\]/, "[ " kept " ]")
        }
    }
    { print }
    ' "$1" > "$tmp"
    cat "$tmp" > "$1"
    rm -f "$tmp"
}

# trt_cap_config_max_batch FILE MODEL: lowers FILE's max_batch_size to the built max of MODEL's engine.
# Needs log_info() from the caller.
trt_cap_config_max_batch() {
    local current capped
    [[ -f "$1" ]] || return 0
    current="$(trt_config_max_batch "$1")"
    [[ -n "$current" ]] || return 0
    capped="$(trt_cap_batch "$2" "$current")" || return 1
    [[ "$capped" != "$current" ]] || return 0
    trt_set_config_max_batch "$1" "$capped"
    log_info "capped $2: max_batch_size ${current} -> ${capped} (the batch its engine was built with)"
}
