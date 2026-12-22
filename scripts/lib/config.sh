#!/bin/bash
# =============================================================================
# config.sh - Configuration generation for OpenProcessor
# =============================================================================
# Generates the config.pbtxt files (instance counts and batch bounds) the engine reads, based on the GPU profile
# =============================================================================

# Avoid redefining if already sourced
[[ -n "${_CONFIG_SH_LOADED:-}" ]] && return 0
_CONFIG_SH_LOADED=1

# Source dependencies
# The library directory by expansion: no `dirname` process per sourced file (a bare name has no slash).
_CONFIG_SH_SRC_DIR="${BASH_SOURCE[0]}"
[[ "$_CONFIG_SH_SRC_DIR" == */* ]] && _CONFIG_SH_SRC_DIR="${_CONFIG_SH_SRC_DIR%/*}" || _CONFIG_SH_SRC_DIR=.
_CONFIG_SH_DIR="$(cd "$_CONFIG_SH_SRC_DIR" && pwd)"
# shellcheck source=colors.sh
[[ -z "${NC:-}" ]] && source "${_CONFIG_SH_DIR}/colors.sh"
# shellcheck source=gpu.sh
source "${_CONFIG_SH_DIR}/gpu.sh"
# shellcheck source=host_sizing.sh
source "${_CONFIG_SH_DIR}/host_sizing.sh"
# shellcheck source=env_generator.sh
source "${_CONFIG_SH_DIR}/env_generator.sh"
# shellcheck source=config_models.sh
source "${_CONFIG_SH_DIR}/config_models.sh"

# =============================================================================
# Configuration
# =============================================================================

# Three directory levels up from this file (what three nested `dirname` gave: a bare name or `.` stays `.`, the root `/`).
_config_up() {
    local p="${BASH_SOURCE[0]}" _
    for _ in 1 2 3; do
        [[ "$p" == */* ]] && p="${p%/*}" || p=.
        [[ -n "$p" ]] || p=/
    done
    printf '%s' "$p"
}
PROJECT_DIR="${PROJECT_DIR:-$(_config_up)}"
unset -f _config_up
MODELS_DIR="$PROJECT_DIR/models"

# =============================================================================
# Config Generation
# =============================================================================

# Generate config.pbtxt for a model based on profile
# Usage: generate_model_config MODEL_NAME PROFILE [GPU_ID]
generate_model_config() {
    local model_name="$1"
    local profile="${2:-standard}"
    local gpu_id="${3:-0}"

    # Load profile settings
    load_profile "$profile" || return 1

    local config_file="$MODELS_DIR/$model_name/config.pbtxt"
    local backup_file="$MODELS_DIR/$model_name/config.pbtxt.backup"

    # Backup existing config
    if [[ -f "$config_file" ]]; then
        cp "$config_file" "$backup_file"
    fi

    # Generate config based on model type
    case "$model_name" in
        yolov11_small_trt_end2end)
            generate_yolo_detection_config "$config_file" "$profile" "$gpu_id"
            ;;
        scrfd_10g_bnkps)
            generate_scrfd_config "$config_file" "$profile" "$gpu_id"
            ;;
        arcface_w600k_r50)
            generate_arcface_config "$config_file" "$profile" "$gpu_id"
            ;;
        scrfd_10g_bnkps_uint8 | arcface_w600k_r50_uint8)
            generate_uint8_engine_config "$config_file" "$profile" "$gpu_id"
            ;;
        mobileclip2_s2_image_encoder)
            generate_mobileclip_image_config "$config_file" "$profile" "$gpu_id"
            ;;
        mobileclip2_s2_text_encoder)
            generate_mobileclip_text_config "$config_file" "$profile" "$gpu_id"
            ;;
        paddleocr_det_trt_uint8 | paddleocr_rec_trt_uint8 | plate_detector | plate_reader)
            generate_uint8_engine_config "$config_file" "$profile" "$gpu_id"
            ;;
        *)
            log_warn "No config template for: $model_name"
            return 1
            ;;
    esac

    log_debug "Generated config for $model_name (profile=$profile)"
    return 0
}

# =============================================================================
# Profile Settings Updater (preserves original input/output definitions)
# =============================================================================

# model_instance_cap MODEL: the most instances MODEL ever runs, whatever the profile asks; prints nothing for
# a model the profile sizes alone. Every instance of a model holds its own activation memory for the
# profile's largest batch, and a second instance of these models measured no gain
# (docs/design/v080_rust/02_sources.md finding F1; docs/design/v070_rebuild/09g_research_gpu_pipeline.md), so the
# plate pair, the PaddleOCR pair and the MobileCLIP text tower run one. The profile pass is where the count is
# set on an install, because sync_model_seed.py carries an installed count across a refreshed config.pbtxt
# (a seed that lowers the number alone would never reach an upgrade).
model_instance_cap() {
    case "$1" in
        plate_detector | plate_reader | paddleocr_det_trt_uint8 | paddleocr_rec_trt_uint8 | mobileclip2_s2_text_encoder)
            echo 1
            ;;
        *) ;;
    esac
}

# model_instance_count CONFIG_FILE REQUESTED: REQUESTED, lowered to the cap of the model whose directory holds
# CONFIG_FILE (model_instance_cap).
model_instance_count() {
    local cap
    cap="$(model_instance_cap "$(basename "$(dirname "$1")")")"
    if [[ -n "$cap" ]] && (($2 > cap)); then
        echo "$cap"
    else
        echo "$2"
    fi
}

# config_replace FILE CMD... -- FILE becomes CMD's output, keeping its mode (another user reads these files;
# a bare mktemp would leave them 0600). CMD may read FILE. A CMD that fails leaves FILE as it was.
config_replace() {
    local file="$1" temp
    shift
    temp="$(mktemp "${file}.XXXXXX")" || return 1
    if "$@" > "$temp" && chmod --reference="$file" "$temp" && mv "$temp" "$file"; then
        return 0
    fi
    rm -f "$temp"
    return 1
}

# _config_instance_groups FILE COUNT GPU -- FILE with the instance group's count and card set (multi-line)
_config_instance_groups() {
    awk -v count="$2" -v gpu="$3" '
    /instance_group/ { in_group=1 }
    in_group && /count:/ { gsub(/count: [0-9]+/, "count: " count) }
    in_group && /gpus:/ { gsub(/gpus: \[ [0-9]+ \]/, "gpus: [ " gpu " ]") }
    /^]$/ && in_group { in_group=0 }
    { print }
    ' "$1"
}

# _config_profile_rewrite FILE MAX_BATCH BATCH_SIZES COUNT GPU
_config_profile_rewrite() (
    set -o pipefail
    sed -e "s/^max_batch_size:.*/max_batch_size: $2/" \
        -e "s/preferred_batch_size:.*/preferred_batch_size: [ $3 ]/" "$1" \
        | _config_instance_groups - "$4" "$5"
)

# Update profile-specific settings in existing config
# This preserves the input/output names that match the TensorRT model
update_config_profile_settings() {
    local config_file="$1"
    local profile="$2"
    local gpu_id="$3"

    if [[ ! -f "$config_file" ]]; then
        log_error "Config file not found: $config_file"
        return 1
    fi

    local instance_count
    instance_count="$(model_instance_count "$config_file" "$PROFILE_INSTANCE_COUNT")"
    local max_batch="$PROFILE_MAX_BATCH"
    local batch_sizes
    batch_sizes=$(get_batch_sizes_string "$profile")

    config_replace "$config_file" _config_profile_rewrite \
        "$config_file" "$max_batch" "$batch_sizes" "$instance_count" "$gpu_id" || return 1

    log_debug "Updated profile settings in $config_file"
    return 0
}

# Update only instance_count and gpu_id (for models with TRT-constrained batch sizes)
# PaddleOCR models have max_batch_size set by their TRT engine, not by the profile.
update_config_instance_settings() {
    local config_file="$1"
    local profile="$2"
    local gpu_id="$3"

    if [[ ! -f "$config_file" ]]; then
        log_error "Config file not found: $config_file"
        return 1
    fi

    local instance_count
    instance_count="$(model_instance_count "$config_file" "${4:-$PROFILE_INSTANCE_COUNT}")"

    # Only the instance_group count and gpu_id (not max_batch_size or preferred_batch_size)
    config_replace "$config_file" _config_instance_groups "$config_file" "$instance_count" "$gpu_id" || return 1

    log_debug "Updated instance settings in $config_file"
    return 0
}

# =============================================================================
# Helper Functions
# =============================================================================

# Get batch sizes as comma-separated string
get_batch_sizes_string() {
    local profile="$1"

    case "$profile" in
        micro)
            echo "4"
            ;;
        minimal)
            echo "4, 8, 16"
            ;;
        small | library)
            echo "4, 8, 16"
            ;;
        standard)
            echo "8, 16, 32"
            ;;
        full)
            echo "8, 16, 32, 64"
            ;;
        *)
            echo "8, 16, 32"
            ;;
    esac
}

# =============================================================================
# Batch Config Generation
# =============================================================================

# Generate configs for all models
generate_all_configs() {
    local profile="${1:-standard}"
    local gpu_id="${2:-0}"

    log_step "Generating model configs (profile=$profile, GPU=$gpu_id)..."

    local models=(
        "yolov11_small_trt_end2end"
        "scrfd_10g_bnkps"
        "arcface_w600k_r50"
        "scrfd_10g_bnkps_uint8"
        "arcface_w600k_r50_uint8"
        "mobileclip2_s2_image_encoder"
        "mobileclip2_s2_text_encoder"
        "paddleocr_det_trt_uint8"
        "paddleocr_rec_trt_uint8"
        "plate_detector"
        "plate_reader"
    )

    local failed=0
    for model in "${models[@]}"; do
        if ! generate_model_config "$model" "$profile" "$gpu_id"; then
            failed=$((failed + 1))
        fi
    done

    if [[ $failed -eq 0 ]]; then
        log_success "All configs generated"
        return 0
    else
        log_warn "$failed config(s) failed to generate"
        return 1
    fi
}

# =============================================================================
# Environment File Generation
# =============================================================================

# Generate .env file from template
#
# G-04: NEVER overwrites an existing .env unless the caller opts in with
# force=true (setup.sh's --force) -- a shared host may already have a
# hand-edited .env (remapped ports, a second isolated stack's
# COMPOSE_PROJECT_NAME, a remapped port); silently regenerating it here
# would blow that away on a routine re-run.
generate_env_file() {
    local profile="${1:-standard}"
    local force="${2:-false}"

    local env_file="$PROJECT_DIR/.env"

    if [[ -f "$env_file" && "$force" != "true" ]]; then
        log_info ".env already exists -- leaving it untouched (pass --force to regenerate)"
        return 0
    fi

    # Load profile
    load_profile "$profile" || return 1

    # A worker count the user already set survives a forced regeneration (default min(nproc, cap of the footprint), footprint.sh).
    local workers="" user_workers=""
    user_workers="$(env_get_key "$env_file" API_WORKERS || true)"
    workers="${user_workers:-$(env_get_key "$PROJECT_DIR/.install/managed.env" API_WORKERS || true)}"
    [[ -n "$workers" ]] || workers="$(api_workers_for_host)" || {
        log_error "could not read the CPU count to size API_WORKERS"; return 1
    }

    # A footprint chosen with setup.sh --footprint is written with its table values (footprint.sh); the
    # workers above already follow it through OP_FOOTPRINT.
    local foot_lines=""
    if [[ -n "${FOOTPRINT_CHOICE:-}" ]]; then
        local encoder="${OP_CORE_ENCODER:-$(env_get_key "$env_file" OP_CORE_ENCODER || true)}"
        foot_lines="$(OP_CORE_ENCODER="$encoder" footprint_env_lines "$FOOTPRINT_CHOICE" \
            "$((${GPU_VRAM_MB:-0} - ${GPU_VRAM_USED_MB:-0}))")" || {
                log_error "unknown footprint '${FOOTPRINT_CHOICE}' (tiny, small or standard)"; return 1
            }
    fi

    log_step "Generating .env file..."

    # --force re-applies the profile and GPU; every other value already in the file is kept. The values computed
    # from the host go to .install/managed.env (env_set_for_install), the starter names to .env.
    env_generate "$PROJECT_DIR/env.template" "$env_file" > /dev/null || return 1
    local root="$PROJECT_DIR"
    env_set_for_install "$root" GPU_PROFILE "$profile" \
        && env_set_for_install "$root" OP_FRAME_ENGINE_INPUT_MIB "$PROFILE_FRAME_ENGINE_INPUT_MIB" \
        && env_set_for_install "$root" OP_FRAME_ENGINE_POOL_MIB "$PROFILE_FRAME_ENGINE_POOL_MIB" \
        && env_set_for_install "$root" OP_FRAME_ENGINE_BUDGET_MIB "$PROFILE_FRAME_ENGINE_BUDGET_MIB" \
        && env_set_for_install "$root" OP_FRAME_ENGINE_LANES "$PROFILE_FRAME_ENGINE_LANES" \
        && env_set_for_install "$root" OP_FRAME_ENGINE_WORKERS "$PROFILE_FRAME_ENGINE_WORKERS" \
        || return 1
    # a worker count a person put in .env stays there (env_generate kept it) and wins
    [[ -n "$user_workers" ]] || env_set_for_install "$root" API_WORKERS "$workers" || return 1
    local foot_line
    while IFS= read -r foot_line; do
        [[ -z "$foot_line" ]] || env_set_for_install "$root" "${foot_line%%=*}" "${foot_line#*=}" || return 1
    done <<< "$foot_lines"

    log_success ".env file created: $env_file"
    return 0
}

# =============================================================================
# Switching the profile of an existing .env
# =============================================================================

# apply_profile_to_env PROFILE -- set the profile keys something reads (GPU_PROFILE,
# the frame engine's sizes) in .install/managed.env (an old line of the same key in .env would win, so it is
# dropped), leaving every other line alone. generate_env_file never rewrites an existing .env.
apply_profile_to_env() {
    local profile="${1:-standard}"
    local env_file="$PROJECT_DIR/.env"

    load_profile "$profile" || return 1
    [[ -f "$env_file" ]] || {
        log_error "no .env at $env_file to update"; return 1
    }

    local key value
    for key in GPU_PROFILE OP_FRAME_ENGINE_INPUT_MIB OP_FRAME_ENGINE_POOL_MIB \
        OP_FRAME_ENGINE_BUDGET_MIB OP_FRAME_ENGINE_LANES OP_FRAME_ENGINE_WORKERS; do
        case "$key" in
            GPU_PROFILE) value="$profile" ;;
            OP_FRAME_ENGINE_INPUT_MIB) value="$PROFILE_FRAME_ENGINE_INPUT_MIB" ;;
            OP_FRAME_ENGINE_POOL_MIB) value="$PROFILE_FRAME_ENGINE_POOL_MIB" ;;
            OP_FRAME_ENGINE_BUDGET_MIB) value="$PROFILE_FRAME_ENGINE_BUDGET_MIB" ;;
            OP_FRAME_ENGINE_LANES) value="$PROFILE_FRAME_ENGINE_LANES" ;;
            *) value="$PROFILE_FRAME_ENGINE_WORKERS" ;;
        esac
        env_set_for_install "$PROJECT_DIR" "$key" "$value" || return 1
    done
    log_success "profile updated: GPU_PROFILE=$profile"
}
