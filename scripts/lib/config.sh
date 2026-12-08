#!/bin/bash
# =============================================================================
# config.sh - Configuration generation for OpenProcessor
# =============================================================================
# Generates Triton config.pbtxt files based on GPU profile
# =============================================================================

# Avoid redefining if already sourced
[[ -n "${_CONFIG_SH_LOADED:-}" ]] && return 0
_CONFIG_SH_LOADED=1

# Source dependencies
_CONFIG_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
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
# shellcheck source=trt_settings.sh
source "${_CONFIG_SH_DIR}/trt_settings.sh"
# shellcheck source=uint8_config_heal.sh
source "${_CONFIG_SH_DIR}/uint8_config_heal.sh"

# =============================================================================
# Configuration
# =============================================================================

PROJECT_DIR="${PROJECT_DIR:-$(dirname "$(dirname "$(dirname "${BASH_SOURCE[0]}")")")}"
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

    # Before the backup below overwrites the exporter's file with the damaged one.
    case "$model_name" in
        scrfd_10g_bnkps_uint8 | arcface_w600k_r50_uint8 | paddleocr_det_trt_uint8 | paddleocr_rec_trt_uint8)
            heal_uint8_engine_config "$MODELS_DIR/$model_name"
            ;;
        *) ;;
    esac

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
        paddleocr_det_trt_uint8 | paddleocr_rec_trt_uint8 | identity_text_detector | identity_text_reader)
            generate_uint8_engine_config "$config_file" "$profile" "$gpu_id"
            ;;
        *)
            log_warn "No config template for: $model_name"
            return 1
            ;;
    esac

    # No profile pass may leave a batch above what the engine of the active build target was built with.
    trt_cap_config_max_batch "$config_file" "$model_name" || return 1

    log_debug "Generated config for $model_name (profile=$profile)"
    return 0
}

# =============================================================================
# Profile Settings Updater (preserves original input/output definitions)
# =============================================================================

# triton_instance_cap MODEL: the most instances MODEL ever runs, whatever the profile asks; prints nothing for
# a model the profile sizes alone. Every instance of a TensorRT plan holds its own activation memory for the
# profile's largest batch, and a second instance of these models measured no gain
# (docs/design/rust_gpu_crates_plan.md finding F1; docs/design/v070_rebuild/09g_research_gpu_pipeline.md), so the
# plate pair, the PaddleOCR pair and the MobileCLIP text tower run one. The profile pass is where the count is
# set on an install, because sync_model_seed.py carries an installed count across a refreshed config.pbtxt
# (a seed that lowers the number alone would never reach an upgrade).
triton_instance_cap() {
    case "$1" in
        identity_text_detector | identity_text_reader | paddleocr_det_trt_uint8 | paddleocr_rec_trt_uint8 | mobileclip2_s2_text_encoder)
            echo 1
            ;;
        *) ;;
    esac
}

# triton_instance_count CONFIG_FILE REQUESTED: REQUESTED, lowered to the cap of the model whose directory holds
# CONFIG_FILE (triton_instance_cap).
triton_instance_count() {
    local cap
    cap="$(triton_instance_cap "$(basename "$(dirname "$1")")")"
    if [[ -n "$cap" ]] && (($2 > cap)); then
        echo "$cap"
    else
        echo "$2"
    fi
}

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
    instance_count="$(triton_instance_count "$config_file" "$PROFILE_INSTANCE_COUNT")"
    local max_batch="$PROFILE_MAX_BATCH"
    local batch_sizes
    batch_sizes=$(get_batch_sizes_string "$profile")

    # Create temp file for updates
    local temp_file
    temp_file=$(mktemp)

    # Update max_batch_size
    sed "s/^max_batch_size:.*/max_batch_size: $max_batch/" "$config_file" > "$temp_file"

    # Update instance_group count (handles multi-line)
    awk -v count="$instance_count" -v gpu="$gpu_id" '
    /instance_group/ { in_group=1 }
    in_group && /count:/ { gsub(/count: [0-9]+/, "count: " count) }
    in_group && /gpus:/ { gsub(/gpus: \[ [0-9]+ \]/, "gpus: [ " gpu " ]") }
    /^]$/ && in_group { in_group=0 }
    { print }
    ' "$temp_file" > "${temp_file}.2"

    # Update preferred_batch_size
    sed -i "s/preferred_batch_size:.*/preferred_batch_size: [ $batch_sizes ]/" "${temp_file}.2"

    mv "${temp_file}.2" "$config_file"
    rm -f "$temp_file"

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
    instance_count="$(triton_instance_count "$config_file" "${4:-$PROFILE_INSTANCE_COUNT}")"

    # Only update instance_group count and gpu_id (not max_batch_size or preferred_batch_size)
    local temp_file
    temp_file=$(mktemp)

    awk -v count="$instance_count" -v gpu="$gpu_id" '
    /instance_group/ { in_group=1 }
    in_group && /count:/ { gsub(/count: [0-9]+/, "count: " count) }
    in_group && /gpus:/ { gsub(/gpus: \[ [0-9]+ \]/, "gpus: [ " gpu " ]") }
    /^]$/ && in_group { in_group=0 }
    { print }
    ' "$config_file" > "$temp_file"

    mv "$temp_file" "$config_file"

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
        small)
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

    log_step "Generating Triton configs (profile=$profile, GPU=$gpu_id)..."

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
        "identity_text_detector"
        "identity_text_reader"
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
# COMPOSE_PROJECT_NAME, a real HF_TOKEN); silently regenerating it here
# would blow that away on a routine re-run.
generate_env_file() {
    local profile="${1:-standard}"
    local gpu_id="${2:-0}"
    local force="${3:-false}"

    local env_file="$PROJECT_DIR/.env"

    if [[ -f "$env_file" && "$force" != "true" ]]; then
        log_info ".env already exists -- leaving it untouched (pass --force to regenerate)"
        return 0
    fi

    # Load profile
    load_profile "$profile" || return 1

    # A worker count the user already set survives a forced regeneration (default min(nproc, cap of the footprint), footprint.sh).
    local workers=""
    [[ -f "$env_file" ]] && workers="$(sed -n 's/^API_WORKERS=//p' "$env_file" | tail -n1)"
    [[ -n "$workers" ]] || workers="$(api_workers_for_host)" || {
        log_error "could not read the CPU count to size API_WORKERS"; return 1
    }

    # A footprint chosen with setup.sh --footprint is written with its table values (footprint.sh); the
    # workers above already follow it through OP_FOOTPRINT.
    local foot_lines=""
    if [[ -n "${FOOTPRINT_CHOICE:-}" ]]; then
        foot_lines="$(footprint_env_lines "$FOOTPRINT_CHOICE" "$(((${GPU_VRAM_MB:-0} - ${GPU_VRAM_USED_MB:-0}) / 1024))")" || {
            log_error "unknown footprint '${FOOTPRINT_CHOICE}' (tiny, small or standard)"; return 1
        }
    fi

    log_step "Generating .env file..."

    # --force re-applies the profile and GPU; every other value already in the file is kept.
    env_generate "$PROJECT_DIR/env.template" "$env_file" > /dev/null || return 1
    env_set_key "$env_file" GPU_PROFILE "$profile" \
        && env_set_key "$env_file" GPU_ID "$gpu_id" \
        && env_set_key "$env_file" OP_FRAME_ENGINE_REGION_MIB "$PROFILE_FRAME_ENGINE_REGION_MIB" \
        && env_set_key "$env_file" OP_FRAME_ENGINE_POOL_MIB "$PROFILE_FRAME_ENGINE_POOL_MIB" \
        && env_set_key "$env_file" OP_FRAME_ENGINE_BUDGET_MIB "$PROFILE_FRAME_ENGINE_BUDGET_MIB" \
        && env_set_key "$env_file" OP_FRAME_ENGINE_LANES "$PROFILE_FRAME_ENGINE_LANES" \
        && env_set_key "$env_file" OP_FRAME_ENGINE_WORKERS "$PROFILE_FRAME_ENGINE_WORKERS" \
        && env_set_key "$env_file" API_WORKERS "$workers" || return 1
    local foot_line
    while IFS= read -r foot_line; do
        [[ -z "$foot_line" ]] || env_set_key "$env_file" "${foot_line%%=*}" "${foot_line#*=}" || return 1
    done <<< "$foot_lines"

    log_success ".env file created: $env_file"
    return 0
}

# =============================================================================
# Switching the profile of an existing .env
# =============================================================================

# apply_profile_to_env PROFILE -- set the profile keys something reads (GPU_PROFILE,
# the frame engine's sizes) in the existing .env, leaving every other
# line alone. generate_env_file never rewrites an existing .env.
apply_profile_to_env() {
    local profile="${1:-standard}"
    local env_file="$PROJECT_DIR/.env"

    load_profile "$profile" || return 1
    [[ -f "$env_file" ]] || {
        log_error "no .env at $env_file to update"; return 1
    }

    local key value
    for key in GPU_PROFILE OP_FRAME_ENGINE_REGION_MIB OP_FRAME_ENGINE_POOL_MIB \
        OP_FRAME_ENGINE_BUDGET_MIB OP_FRAME_ENGINE_LANES OP_FRAME_ENGINE_WORKERS; do
        case "$key" in
            GPU_PROFILE) value="$profile" ;;
            OP_FRAME_ENGINE_REGION_MIB) value="$PROFILE_FRAME_ENGINE_REGION_MIB" ;;
            OP_FRAME_ENGINE_POOL_MIB) value="$PROFILE_FRAME_ENGINE_POOL_MIB" ;;
            OP_FRAME_ENGINE_BUDGET_MIB) value="$PROFILE_FRAME_ENGINE_BUDGET_MIB" ;;
            OP_FRAME_ENGINE_LANES) value="$PROFILE_FRAME_ENGINE_LANES" ;;
            *) value="$PROFILE_FRAME_ENGINE_WORKERS" ;;
        esac
        if grep -q "^${key}=" "$env_file"; then
            sed -i "s|^${key}=.*|${key}=${value}|" "$env_file"
        else
            printf '%s=%s\n' "$key" "$value" >> "$env_file"
        fi
    done
    log_success ".env updated: GPU_PROFILE=$profile"
}
