#!/bin/bash
# =============================================================================
# uint8_config_heal.sh - restore a uint8 engine config's built max batch
# =============================================================================
# A uint8 engine is built with a fixed max batch (the PaddleOCR detector with 1) and its exporter
# writes the config.pbtxt with that value. An older profile pass rewrote the value (16), which
# leaves the model UNAVAILABLE. The installer keeps the exporter's file as config.pbtxt.backup, so
# the backup's max_batch_size is the built one, capped to the max batch the active build target builds
# (trt_settings.sh), and a config without a backup is only capped. Only that line is rewritten (instance
# count and GPU tuning stay); a config that already matches is untouched.
# With OP_DRY_RUN=1 it only prints what it would change.
# Needs log_info() from the caller (colors.sh or the installer).

[[ -n "${_UINT8_CONFIG_HEAL_SH_LOADED:-}" ]] && return 0
_UINT8_CONFIG_HEAL_SH_LOADED=1
# shellcheck source=trt_settings.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/trt_settings.sh"

UINT8_ENGINE_MODELS=(
    scrfd_10g_bnkps_uint8 arcface_w600k_r50_uint8 paddleocr_det_trt_uint8 paddleocr_rec_trt_uint8
)

# heal_uint8_engine_config MODEL_DIR -> 0; prints a line when it rewrote the config. The restored value is
# capped to the max batch the engine of the active build target has (trt_settings.sh): a backup that holds the
# default-target batch must not undo a small-target build.
heal_uint8_engine_config() {
    local dir="$1" cfg name built current
    cfg="$dir/config.pbtxt"
    name="$(basename "$dir")"
    [[ -f "$cfg" ]] || return 0
    current="$(trt_config_max_batch "$cfg")"
    [[ -n "$current" ]] || return 0
    built="$current"
    if [[ -f "$cfg.backup" ]]; then
        built="$(trt_config_max_batch "$cfg.backup")"
        [[ -n "$built" ]] || built="$current"
    fi
    built="$(trt_cap_batch "$name" "$built")" || return 1
    [[ "$built" != "$current" ]] || return 0
    if [[ "${OP_DRY_RUN:-0}" == "1" ]]; then
        echo "DRY: heal ${name}: max_batch_size ${current} -> ${built}"
        return 0
    fi
    trt_set_config_max_batch "$cfg" "$built"
    log_info "healed ${name}: max_batch_size ${current} -> ${built} (the batch its engine was built with)"
}

# heal_uint8_engine_configs MODELS_DIR: every uint8 engine; restart Triton to load a healed model
heal_uint8_engine_configs() {
    local m
    for m in "${UINT8_ENGINE_MODELS[@]}"; do
        heal_uint8_engine_config "$1/$m"
    done
}
