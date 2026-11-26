#!/bin/bash
# =============================================================================
# uint8_config_heal.sh - restore a uint8 engine config's built max batch
# =============================================================================
# A uint8 engine is built with a fixed max batch (the PaddleOCR detector with 1) and its exporter
# writes the config.pbtxt with that value. An older profile pass rewrote the value (16), which
# leaves the model UNAVAILABLE. The installer keeps the exporter's file as config.pbtxt.backup, so
# the backup's max_batch_size is the built one. Only that line is rewritten (instance count and GPU
# tuning stay); a config that already matches, or has no backup, is untouched.
# With OP_DRY_RUN=1 it only prints what it would change.
# Needs log_info() from the caller (colors.sh or the installer).

[[ -n "${_UINT8_CONFIG_HEAL_SH_LOADED:-}" ]] && return 0
_UINT8_CONFIG_HEAL_SH_LOADED=1

UINT8_ENGINE_MODELS=(
    scrfd_10g_bnkps_uint8 arcface_w600k_r50_uint8 paddleocr_det_trt_uint8 paddleocr_rec_trt_uint8
)

# _uint8_max_batch FILE -> the top-level max_batch_size, empty when absent
_uint8_max_batch() {
    sed -n -E 's/^max_batch_size:[[:space:]]*([0-9]+).*$/\1/p' "$1" | head -n1
}

# heal_uint8_engine_config MODEL_DIR -> 0; prints a line when it rewrote the config
heal_uint8_engine_config() {
    local dir="$1" cfg built current tmp
    cfg="$dir/config.pbtxt"
    [[ -f "$cfg" && -f "$cfg.backup" ]] || return 0
    built="$(_uint8_max_batch "$cfg.backup")"
    current="$(_uint8_max_batch "$cfg")"
    [[ -n "$built" && -n "$current" && "$built" != "$current" ]] || return 0
    if [[ "${OP_DRY_RUN:-0}" == "1" ]]; then
        echo "DRY: heal $(basename "$dir"): max_batch_size ${current} -> ${built}"
        return 0
    fi
    tmp="$(mktemp "$cfg.XXXXXX")"
    sed -E "s/^max_batch_size:[[:space:]]*[0-9]+/max_batch_size: ${built}/" "$cfg" > "$tmp"
    cat "$tmp" > "$cfg"
    rm -f "$tmp"
    log_info "healed $(basename "$dir"): max_batch_size ${current} -> ${built} (the batch its engine was built with)"
}

# heal_uint8_engine_configs MODELS_DIR: every uint8 engine; restart Triton to load a healed model
heal_uint8_engine_configs() {
    local m
    for m in "${UINT8_ENGINE_MODELS[@]}"; do
        heal_uint8_engine_config "$1/$m"
    done
}
