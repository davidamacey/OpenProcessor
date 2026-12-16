#!/bin/bash
# =============================================================================
# Bind-mount source directories
# =============================================================================
# Docker creates a missing bind-mount source root-owned on the first `up`,
# after which the host user cannot write into it. `openprocessor vlm key set`
# (secrets/vlm) and `make download-test-images` (test_images) both failed
# that way. Create every one of them as the invoking user before compose runs.
# secrets/ holds API keys, so it is created private (mode 700).

# The library directory by expansion: no `dirname` process per sourced file (a bare name has no slash).
_BIND_DIRS_SH_DIR="${BASH_SOURCE[0]}"
[[ "$_BIND_DIRS_SH_DIR" == */* ]] && _BIND_DIRS_SH_DIR="${_BIND_DIRS_SH_DIR%/*}" || _BIND_DIRS_SH_DIR=.
# shellcheck source=secrets_control_plane.sh
source "${_BIND_DIRS_SH_DIR}/secrets_control_plane.sh"
# shellcheck source=weights_move.sh
source "${_BIND_DIRS_SH_DIR}/weights_move.sh"

# --- The model cache: OP_MODEL_CACHE_DIR --------------------------------------
# One host folder holds the Hugging Face hub cache (<dir>/huggingface), the vLLM cache (<dir>/vllm),
# the source weights (<dir>/pytorch_models) and the TensorRT timing caches (<dir>/tensorrt_timing); installs that name the same folder share one copy.
# docker-compose.yml mounts the same paths (tests/compose/test_model_cache_mounts.py): with no
# setting <dir> is ./cache, so the weights are ./cache/pytorch_models (0.7.0 kept them in
# ./pytorch_models: model_cache_move_weights moves that folder once). The SAM 3 files of the segmenter tier are
# <dir>/sam3 (fetched by the installer, mounted read-only). The model repository (./models) and ./data
# never move.

# model_cache_setting ROOT: the OP_MODEL_CACHE_DIR line of ROOT/.env (last one wins), else empty.
model_cache_setting() {
    local file="${1:-.}/.env"
    [[ -f "$file" ]] || return 0
    awk '{ i = index($0, "=") } i > 1 && substr($0, 1, i - 1) == "OP_MODEL_CACHE_DIR" { v = substr($0, i + 1) } END { print v }' "$file"
}

# _model_cache_path ROOT PATH: PATH made absolute against ROOT and normalised (symlinks are kept).
_model_cache_path() {
    case "$2" in
        /*) realpath -m -s -- "$2" ;;
        *) realpath -m -s -- "$1/$2" ;;
    esac
}

# model_cache_hub_dir ROOT / model_cache_vllm_dir ROOT / model_cache_weights_dir ROOT: the host
# folder compose mounts for each (absolute).
model_cache_hub_dir() {
    local set
    set="$(model_cache_setting "$1")"
    _model_cache_path "$1" "${set:-cache}/huggingface"
}

model_cache_vllm_dir() {
    local set
    set="$(model_cache_setting "$1")"
    _model_cache_path "$1" "${set:-cache}/vllm"
}

model_cache_weights_dir() {
    local set
    set="$(model_cache_setting "$1")"
    _model_cache_path "$1" "${set:-cache}/pytorch_models"
}

model_cache_sam3_dir() {
    local set
    set="$(model_cache_setting "$1")"
    _model_cache_path "$1" "${set:-cache}/sam3"
}

# The builder's timing caches of the TensorRT engines (plan 09 section 4.2), written by `engine-build`.
model_cache_timing_dir() {
    local set
    set="$(model_cache_setting "$1")"
    _model_cache_path "$1" "${set:-cache}/tensorrt_timing"
}

# model_cache_make_dirs ROOT: create the five folders as the invoking user.
model_cache_make_dirs() {
    local dir
    for dir in "$(model_cache_hub_dir "$1")" "$(model_cache_vllm_dir "$1")" "$(model_cache_weights_dir "$1")" "$(model_cache_sam3_dir "$1")" "$(model_cache_timing_dir "$1")"; do
        mkdir -p -- "$dir" || {
            log_error "cannot create ${dir} (OP_MODEL_CACHE_DIR)"; return 1
        }
    done
}

ensure_bind_mount_dirs() {
    local root="${1:-.}"
    (
        umask 077
        mkdir -p "$root/secrets/vlm"
    )
    ensure_control_plane_secrets "$root" || return 1
    model_cache_move_weights "$root" || return 1
    mkdir -p "$root/data/source" "$root/library-backup"
    model_cache_make_dirs "$root" || return 1
    # test_images is only mounted by the checkout (dev) overlay.
    if [[ -f "$root/src/main.py" ]]; then
        mkdir -p "$root/test_images"
    fi
}
