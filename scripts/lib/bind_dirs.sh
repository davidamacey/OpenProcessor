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
# the source weights (<dir>/pytorch_models) and what the engine builds keep (<dir>/tensorrt_timing, <dir>/prepared,
# <dir>/engines); installs that name the same folder share one copy.
# docker-compose.yml mounts the same paths (tests/compose/test_model_cache_mounts.py): with no
# setting <dir> is ./cache, so the weights are ./cache/pytorch_models (0.7.0 kept them in
# ./pytorch_models: model_cache_move_weights moves that folder once). The SAM 3 files of the segmenter tier are
# <dir>/sam3 (fetched by the installer, mounted read-only). The model repository (./models) and ./data
# never move.
#
# OP_MODEL_STORE_DIR names a host folder of the downloaded files that several installs share. Set, compose mounts
# huggingface/, vllm/ and sam3/ from it read-only and gives the export services its pytorch_models/; the install's
# own pytorch_models/ and the built folders stay in the cache. Nothing here makes, changes or removes anything in it.

# _bind_env_line ROOT KEY: the KEY line of ROOT/.env (last one wins), else empty.
_bind_env_line() {
    local file="${1:-.}/.env"
    [[ -f "$file" ]] || return 0
    awk -v key="$2" '{ i = index($0, "=") } i > 1 && substr($0, 1, i - 1) == key { v = substr($0, i + 1) } END { print v }' "$file"
}

# model_cache_setting ROOT: OP_MODEL_CACHE_DIR of ROOT/.env, else empty.
model_cache_setting() {
    _bind_env_line "$1" OP_MODEL_CACHE_DIR
}

# model_store_setting ROOT: OP_MODEL_STORE_DIR of the environment (compose reads it first), else of ROOT/.env.
model_store_setting() {
    if [[ -n "${OP_MODEL_STORE_DIR:-}" ]]; then
        printf '%s\n' "$OP_MODEL_STORE_DIR"
    else
        _bind_env_line "$1" OP_MODEL_STORE_DIR
    fi
}

# _model_cache_path ROOT PATH: PATH made absolute against ROOT and normalised (symlinks are kept).
_model_cache_path() {
    case "$2" in
        /*) realpath -m -s -- "$2" ;;
        *) realpath -m -s -- "$1/$2" ;;
    esac
}

# _model_downloaded_dir ROOT NAME: the store's folder of that name, else the cache's.
_model_downloaded_dir() {
    local set
    set="$(model_store_setting "$1")"
    [[ -n "$set" ]] || set="$(model_cache_setting "$1")"
    _model_cache_path "$1" "${set:-cache}/$2"
}

# model_cache_hub_dir ROOT / model_cache_vllm_dir ROOT / model_cache_weights_dir ROOT / model_cache_sam3_dir ROOT:
# the host folder compose mounts for each (absolute). The weights are the install's own, store or not.
model_cache_hub_dir() {
    _model_downloaded_dir "$1" huggingface
}

model_cache_vllm_dir() {
    _model_downloaded_dir "$1" vllm
}

model_cache_weights_dir() {
    local set
    set="$(model_cache_setting "$1")"
    _model_cache_path "$1" "${set:-cache}/pytorch_models"
}

model_cache_sam3_dir() {
    _model_downloaded_dir "$1" sam3
}

# model_cache_engine_dirs ROOT: the folders `engine-build` keeps between runs, one per line: the timing caches
# (plan 09 section 4.2), the prepared graphs and the built engines.
model_cache_engine_dirs() {
    local set name
    set="$(model_cache_setting "$1")"
    for name in tensorrt_timing prepared engines; do
        _model_cache_path "$1" "${set:-cache}/${name}"
    done
}

# model_store_check ROOT: nothing when no store is set. Else the store and its four folders must be there and
# readable, and lie outside what an install writes and uninstall removes. It makes nothing: a missing folder is a
# refusal, never a mkdir or a download into another place.
model_store_check() {
    local store name set real other
    store="$(model_store_setting "$1")"
    [[ -n "$store" ]] || return 0
    [[ "$store" == /* ]] || {
        log_error "OP_MODEL_STORE_DIR ${store} is not an absolute path"; return 1
    }
    for name in pytorch_models huggingface vllm sam3; do
        [[ -d "${store}/${name}" && -r "${store}/${name}" && -x "${store}/${name}" ]] || {
            log_error "the model store ${store} has no readable folder ${name}/ (OP_MODEL_STORE_DIR): nothing is made there; fill the store or unset the setting"
            return 1
        }
    done
    set="$(model_cache_setting "$1")"
    real="$(realpath -m -- "$store")"
    for other in "$(realpath -m -- "$1")" "$(realpath -m -- "$(_model_cache_path "$1" "${set:-cache}")")"; do
        [[ "${real}/" != "${other}/"* && "${other}/" != "${real}/"* ]] || {
            log_error "OP_MODEL_STORE_DIR ${store} must lie outside the install folder and the model cache (${other}): an install writes there and uninstall removes it"
            return 1
        }
    done
}

# model_store_vlm_check ROOT REPO REVISION: with a store set, the VLM's files are in <store>/vllm, in the hub
# cache's layout (https://huggingface.co/docs/huggingface_hub/guides/manage-cache): the config and the weights,
# every shard of an index. vLLM finds them there offline; nothing is downloaded elsewhere.
model_store_vlm_check() {
    local store snapshot name
    local -a files=(config.json)
    store="$(model_store_setting "$1")"
    [[ -n "$store" ]] || return 0
    snapshot="${store}/vllm/hub/models--${2//\//--}/snapshots/$3"
    if [[ -f "${snapshot}/model.safetensors.index.json" ]]; then
        mapfile -t -O 1 files < <(grep -oE '"[^"/]+\.safetensors"' "${snapshot}/model.safetensors.index.json" | tr -d '"' | sort -u)
    else
        files+=(model.safetensors)
    fi
    for name in "${files[@]}"; do
        [[ -f "${snapshot}/${name}" ]] || {
            log_error "the model store does not hold ${snapshot}/${name} (VLM ${2} at ${3}): the store is read-only, put the model there or choose one it holds"
            return 1
        }
    done
}

# model_cache_make_dirs ROOT: create the install's folders above as the invoking user. A set store is checked, and
# its folders are never made.
model_cache_make_dirs() {
    local dir
    local -a dirs
    model_store_check "$1" || return 1
    mapfile -t dirs < <(model_cache_engine_dirs "$1")
    dirs+=("$(model_cache_weights_dir "$1")")
    if [[ -z "$(model_store_setting "$1")" ]]; then
        dirs+=("$(model_cache_hub_dir "$1")" "$(model_cache_vllm_dir "$1")" "$(model_cache_sam3_dir "$1")")
    fi
    for dir in "${dirs[@]}"; do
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
