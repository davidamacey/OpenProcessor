#!/bin/bash
# =============================================================================
# Bind-mount source directories
# =============================================================================
# Docker creates a missing bind-mount source root-owned on the first `up`,
# after which the host user cannot write into it. `openprocessor vlm key set`
# (secrets/vlm) and `make download-test-images` (test_images) both failed
# that way. Create every one of them as the invoking user before compose runs.
# secrets/ holds API keys, so it is created private (mode 700).

# shellcheck source=secrets_control_plane.sh
source "$(dirname "${BASH_SOURCE[0]}")/secrets_control_plane.sh"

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

_mc_say() { echo "[INFO] model cache: $*" >&2; }
_mc_err() { echo "[ERROR] model cache: $*" >&2; }

# _mc_has_files DIR: DIR holds something besides a .gitkeep (a symlink is followed).
_mc_has_files() { [[ -n "$(find "${1}/" -mindepth 1 ! -name .gitkeep -print -quit 2> /dev/null)" ]]; }

# _mc_drop_old DIR: remove an old weights folder that holds no file of its own (a symlink: only the link).
_mc_drop_old() {
    if [[ -L "$1" ]]; then
        rm -- "$1"
    else
        rm -rf -- "$1"
    fi
}

# _mc_count_files DIR: the number of files under DIR (a symlink is followed).
_mc_count_files() { find "${1}/" -type f | wc -l; }

# model_cache_move_weights ROOT [--dry-run]: the 0.8.0 upgrade of the weights folder. 0.7.0 kept the source weights
# in ROOT/pytorch_models; with no OP_MODEL_CACHE_DIR they now live in ROOT/cache/pytorch_models. The weights are
# downloads and uploads that cannot always be fetched again, so nothing here can lose a file:
#   * on one disk the folder is renamed (mv), which is atomic; across disks it is copied beside the target, compared
#     byte for byte (diff -r) and only then removed from the old place, so an interrupted run leaves the old folder whole;
#   * both places holding files is refused (naming both), nothing touched; two identical places (an earlier run
#     stopped between the copy and the removal) end with the old one removed;
#   * a symlinked old folder is recreated as a symlink to the same target.
# A set OP_MODEL_CACHE_DIR (in .env or the environment) means the weights never lived in ROOT/pytorch_models for
# this install: nothing moves. A second run finds no old folder and does nothing.
# Deleted with the other 0.8.0 upgrade code (model_renames.sh) in the release after next.
model_cache_move_weights() {
    local root="$1" dry=no src dst cache target part count
    [[ "${2:-}" == --dry-run ]] && dry=yes
    [[ -z "${OP_MODEL_CACHE_DIR:-}" && -z "$(model_cache_setting "$root")" ]] || return 0
    src="${root}/pytorch_models"
    cache="${root}/cache"
    dst="${cache}/pytorch_models"
    [[ -e "$src" || -L "$src" ]] || return 0
    [[ -d "$src" ]] || {
        _mc_err "${src} is not a folder; move it by hand to ${dst} and run again"
        return 1
    }
    if [[ -e "$dst" || -L "$dst" ]]; then
        if [[ -L "$dst" || ! -d "$dst" ]]; then
            _mc_err "${dst} exists and is not a plain folder; the weights stay in ${src}; fix ${dst} and run again"
            return 1
        fi
        if _mc_has_files "$dst"; then
            if _mc_has_files "$src"; then
                if diff -r -q -- "${src}/" "${dst}/" > /dev/null 2>&1; then
                    if [[ "$dry" == yes ]]; then
                        _mc_say "DRY: would remove ${src}: ${dst} holds the same files"
                        return 0
                    fi
                    _mc_drop_old "$src"
                    _mc_say "removed ${src}: ${dst} holds the same files"
                    return 0
                fi
                _mc_err "both ${src} and ${dst} hold files and they differ; keep the weights you want in ${dst}, move the rest in by hand, and run again. Nothing was changed"
                return 1
            fi
            if [[ "$dry" == yes ]]; then
                _mc_say "DRY: would remove ${src}: it holds no files and ${dst} has the weights"
                return 0
            fi
            _mc_drop_old "$src"
            _mc_say "removed ${src}: it held no files and ${dst} has the weights"
            return 0
        fi
    fi
    count="$(_mc_count_files "$src")"
    if [[ "$dry" == yes ]]; then
        _mc_say "DRY: would move ${src} to ${dst} (${count} files)"
        return 0
    fi
    mkdir -p -- "$cache" || {
        _mc_err "cannot create ${cache}"
        return 1
    }
    if [[ -d "$dst" ]]; then
        rm -f -- "${dst}/.gitkeep"
        rmdir -- "$dst" || {
            _mc_err "cannot replace the empty folder ${dst}"
            return 1
        }
    fi
    if [[ -L "$src" ]]; then
        target="$(readlink -f -- "$src")"
        if ! ln -s -- "$target" "$dst" || [[ "$(readlink -f -- "$dst")" != "$target" ]]; then
            rm -f -- "$dst"
            _mc_err "could not link ${dst} to ${target}; ${src} is unchanged"
            return 1
        fi
        rm -- "$src"
        _mc_say "moved the link ${src} to ${dst}: it still points at ${target} (${count} files)"
        return 0
    fi
    if [[ "$(stat -c %d -- "$src")" == "$(stat -c %d -- "$cache")" ]]; then
        mv -- "$src" "$dst" || {
            _mc_err "could not move ${src} to ${dst}"
            return 1
        }
    else
        part="${cache}/pytorch_models.moving"
        rm -rf -- "$part"
        if ! cp -a -- "$src" "$part" || ! diff -r -q -- "$src" "$part" > /dev/null 2>&1; then
            rm -rf -- "$part"
            _mc_err "the copy of ${src} did not match; ${src} is unchanged and nothing was lost"
            return 1
        fi
        mv -- "$part" "$dst" || {
            _mc_err "could not put the verified copy at ${dst}; ${src} is unchanged"
            return 1
        }
        rm -rf -- "$src"
    fi
    _mc_say "moved the weights ${src} to ${dst} (${count} files)"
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
