#!/bin/bash
# =============================================================================
# weights_move.sh - the 0.8.0 upgrade of the weights folder: ./pytorch_models -> ./cache/pytorch_models
# =============================================================================
# Sourced by bind_dirs.sh (so by the installer, the CLI and scripts/setup.sh). 0.7.0 kept the source weights in
# ROOT/pytorch_models; with no OP_MODEL_CACHE_DIR they now live in ROOT/cache/pytorch_models (model_cache_weights_dir).
# The weights are downloads and uploads that cannot always be fetched again, so nothing here may lose a file:
#   * the folder is renamed on one disk (mv, atomic); across disks it is copied beside the target, compared byte for
#     byte and removed from the old place only afterwards, after the free space was checked;
#   * the old folder is dropped only when it holds no file, or when every file in it is in the new place with the
#     same bytes (a run stopped between the copy and the removal ends here, nothing is copied twice);
#   * both places holding different files is refused, naming both, and nothing is touched;
#   * the old and the new place being the same folder (cache -> ., a bind mount, one inside the other) is refused
#     before anything is removed; two symlinks to one target are the finished state;
#   * a symlinked old folder is recreated as a symlink to the same target;
#   * a step the user may not do (0.7.0 handed the folder to uid 1000) stops with the exact command to run as that
#     user, and nothing is lost.
# A set OP_MODEL_CACHE_DIR (in .env or the environment) means the weights never lived in ROOT/pytorch_models for this
# install: nothing moves. A second run finds no old folder and does nothing.
#
# Needs bind_dirs.sh (model_cache_setting). Deleted with the other 0.8.0 upgrade code (model_renames.sh) in the
# release after next.

[[ -n "${_WEIGHTS_MOVE_SH_LOADED:-}" ]] && return 0
_WEIGHTS_MOVE_SH_LOADED=1

_mc_say() { echo "[INFO] model cache: $*" >&2; }
_mc_err() { echo "[ERROR] model cache: $*" >&2; }

# _mc_perm_hint COMMAND...: what to run, as the user the files belong to, when this user may not.
_mc_perm_hint() {
    local cmd
    cmd="$(printf '%q ' "$@")"
    _mc_err "if the folder belongs to another user (0.7.0 handed it to uid 1000; you are uid $(id -u)), run as that user or root: ${cmd% } ; then run this again. Nothing was lost"
}

# _mc_has_files DIR: DIR holds a file, a link or anything but empty folders and .gitkeep (a symlink is followed). A
# folder that cannot be read counts as holding files: it is never treated as empty.
_mc_has_files() {
    local found rc=0
    found="$(find "${1}/" -mindepth 1 ! -type d ! -name .gitkeep -print -quit 2> /dev/null)" || rc=$?
    [[ -n "$found" || "$rc" -ne 0 ]]
}

# _mc_is_subset A B: every file and link under A is under B with the same bytes (or the same link target).
_mc_is_subset() {
    local rel
    while IFS= read -r -d '' rel; do
        if [[ -L "${1}/${rel}" ]]; then
            [[ -L "${2}/${rel}" && "$(readlink -- "${1}/${rel}")" == "$(readlink -- "${2}/${rel}")" ]] || return 1
        elif [[ -f "${2}/${rel}" && ! -L "${2}/${rel}" ]]; then
            cmp -s -- "${1}/${rel}" "${2}/${rel}" || return 1
        else
            return 1
        fi
    done < <(find "${1}/" -mindepth 1 ! -type d ! -name .gitkeep -printf '%P\0' 2> /dev/null)
}

# _mc_drop_old DIR: remove an old weights folder that holds nothing the new place lacks (a symlink: only the link).
# A read-only folder (the copy kept its mode) is made writable first: rm cannot empty it otherwise.
_mc_drop_old() {
    if [[ -L "$1" ]]; then
        rm -- "$1"
    else
        chmod -R u+rwX -- "$1" 2> /dev/null || true
        rm -rf -- "$1"
    fi
}

# _mc_clear_empty DIR: remove the .gitkeep files and the empty folders under DIR, DIR included.
_mc_clear_empty() {
    find "$1" -name .gitkeep -type f -delete
    find "$1" -depth -type d -empty -delete
}

# _mc_count_files DIR: the number of files under DIR (a symlink is followed); only for the log line, so it never fails.
_mc_count_files() { { find "${1}/" -type f 2> /dev/null || true; } | wc -l; }

# _mc_existing_parent PATH: PATH, or the nearest parent that exists.
_mc_existing_parent() {
    local p="$1"
    while [[ ! -e "$p" ]]; do p="$(dirname -- "$p")"; done
    echo "$p"
}

# _mc_rename SRC DST: the move on one disk.
_mc_rename() {
    mv -- "$1" "$2" || {
        _mc_err "could not move ${1} to ${2}"
        _mc_perm_hint mv -- "$1" "$2"
        return 1
    }
}

# _mc_copy_across SRC DST: the move across disks: space check, copy beside the target, compare, rename, remove.
_mc_copy_across() {
    local src="$1" dst="$2" cache part
    cache="$(dirname -- "$dst")"
    part="${cache}/pytorch_models.moving"
    rm -rf -- "$part"
    if ! cp -a -- "$src" "$part" || ! diff -r -q -- "$src" "$part" > /dev/null 2>&1; then
        rm -rf -- "$part"
        _mc_err "the copy of ${src} did not match or could not be made; ${src} is unchanged and nothing was lost"
        _mc_perm_hint cp -a -- "$src" "$part"
        return 1
    fi
    mv -- "$part" "$dst" || {
        _mc_err "could not put the verified copy at ${dst}; ${src} is unchanged"
        return 1
    }
    _mc_drop_old "$src" || {
        _mc_err "the weights are now at ${dst} but ${src} could not be removed; the next run finishes it"
        _mc_perm_hint rm -rf -- "$src"
        return 1
    }
}

# _mc_space_check SRC CACHE: the copy across disks needs the size of SRC free where CACHE is.
_mc_space_check() {
    local where need_kib free_kib
    where="$(_mc_existing_parent "$2")"
    need_kib="$(du -sk -- "$1" 2> /dev/null | cut -f1 || true)"
    free_kib="$(df -Pk -- "$where" 2> /dev/null | awk 'NR == 2 { print $4 }' || true)"
    [[ "$need_kib" =~ ^[0-9]+$ && "$free_kib" =~ ^[0-9]+$ ]] || return 0
    if ((free_kib < need_kib)); then
        _mc_err "${1} is on another disk than ${2}: the move copies it first and needs $(((need_kib + 1048575) / 1048576)) GB free at ${where}, which has $((free_kib / 1048576)) GB. Free the space, or move the folder there by hand; nothing was changed"
        return 1
    fi
}

# model_cache_move_weights ROOT [--dry-run]: see the header.
model_cache_move_weights() {
    local root="$1" dry=no src dst cache target count rs rd cross=no note=''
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
    rs="$(realpath -m -- "$src")"
    rd="$(realpath -m -- "$dst")"
    if [[ "$rs" == "$rd" || "$src" -ef "$dst" ]]; then
        if [[ -L "$src" ]]; then
            if [[ "$dry" == yes ]]; then
                _mc_say "DRY: would remove the link ${src}: it points at ${dst}"
                return 0
            fi
            rm -- "$src"
            _mc_say "removed the link ${src}: it points at ${dst}"
            return 0
        fi
        _mc_err "${src} and ${dst} are the same folder (a link or a mount makes one of them the other); nothing was changed. Make ${dst} its own folder, or put OP_MODEL_CACHE_DIR in .env"
        return 1
    fi
    if [[ "$rs" == "$rd"/* || "$rd" == "$rs"/* ]]; then
        _mc_err "${src} and ${dst} lie one inside the other; nothing was changed. Move one of them away, or put OP_MODEL_CACHE_DIR in .env"
        return 1
    fi
    if ! _mc_has_files "$src"; then
        if [[ "$dry" == yes ]]; then
            _mc_say "DRY: would remove ${src}: it holds no files"
            return 0
        fi
        _mc_drop_old "$src" || {
            _mc_err "could not remove the empty ${src}"
            return 1
        }
        _mc_say "removed ${src}: it held no files"
        return 0
    fi
    if [[ -e "$dst" || -L "$dst" ]]; then
        if [[ -L "$dst" || ! -d "$dst" ]]; then
            _mc_err "${dst} exists and is not a plain folder; the weights stay in ${src}; fix ${dst} and run again"
            return 1
        fi
        if _mc_has_files "$dst"; then
            if _mc_is_subset "$src" "$dst"; then
                if [[ "$dry" == yes ]]; then
                    _mc_say "DRY: would remove ${src}: every file in it is in ${dst} with the same bytes"
                    return 0
                fi
                _mc_drop_old "$src" || {
                    _mc_err "could not remove ${src}"
                    _mc_perm_hint rm -rf -- "$src"
                    return 1
                }
                _mc_say "removed ${src}: every file in it is in ${dst} with the same bytes"
                return 0
            fi
            _mc_err "both ${src} and ${dst} hold files and they differ; keep the weights you want in ${dst}, move the rest in by hand, and run again. Nothing was changed"
            return 1
        fi
    fi
    count="$(_mc_count_files "$src")"
    if [[ ! -L "$src" && "$(stat -c %d -- "$src")" != "$(stat -c %d -- "$(_mc_existing_parent "$cache")")" ]]; then
        cross=yes
        note=', copied: another disk'
        _mc_space_check "$src" "$cache" || return 1
    fi
    if [[ "$dry" == yes ]]; then
        _mc_say "DRY: would move ${src} to ${dst} (${count} files${note})"
        return 0
    fi
    mkdir -p -- "$cache" || {
        _mc_err "cannot create ${cache}"
        _mc_perm_hint mkdir -p -- "$cache"
        return 1
    }
    if [[ -d "$dst" ]]; then
        _mc_clear_empty "$dst"
        [[ ! -e "$dst" ]] || {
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
        rm -- "$src" || {
            _mc_err "${dst} now points at ${target} but the link ${src} could not be removed; the next run finishes it"
            return 1
        }
        _mc_say "moved the link ${src} to ${dst}: it still points at ${target} (${count} files)"
        return 0
    fi
    if [[ "$cross" == yes ]]; then
        _mc_copy_across "$src" "$dst" || return 1
    else
        _mc_rename "$src" "$dst" || return 1
    fi
    _mc_say "moved the weights ${src} to ${dst} (${count} files)"
}
