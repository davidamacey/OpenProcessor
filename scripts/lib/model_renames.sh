#!/bin/bash
# =============================================================================
# model_renames.sh - the 0.8.0 upgrade of the plate model names on an existing install
# =============================================================================
# Sourced by setup-openprocessor.sh next to retired_env.sh, after migrate_retired_env. The plate detector and
# the plate reader were called identity_text_detector and identity_text_reader. Without this step `models
# install` finds no supplied detector at the new path, skips the group with a warning and the install goes on:
# plate finding would silently turn off and the owner's own detector would look lost.
#
# It moves data once and never makes an old name work at runtime, so it is not a compatibility shim. It is
# deleted with the other 0.8.0 upgrade code (retired_env.sh's migrate_retired_env) in the release after next.
#
#   * The supplied source, <model cache>/pytorch_models/OLD/OLD.{pt,onnx}, is COPIED to NEW/NEW.<ext> and the
#     two files are compared by SHA-256. The old copy is never moved or deleted: the cache may be shared with an
#     install that is not upgraded yet, and the detector is small and irreplaceable.
#   * The converted model, models/OLD/1, moves to models/NEW/1; the seed files the installer wrote are removed
#     and the old folder goes when nothing else is in it.
#   * OP_MODEL_PRELOAD in .env (and .install/managed.env) has the old names replaced as whole tokens (the old file is kept as
#     .env.pre-0.8.0, mode 600, the first one kept).
#
# Needs bind_dirs.sh sourced first (model_cache_weights_dir).

[[ -n "${_MODEL_RENAMES_SH_LOADED:-}" ]] && return 0
_MODEL_RENAMES_SH_LOADED=1

# OLD|NEW
RENAMED_MODELS=(
    "identity_text_detector|plate_detector"
    "identity_text_reader|plate_reader"
)

# The files the installer's seed step writes into models/NAME (scripts/lib/model_setup.sh).
_MODEL_RENAMES_SEED_FILES=(config.pbtxt labels.txt MODEL_VERSION)

_mr_say() { echo "[INFO] model rename: $*" >&2; }
_mr_err() { echo "[ERROR] model rename: $*" >&2; }

# _mr_copy_source OLD NEW WEIGHTS_DIR DRY -- copy each supplied source file of OLD to its NEW path.
_mr_copy_source() {
    local old="$1" new="$2" dir="$3" dry="$4" ext src dst
    for ext in pt onnx; do
        src="${dir}/${old}/${old}.${ext}"
        dst="${dir}/${new}/${new}.${ext}"
        [[ -f "$src" ]] || continue
        if [[ -f "$dst" ]]; then
            if [[ "$(sha256sum < "$src")" == "$(sha256sum < "$dst")" ]]; then
                continue
            fi
            _mr_err "${dst} exists and differs from ${src}; keep the one you want at ${dst} and run the upgrade again"
            return 1
        fi
        if [[ "$dry" == yes ]]; then
            _mr_say "DRY: would copy ${src} to ${dst} (the old copy stays)"
            continue
        fi
        mkdir -p -- "$(dirname -- "$dst")"
        cp -p -- "$src" "$dst"
        if [[ "$(sha256sum < "$src")" != "$(sha256sum < "$dst")" ]]; then
            rm -f -- "$dst"
            _mr_err "the copy of ${src} to ${dst} does not match its SHA-256; nothing was changed"
            return 1
        fi
        _mr_say "copied ${src} to ${dst}; the old copy stays where it is"
    done
}

# _mr_move_model OLD NEW ROOT DRY -- move the converted model folder and clean the seed files.
_mr_move_model() {
    local old="$1" new="$2" root="$3" dry="$4" seed left
    local from="${root}/models/${old}" to="${root}/models/${new}"
    [[ -d "$from" ]] || return 0
    if [[ -d "${from}/1" && -d "${to}/1" ]]; then
        _mr_err "both ${from}/1 and ${to}/1 exist; keep the one you want, remove the other and run the upgrade again"
        return 1
    fi
    if [[ "$dry" == yes ]]; then
        [[ -d "${from}/1" ]] && _mr_say "DRY: would move ${from}/1 to ${to}/1 and remove ${from}"
        return 0
    fi
    if [[ -d "${from}/1" ]]; then
        mkdir -p -- "$to"
        mv -- "${from}/1" "${to}/1"
        _mr_say "moved ${from}/1 to ${to}/1"
    fi
    for seed in "${_MODEL_RENAMES_SEED_FILES[@]}"; do
        rm -f -- "${from}/${seed}"
    done
    if rmdir -- "$from" 2> /dev/null; then
        return 0
    fi
    left="$(find "$from" -mindepth 1 -maxdepth 1 -printf '%f ')"
    _mr_say "${from} still holds files the installer did not write (${left% }); they stay"
}

# _mr_rewrite_preload FILE DRY -- replace the old names in OP_MODEL_PRELOAD as whole comma-separated tokens.
_mr_rewrite_preload() {
    local file="$1" dry="$2" entry map="" tmp
    [[ -f "$file" ]] || return 0
    for entry in "${RENAMED_MODELS[@]}"; do
        map+="${entry%%|*}=${entry#*|};"
    done
    tmp="$(mktemp "${file}.XXXXXX")"
    awk -v map="$map" '
        BEGIN { n = split(map, pairs, ";"); for (i = 1; i <= n; i++) { split(pairs[i], kv, "="); if (kv[1] != "") rename[kv[1]] = kv[2] } }
        { i = index($0, "=") }
        i > 1 && substr($0, 1, i - 1) == "OP_MODEL_PRELOAD" {
            v = substr($0, i + 1); q = ""
            if (v ~ /^["\047]/) { q = substr(v, 1, 1); v = substr(v, 2); sub(q "$", "", v) }
            m = split(v, tok, ","); out = ""; split("", seen)
            for (j = 1; j <= m; j++) {
                core = tok[j]
                if (core in rename) core = rename[core]
                # a list with both names of one model would name it twice, which the engine refuses
                if (core != "" && (core in seen)) continue
                seen[core] = 1
                out = out (j > 1 ? "," : "") core
            }
            print substr($0, 1, i) q out q; next
        }
        { print }
    ' "$file" > "$tmp"
    if cmp -s "$file" "$tmp"; then
        rm -f -- "$tmp"
        return 0
    fi
    if [[ "$dry" == yes ]]; then
        rm -f -- "$tmp"
        _mr_say "DRY: would rename the plate models in OP_MODEL_PRELOAD of ${file}, keeping ${file}.pre-0.8.0"
        return 0
    fi
    if [[ ! -e "${file}.pre-0.8.0" ]]; then
        (
            umask 077
            cp -p -- "$file" "${file}.pre-0.8.0"
        )
        chmod 600 "${file}.pre-0.8.0"
    fi
    cat -- "$tmp" > "$file"
    rm -f -- "$tmp"
    _mr_say "${file}: the plate models in OP_MODEL_PRELOAD have their new names"
}

# migrate_model_renames ROOT [--dry-run] -- the upgrade of an install at ROOT. Returns 1 (naming the paths)
# when a different file or folder is already at a new name; changes nothing for that model.
migrate_model_renames() {
    local root="$1" dry=no entry old new dir
    [[ "${2:-}" == --dry-run ]] && dry=yes
    dir="$(model_cache_weights_dir "$root")"
    for entry in "${RENAMED_MODELS[@]}"; do
        old="${entry%%|*}"
        new="${entry#*|}"
        _mr_copy_source "$old" "$new" "$dir" "$dry" || return 1
        _mr_move_model "$old" "$new" "$root" "$dry" || return 1
    done
    _mr_rewrite_preload "${root}/.env" "$dry"
    # 0.7.0 recorded the computed list in managed.env too; with the old names there, the renamed .env copy would differ
    # from it and stay as a person's override.
    _mr_rewrite_preload "${root}/.install/managed.env" "$dry"
}
