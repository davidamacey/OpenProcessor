#!/bin/bash
# =============================================================================
# legacy_models.sh - the 0.8.0 upgrade of detectors uploaded or promoted in 0.7.0
# =============================================================================
# Sourced by setup-openprocessor.sh next to model_renames.sh (needs model_setup.sh sourced first, and dc() for the
# conversion). A detector made by POST /models/upload or by promoting a training run has, in 0.7.0, only a
# TensorRT engine (models/NAME/VERSION/model.plan), which the 0.8.0 engine cannot load, and the engine refuses to
# start when a model it cannot load is in OP_MODEL_PRELOAD. So the upgrade does two things:
#
#   1. legacy_models_hold (before the engine starts): every model whose served (highest) version holds only a
#      model.plan, and that no model group installs, is taken out of OP_MODEL_PRELOAD (the .env is kept as
#      .env.pre-0.8.0, as for every other upgrade edit) and written to .install/legacy_models.tsv with whether it
#      was preloaded.
#   2. legacy_models_convert (once the stack is healthy, because a promoted model's checkpoint is found through the
#      database): export/convert_legacy.py in the model-export-worker image converts each again, in the SAME version
#      folder (same version number, the old engine file stays), from the weights the upload kept or from the
#      checkpoint of the run behind the live promotion, and keeps that checkpoint beside the weights. The TensorRT
#      engines of the converted models are then built from it by the engines step (_ms_engines_build, when the
#      executor uses TensorRT): the installer's engines group ran before them, when they had no weights yet. A
#      converted model that was preloaded goes back into OP_MODEL_PRELOAD. A model that cannot be converted stays
#      out of the list and is named by legacy_models_summary with what to do.
#
# legacy_models_preload_trim is the third step: a start list a person wrote is carried from 0.7.0, whose server went on
# past a model it could not load, so the names with no installed weights leave it before the engine starts.
#
# Nothing here is a compatibility shim: it moves data once and is deleted with the other 0.8.0 upgrade code.
# State file rows: NAME<TAB>held|failed|skipped<TAB>1 if it was in OP_MODEL_PRELOAD<TAB>detail.

[[ -n "${_LEGACY_MODELS_SH_LOADED:-}" ]] && return 0
_LEGACY_MODELS_SH_LOADED=1

# Set by legacy_models_preload_trim: the names it took out of the start list, comma separated.
LEGACY_PRELOAD_DROPPED=""

# Set to 1 by legacy_models_convert when it put a model back into OP_MODEL_PRELOAD: the caller brings the stack up again.
# shellcheck disable=SC2034  # read by setup-openprocessor.sh
LEGACY_MODELS_RESTORED=0

_lm_say() { echo "[INFO] legacy models: $*" >&2; }
_lm_warn() { echo "[WARN] legacy models: $*" >&2; }

_lm_state() { echo "${1}/.install/legacy_models.tsv"; }

# _lm_preload_names ROOT -> the names of the last OP_MODEL_PRELOAD assignment of ROOT/.env, one per line, without
# the spaces around them (the engine trims them too).
_lm_preload_names() {
    [[ -f "${1}/.env" ]] || return 0
    awk '
        { i = index($0, "=") }
        i > 1 && substr($0, 1, i - 1) == "OP_MODEL_PRELOAD" { v = substr($0, i + 1); seen = 1 }
        END {
            if (!seen) exit
            gsub(/["\047]/, "", v); n = split(v, tok, ",")
            for (j = 1; j <= n; j++) {
                gsub(/^[[:space:]]+|[[:space:]]+$/, "", tok[j])
                if (tok[j] != "") print tok[j]
            }
        }
    ' "${1}/.env"
}

# _lm_edit_preload ROOT drop|add|unset [NAME] -- rewrite the OP_MODEL_PRELOAD line (the last assignment) of ROOT/.env:
# drop or add one whole comma-separated name (add writes the line again when there is none), or remove the line. The
# first edit keeps .env.pre-0.8.0 (mode 600), the one the other upgrade edits keep.
_lm_edit_preload() {
    local root="$1" op="$2" name="${3:-}" file tmp
    file="${root}/.env"
    [[ -f "$file" ]] || return 0
    tmp="$(mktemp "${file}.XXXXXX")"
    awk -v op="$op" -v name="$name" '
        { lines[NR] = $0; i = index($0, "="); if (i > 1 && substr($0, 1, i - 1) == "OP_MODEL_PRELOAD") last = NR }
        END {
            for (r = 1; r <= NR; r++) {
                if (r != last) { print lines[r]; continue }
                if (op == "unset") continue
                i = index(lines[r], "="); v = substr(lines[r], i + 1)
                q = ""; if (v ~ /^["\047]/) { q = substr(v, 1, 1); v = substr(v, 2) }
                if (q != "" && v ~ /["\047]$/) v = substr(v, 1, length(v) - 1)
                m = split(v, tok, ","); out = ""; found = 0
                for (j = 1; j <= m; j++) {
                    gsub(/^[[:space:]]+|[[:space:]]+$/, "", tok[j])
                    if (tok[j] == "") continue
                    if (tok[j] == name) { found = 1; if (op == "drop") continue }
                    out = out (out == "" ? "" : ",") tok[j]
                }
                if (op == "add" && !found) out = out (out == "" ? "" : ",") name
                print substr(lines[r], 1, i) q out q
            }
            # the trim removed an emptied list; a converted detector still goes back into it
            if (op == "add" && !last) print "OP_MODEL_PRELOAD=" name
        }
    ' "$file" > "$tmp"
    if cmp -s "$file" "$tmp"; then
        rm -f -- "$tmp"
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
}

# _lm_set ROOT NAME STATE PRELOADED DETAIL -- upsert one row of the state file; STATE remove drops it.
_lm_set() {
    local file tmp
    file="$(_lm_state "$1")"
    mkdir -p -- "$(dirname -- "$file")"
    tmp="$(mktemp "${file}.XXXXXX")"
    {
        [[ -f "$file" ]] && awk -F'\t' -v n="$2" '$1 != n' "$file"
        [[ "$3" == remove ]] || printf '%s\t%s\t%s\t%s\n' "$2" "$3" "$4" "$5"
    } > "$tmp" || true
    mv -- "$tmp" "$file"
}

# _lm_field ROOT NAME N -- field N of NAME's row (empty without a row).
_lm_field() {
    local file
    file="$(_lm_state "$1")"
    [[ -f "$file" ]] || return 0
    awk -F'\t' -v n="$2" -v f="$3" '$1 == n { print $f }' "$file"
}

# _lm_top_version DIR -> the highest version folder of a model, the one the engine serves.
_lm_top_version() {
    find "$1" -mindepth 1 -maxdepth 1 -type d -regex '.*/[0-9]+' -printf '%f\n' | sort -n | tail -n 1
}

# _lm_loadable ROOT NAME -- 0 when the frame engine can load NAME: its config, and the converted pair in the version
# it serves.
_lm_loadable() {
    local dir="${1}/models/${2}" top
    [[ "$2" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ && -f "${dir}/config.pbtxt" ]] || return 1
    top="$(_lm_top_version "$dir")"
    [[ -n "$top" && -f "${dir}/${top}/model.json" && -f "${dir}/${top}/model.safetensors" ]]
}

# legacy_models_preload_trim ROOT -- an upgraded start list names only models the engine can load: 0.7.0's server went
# on past one it could not, this engine does not start. A list with nothing left is removed, so the installer's
# computed value applies. Run after the model setup and before the engine starts.
legacy_models_preload_trim() {
    local root="$1" name list=""
    local -a gone=()
    while IFS= read -r name; do
        [[ -z "$name" ]] || _lm_loadable "$root" "$name" || gone+=("$name")
    done < <(_lm_preload_names "$root")
    ((${#gone[@]})) || return 0
    for name in "${gone[@]}"; do
        _lm_edit_preload "$root" drop "$name"
        list+="${list:+, }${name}"
    done
    [[ -n "$(_lm_preload_names "$root")" ]] || _lm_edit_preload "$root" unset
    # shellcheck disable=SC2034  # read by print_summary (install_summary.sh)
    LEGACY_PRELOAD_DROPPED="$list"
    _lm_say "OP_MODEL_PRELOAD: took out ${list} (no installed weights, so the engine would not start); each loads on first use once installed"
}

# legacy_models_find ROOT -> the models whose served (highest) version holds a model.plan and no converted model
# (model.json and model.safetensors), except the ones a model group installs (the groups convert those).
legacy_models_find() {
    local root="$1" dir name top group model
    local -A own=()
    for group in "${MODEL_SETUP_ALL_GROUPS[@]}"; do
        for model in $(model_setup_group_models "$group"); do
            own["$model"]=1
        done
    done
    for dir in "${root}"/models/*/; do
        [[ -d "$dir" ]] || continue
        name="$(basename -- "$dir")"
        [[ -z "${own[$name]:-}" ]] || continue
        top="$(_lm_top_version "$dir")"
        [[ -n "$top" && -f "${dir}${top}/model.plan" ]] || continue
        [[ -f "${dir}${top}/model.json" && -f "${dir}${top}/model.safetensors" ]] && continue
        echo "$name"
    done
}

# legacy_models_hold ROOT [--dry-run] -- take the found models out of OP_MODEL_PRELOAD and record them.
legacy_models_hold() {
    local root="$1" dry=no name was prior preload
    [[ "${2:-}" == --dry-run ]] && dry=yes
    while IFS= read -r name; do
        [[ -n "$name" ]] || continue
        was=0
        preload="$(_lm_preload_names "$root")"
        grep -qx -- "$name" <<< "$preload" && was=1
        prior="$(_lm_field "$root" "$name" 3)"
        [[ "$prior" == 1 ]] && was=1
        if [[ "$dry" == yes ]]; then
            _lm_say "DRY: ${name} holds only a 0.7.0 engine; it would be converted again once the stack is healthy$([[ $was == 1 ]] && echo ", and be out of OP_MODEL_PRELOAD until then")"
            continue
        fi
        [[ "$was" == 0 ]] || _lm_edit_preload "$root" drop "$name"
        _lm_set "$root" "$name" held "$was" "waiting for the conversion"
        _lm_say "${name} holds only a 0.7.0 engine, which this release cannot load: it is converted again once the stack is healthy$([[ $was == 1 ]] && echo " (out of OP_MODEL_PRELOAD until then)")"
    done < <(legacy_models_find "$root")
}

# legacy_models_convert ROOT -- convert every recorded model that is not converted yet. Needs dc() and the stack up.
# Sets LEGACY_MODELS_RESTORED=1 when a model went back into OP_MODEL_PRELOAD. Never fails the install: what is
# left is named by legacy_models_summary.
legacy_models_convert() {
    local root="$1" file log out status name detail was engines_rc=0
    local -a names=() converted=()
    LEGACY_MODELS_RESTORED=0
    file="$(_lm_state "$root")"
    [[ -s "$file" ]] || return 0
    mapfile -t names < <(cut -f1 "$file")
    ((${#names[@]})) || return 0
    mkdir -p -- "${root}/.install/logs"
    log="${root}/.install/logs/legacy_models.log"
    _lm_say "converting again: ${names[*]}"
    out="$(dc run --rm --no-deps -T --entrypoint python model-export-worker /app/export/convert_legacy.py "${names[@]}" 2> "$log")" || true
    for name in "${names[@]}"; do
        status="$(awk -F'\t' -v n="$name" '$2 == n && ($1 == "converted" || $1 == "failed" || $1 == "skipped") { print $1 }' <<< "$out" | tail -n 1)"
        detail="$(awk -F'\t' -v n="$name" '$2 == n && ($1 == "converted" || $1 == "failed" || $1 == "skipped") { print $3 }' <<< "$out" | tail -n 1)"
        was="$(_lm_field "$root" "$name" 3)"
        case "$status" in
            converted)
                [[ "$was" != 1 ]] || {
                    _lm_edit_preload "$root" add "$name"
                    # shellcheck disable=SC2034  # read by setup-openprocessor.sh
                    LEGACY_MODELS_RESTORED=1
                }
                _lm_set "$root" "$name" remove "$was" ""
                converted+=("$name")
                _lm_say "${name} is converted (version ${detail}, in place)$([[ $was == 1 ]] && echo "; back in OP_MODEL_PRELOAD")"
                ;;
            failed | skipped)
                _lm_set "$root" "$name" "$status" "$was" "$detail"
                _lm_warn "${name}: ${detail}"
                ;;
            *)
                _lm_set "$root" "$name" failed "$was" "the conversion did not run (see ${log})"
                _lm_warn "${name}: the conversion did not run (see ${log})"
                ;;
        esac
    done
    ((${#converted[@]})) || return 0
    model_setup_engines_enabled || engines_rc=$?
    ((engines_rc == 1)) && return 0
    # the engines of the converted models, as the engines group builds every other model's (a failure is named
    # and the install goes on: the auto executor serves the model on rust, ./openprocessor models engines retries)
    _ms_retry3 legacy_engines _ms_engines_build "${converted[@]}" \
        || _lm_warn "the TensorRT engines of ${converted[*]} were not built; run ./openprocessor models engines"
}

# legacy_models_summary ROOT -- the installer's summary lines for what is still not converted.
legacy_models_summary() {
    local file name state was detail
    file="$(_lm_state "$1")"
    [[ -s "$file" ]] || return 0
    echo ""
    echo "  Detectors from 0.7.0 that are not converted (this release cannot load a 0.7.0 engine; they stay out of OP_MODEL_PRELOAD):"
    while IFS=$'\t' read -r name state was detail; do
        case "$state" in
            held) echo "    ${name}: not converted yet; run ./setup-openprocessor.sh --repair once the stack is healthy" ;;
            *) echo "    ${name}: ${detail}" ;;
        esac
    done < "$file"
    echo "    after fixing one, ./setup-openprocessor.sh --repair converts it and puts it back into OP_MODEL_PRELOAD"
}
