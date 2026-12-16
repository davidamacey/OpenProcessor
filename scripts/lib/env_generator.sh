#!/bin/bash
# =============================================================================
# env_generator.sh - the one .env generator (ENV-4)
# =============================================================================
# Used by setup-openprocessor.sh (env_create_or_merge) and scripts/setup.sh
# (generate_env_file in config.sh). The file is created from env.template with
# umask 077 and mode 600 before any value is written; a key the file already has
# is never overwritten; a value is never an argument of another process.
#
# Two files hold the settings (docs/design/v080_rust/25_env_minimal_plan.md, section 4.3): .env keeps the starter
# names of env.template and what a person sets; .install/managed.env keeps what the installer computes from the
# host. Compose reads managed.env first and .env second, so a person's value wins. A key goes to .env when the
# starter template names it, to managed.env otherwise (env_is_starter_key, env_set_for_install).

[[ -n "${_ENV_GENERATOR_SH_LOADED:-}" ]] && return 0
_ENV_GENERATOR_SH_LOADED=1

# The library directory by expansion: no `dirname` process per sourced file (a bare name has no slash).
_ENV_GENERATOR_SH_DIR="${BASH_SOURCE[0]}"
[[ "$_ENV_GENERATOR_SH_DIR" == */* ]] && _ENV_GENERATOR_SH_DIR="${_ENV_GENERATOR_SH_DIR%/*}" || _ENV_GENERATOR_SH_DIR=.
# shellcheck source=env_managed_keys.sh
source "${_ENV_GENERATOR_SH_DIR}/env_managed_keys.sh"

# env_get_key FILE KEY -> last value of KEY (exact key match); status 1 when absent
env_get_key() {
    [[ -f "$1" ]] || return 1
    awk -v k="$2" '{ i = index($0, "=") } i > 1 && substr($0, 1, i - 1) == k { v = substr($0, i + 1); f = 1 } END { if (f) print v; exit !f }' "$1"
}

# env_get_keys ARRAY "KEY KEY..." FILE... -> fill the associative array ARRAY (declared by the caller) with the last
# value of each listed KEY over the FILEs in order (a later file wins, exact key match, as env_get_key per file would
# give). A key no file sets is left unset in ARRAY. One awk for any number of keys.
env_get_keys() {
    local -n _egk_out="$1"
    local _egk_keys="$2" _egk_line
    shift 2
    (($# > 0)) || return 0
    while IFS= read -r _egk_line; do
        _egk_out["${_egk_line%%=*}"]="${_egk_line#*=}"
    done < <(awk -v keys="$_egk_keys" '
        BEGIN { n = split(keys, a, " "); for (j = 1; j <= n; j++) want[a[j]] = 1 }
        { i = index($0, "=") }
        i > 1 && (substr($0, 1, i - 1) in want) { v[substr($0, 1, i - 1)] = substr($0, i + 1) }
        END { for (k in v) print k "=" v[k] }' "$@")
}

# env_set_key FILE KEY VALUE -> replace KEY (first occurrence, others dropped) or append it
env_set_key() {
    local file="$1" key="$2" value="$3" dir tmp line found=0
    [[ "$key" =~ ^[A-Z_][A-Z0-9_]*$ ]] || {
        echo "invalid .env key: ${key}" >&2; return 1
    }
    if [[ "$value" == *$'\n'* || "$value" == *$'\r'* ]]; then
        echo "refusing a multi-line value for ${key}" >&2
        return 1
    fi
    [[ "$file" == */* ]] && dir="${file%/*}" || dir=.
    tmp="$(
        umask 077
        mktemp "${dir}/.env.XXXXXX"
    )" || return 1
    if ! {
        if [[ -f "$file" ]]; then
            while IFS= read -r line || [[ -n "$line" ]]; do
                if [[ "$line" == "${key}="* ]]; then
                    ((found == 0)) && printf '%s=%s\n' "$key" "$value"
                    found=1
                else
                    printf '%s\n' "$line"
                fi
            done < "$file"
        fi
        ((found == 0)) && printf '%s=%s\n' "$key" "$value"
        true
    } > "$tmp" || ! mv -f "$tmp" "$file"; then
        rm -f "$tmp"
        return 1
    fi
}

# env_unset_key FILE KEY -> delete every line that assigns KEY; a missing file or key is not an error
env_unset_key() {
    local file="$1" key="$2" dir tmp
    [[ -f "$file" ]] || return 0
    env_get_key "$file" "$key" > /dev/null || return 0
    [[ "$file" == */* ]] && dir="${file%/*}" || dir=.
    tmp="$(
        umask 077
        mktemp "${dir}/.env.XXXXXX"
    )" || return 1
    if ! awk -v k="$key" '{ i = index($0, "=") } !(i > 1 && substr($0, 1, i - 1) == k)' "$file" > "$tmp" || ! mv -f "$tmp" "$file"; then
        rm -f "$tmp"
        return 1
    fi
}

# env_starter_keys TEMPLATE -> the names the starter template lists, assigned or commented out (`# NAME=`)
env_starter_keys() {
    awk '{ s = $0; sub(/^# ?/, "", s) } s ~ /^[A-Z_][A-Z0-9_]*=/ { print substr(s, 1, index(s, "=") - 1) }' "$1"
}

# env_is_starter_key TEMPLATE KEY -> 0 when the starter template lists KEY (the list is read once per process);
# 2 when the template cannot be read, so a missing file is never taken for "no starter name".
_ENV_STARTER_NAMES=""
_ENV_STARTER_TEMPLATE=""
env_is_starter_key() {
    if [[ -z "$_ENV_STARTER_NAMES" || "$_ENV_STARTER_TEMPLATE" != "$1" ]]; then
        local names
        [[ -r "$1" ]] || return 2
        names="$(env_starter_keys "$1")"
        _ENV_STARTER_NAMES=" ${names//$'\n'/ } "
        _ENV_STARTER_TEMPLATE="$1"
    fi
    [[ "$_ENV_STARTER_NAMES" == *" $2 "* ]]
}

# env_set_for_install ROOT KEY VALUE -> a starter name goes to ROOT/.env; any other name is a computed value and
# goes to ROOT/.install/managed.env, and a line of it in .env (a person's old value) is dropped, because .env
# would win over the new one.
env_set_for_install() {
    local root="$1" key="$2" value="$3" rc=0
    env_is_starter_key "${root}/env.template" "$key" || rc=$?
    case "$rc" in
        0) env_set_key "${root}/.env" "$key" "$value" ;;
        1)
            (
                umask 077
                mkdir -p "${root}/.install"
            ) || return 1
            env_set_key "${root}/.install/managed.env" "$key" "$value" && env_unset_key "${root}/.env" "$key"
            ;;
        *)
            echo "cannot read ${root}/env.template" >&2; return 1
            ;;
    esac
}

# env_backup_before_rewrite ENV_FILE -> the rewrite never runs without a backup of the file it replaces (mode 600, from
# the first byte): ENV_FILE.pre-0.8.0 when there is none yet (the first one is the 0.7.0 original and is never
# refreshed), else, when the file differs from it, a dated ENV_FILE.pre-0.8.0.YYYYmmddHHMMSS.
env_backup_before_rewrite() {
    local env_file="$1" dest
    [[ -s "$env_file" ]] || return 0
    dest="${env_file}.pre-0.8.0"
    if [[ -e "$dest" ]]; then
        cmp -s "$env_file" "$dest" && return 0
        dest="${dest}.$(date -u +%Y%m%d%H%M%S)"
    fi
    (
        umask 077
        install -m 600 "$env_file" "$dest"
    )
}

# env_mark_rewritten ENV_FILE -> record that this install's .env is in the 0.8.0 shape (written from the starter file,
# or rewritten from a 0.7.0 one). The rewrite runs for a file without the marker only, never by comparing text. It also
# makes sure .install/managed.env exists, because the backup worker bind-mounts it and a missing source stops the start.
env_mark_rewritten() {
    local dir
    [[ "$1" == */* ]] && dir="${1%/*}/.install" || dir=./.install
    (
        umask 077
        mkdir -p "$dir" && : > "${dir}/env-rewritten-0.8.0" && { [[ -e "${dir}/managed.env" ]] || : > "${dir}/managed.env"; }
    )
}

# The 0.7.0 starter file held these names with these values; a line that still has one is the template's own, not
# something a person set, so the upgrade does not carry it into the new file.
ENV_070_STARTER_DEFAULTS=(
    GPU_PROFILE=standard API_WORKERS=8 EVALUATOR_GPU_ID=0 FRAME_ENGINE_METRICS_PORT=4613
    PROMETHEUS_PORT=4604 GRAFANA_PORT=4605 LOKI_PORT=4606 DCGM_PORT=4610 MLFLOW_PORT=4609
    FLOWER_PORT=4615 SEGMENTER_PORT=4611 VLM_PORT=4612
)

# env_upgrade_rewrite TEMPLATE ENV_FILE -> the one-time rewrite of a 0.7.0 .env (plan 25 section 4.4, step 4): the
# starter template with the old file's values of the starter names filled in, then one block "Your settings kept
# from 0.7.0" with every other uncommented line of the old file that a person set. Dropped: the lines whose value
# equals what the installer computed (.install/managed.env) or the 0.7.0 starter default. The old file stays as
# ENV_FILE.pre-0.8.0 (mode 600, the first one kept). Values are read from the files, never passed as arguments.
env_upgrade_rewrite() {
    local template="$1" env_file="$2" dir managed tmp
    [[ "$env_file" == */* ]] && dir="${env_file%/*}" || dir=.
    managed="${dir}/.install/managed.env"
    [[ -f "$managed" ]] || managed=/dev/null
    env_backup_before_rewrite "$env_file" || return 1
    tmp="$(
        umask 077
        mktemp "${dir}/.env.XXXXXX"
    )" || return 1
    if ! awk -v defaults="${ENV_070_STARTER_DEFAULTS[*]}" '
        function name_of(line,   s) {
            s = line
            sub(/^# ?/, "", s)
            return s ~ /^[A-Z_][A-Z0-9_]*=/ ? substr(s, 1, index(s, "=") - 1) : ""
        }
        BEGIN {
            n = split(defaults, d, " ")
            for (j = 1; j <= n; j++) dflt[substr(d[j], 1, index(d[j], "=") - 1)] = substr(d[j], index(d[j], "=") + 1)
        }
        FILENAME == ARGV[1] { tl[++nt] = $0; if (name_of($0) != "") starter[name_of($0)] = 1; next }
        FILENAME == ARGV[2] { i = index($0, "="); if (i > 1) m[substr($0, 1, i - 1)] = substr($0, i + 1); next }
        {
            i = index($0, "=")
            if (i > 1 && substr($0, 1, i - 1) ~ /^[A-Z_][A-Z0-9_]*$/) {
                k = substr($0, 1, i - 1)
                if (!(k in ov)) order[++no] = k
                ov[k] = substr($0, i + 1)
            } else if (i > 1 && $0 !~ /^[[:space:]]*#/) {
                skipped = skipped " " substr($0, 1, i - 1)
            }
        }
        END {
            if (skipped != "") print "[WARN] not carried over (not NAME=value with an upper-case name; they stay in the .pre-0.8.0 copy):" skipped > "/dev/stderr"
            for (j = 1; j <= nt; j++) {
                nm = name_of(tl[j])
                if (nm != "" && (nm in ov)) print nm "=" ov[nm]; else print tl[j]
            }
            first = 1
            for (j = 1; j <= no; j++) {
                k = order[j]
                if ((k in starter) || ((k in m) && m[k] == ov[k]) || ((k in dflt) && dflt[k] == ov[k] && !(k in m))) continue
                if (first) {
                    print ""
                    print "# --- Your settings kept from 0.7.0 (the whole old file is .env.pre-0.8.0) ---"
                    first = 0
                }
                print k "=" ov[k]
            }
        }' "$template" "$managed" "$env_file" > "$tmp" || ! mv -f "$tmp" "$env_file"; then
        rm -f "$tmp"
        return 1
    fi
    chmod 600 "$env_file"
    # 0.7.0 also recorded the starter names in managed.env; they live in .env now, and a stale copy there would answer
    # for a name a person later deletes from .env.
    if [[ "$managed" != /dev/null ]]; then
        tmp="$(
            umask 077
            mktemp "${dir}/.env.XXXXXX"
        )" || return 1
        if ! awk -v names=" $(env_starter_keys "$template" | tr '\n' ' ')" '{ i = index($0, "="); k = substr($0, 1, i - 1) } !(i > 1 && index(names, " " k " "))' "$managed" > "$tmp" || ! mv -f "$tmp" "$managed"; then
            rm -f "$tmp"
            return 1
        fi
    fi
    local kept k
    local -a override=()
    kept=" $(awk '/^# --- Your settings kept from 0.7.0/ { f = 1; next } f && /^[A-Z_][A-Z0-9_]*=/ { print substr($0, 1, index($0, "=") - 1) }' "$env_file" | tr '\n' ' ') "
    for k in "${ENV_MANAGED_KEYS[@]}"; do
        [[ "$kept" == *" $k "* ]] && override+=("$k")
    done
    echo "rewrote ${env_file} as the starter file with your settings kept; the old file is ${env_file}.pre-0.8.0"
    ((${#override[@]} == 0)) || echo "your own value of ${override[*]} stays and wins over the one the installer computes"
}

# env_generate TEMPLATE ENV_FILE -> create ENV_FILE from TEMPLATE (mode 600 from the first byte),
# or add the keys that are new in TEMPLATE to an existing one. Existing values are never changed.
env_generate() {
    local template="$1" env_file="$2" line key added=()
    if [[ ! -f "$env_file" ]]; then
        (
            umask 077
            install -m 600 "$template" "$env_file"
        ) || return 1
        chmod 600 "$env_file"
        env_mark_rewritten "$env_file" || return 1
        echo "created ${env_file} (mode 600)"
        return 0
    fi
    chmod 600 "$env_file"
    # A file without the marker is a 0.7.0 one (or a hand-made one): rewrite it once, after a backup.
    if [[ ! -e "$(dirname "$env_file")/.install/env-rewritten-0.8.0" ]]; then
        env_upgrade_rewrite "$template" "$env_file" || return 1
        env_mark_rewritten "$env_file" || return 1
    fi
    while IFS= read -r line; do
        [[ "$line" =~ ^([A-Z_][A-Z0-9_]*)= ]] || continue
        key="${BASH_REMATCH[1]}"
        if ! env_get_key "$env_file" "$key" > /dev/null; then
            env_set_key "$env_file" "$key" "${line#*=}" || return 1
            added+=("$key")
        fi
    done < "$template"
    if ((${#added[@]} > 0)); then
        echo "added new .env keys from env.template: ${added[*]}"
    fi
}
