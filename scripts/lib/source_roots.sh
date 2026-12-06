#!/bin/bash
# =============================================================================
# source_roots.sh - one list of extra source roots, mounted into every service that reads sources
# =============================================================================
# Sourced by setup-openprocessor.sh and ./openprocessor (start refreshes the overlay).
#
# The photo source folder (OP_SOURCE_ROOT_HOST) is mounted by docker-compose.yml at /data/source on the
# Python services and at /data/keys/source_root on the front (`api`) and the frame engine. A second drive or
# a network share is one more root, and every service that reads sources needs it at the same place or its
# paths do not resolve (a worker without the mount fails with "not under a configured photo root"; the
# video engine refuses the path). Hand-listing the services drifts: one was always missed.
#
# The one list is OP_SOURCE_EXTRA_ROOTS in .env: `alias=/host/folder[,alias=/host/folder...]`. The overlay
# docker-compose.source-roots.yml is generated from it and from the merged compose configuration of
# every profile (`docker compose --profile '*' config --format json`): each service that mounts
# /data/source gets every root read-only at /data/<alias> and OP_SOURCE_PATH_ALIASES naming them; each
# service that mounts /data/keys/source_root gets every root at /data/keys/<alias>; the video engines
# also get VE_MEDIA_ROOTS listing them. Nothing here names a service except the video engines' prefix.
#
# Caller contract: dc() (the compose wrapper), compose_env_value() (compose_files.sh) and log_* (colors.sh
# or the installer).

[[ -n "${_SOURCE_ROOTS_SH_LOADED:-}" ]] && return 0
_SOURCE_ROOTS_SH_LOADED=1

SOURCE_ROOTS_OVERLAY="docker-compose.source-roots.yml"
SOURCE_ROOTS_PY_TARGET="/data/source"
SOURCE_ROOTS_KEYS_DIR="/data/keys"
SOURCE_ROOTS_KEYS_TARGET="/data/keys/source_root"
# The engine's media roots besides the sources (the upload store and the state volume); the image's
# VE_MEDIA_ROOTS lists these two and /data/source (a test keeps them equal).
SOURCE_ROOTS_ENGINE_BASE=(/data/store /var/lib/openprocessor)
SOURCE_ROOTS_ENGINE_PREFIX="video-engine"
# Names that would put a root over a folder the services already use.
SOURCE_ROOTS_RESERVED=(source store keys app source_root project_state)

# source_roots_list VALUE: "alias<TAB>host folder" per entry of an OP_SOURCE_EXTRA_ROOTS value, or the
# reason (log_error) and return 1. An entry is `alias=/absolute/folder`; the alias is lowercase letters,
# digits, `-` and `_`, and is not a folder the services already use.
source_roots_list() {
    local raw="$1" entry alias host seen=" " r
    while IFS= read -r entry; do
        entry="${entry#"${entry%%[![:space:]]*}"}"
        entry="${entry%"${entry##*[![:space:]]}"}"
        [[ -n "$entry" ]] || continue
        if [[ "$entry" != *=* ]]; then
            log_error "OP_SOURCE_EXTRA_ROOTS entry '${entry}' must be alias=/host/folder"
            return 1
        fi
        alias="${entry%%=*}"
        host="${entry#*=}"
        if [[ ! "$alias" =~ ^[a-z0-9][a-z0-9_-]*$ ]]; then
            log_error "OP_SOURCE_EXTRA_ROOTS alias '${alias}' must be lowercase letters, digits, '-' and '_'"
            return 1
        fi
        for r in "${SOURCE_ROOTS_RESERVED[@]}"; do
            if [[ "$alias" == "$r" ]]; then
                log_error "OP_SOURCE_EXTRA_ROOTS alias '${alias}' is a folder the services already use (${SOURCE_ROOTS_RESERVED[*]})"
                return 1
            fi
        done
        if [[ "$host" != /* || "$host" == *[:\"\\\$]* ]]; then
            log_error "OP_SOURCE_EXTRA_ROOTS folder '${host}' (alias ${alias}) must be an absolute path without ':', quotes, backslash or '\$'"
            return 1
        fi
        if [[ "$seen" == *" ${alias} "* ]]; then
            log_error "OP_SOURCE_EXTRA_ROOTS names the alias '${alias}' twice"
            return 1
        fi
        seen+="${alias} "
        printf '%s\t%s\n' "$alias" "$host"
    done < <(printf '%s\n' "$raw" | tr ',' '\n')
}

# source_roots_facts JSON: "service<TAB>mounts /data/source (0|1)<TAB>mounts /data/keys/source_root (0|1)" for
# every service of the JSON `docker compose config --format json` prints (two-space indent, one key per
# line) that mounts at least one of the two.
source_roots_facts() {
    printf '%s\n' "$1" | awk -v py="$SOURCE_ROOTS_PY_TARGET" -v keys="$SOURCE_ROOTS_KEYS_TARGET" '
        /^  "services": \{/ { in_services = 1; next }
        in_services && /^  \}/ { in_services = 0 }
        in_services && /^    "[^"]+": \{/ { name = $0; sub(/^    "/, "", name); sub(/".*/, "", name); p = 0; k = 0; next }
        in_services && /^      "volumes": \[/ { in_vols = 1; next }
        in_vols && /^      \]/ { in_vols = 0 }
        in_vols && /^          "target": "/ {
            t = $0; sub(/^          "target": "/, "", t); sub(/",?$/, "", t)
            if (t == py) { p = 1 }
            if (t == keys) { k = 1 }
        }
        in_services && /^    \},?$/ { if (p || k) print name "\t" p "\t" k; p = 0; k = 0 }
    '
}

# source_roots_overlay ROOTS FACTS: the overlay text for ROOTS ("alias<TAB>host" lines) and FACTS
# (source_roots_facts output).
source_roots_overlay() {
    local roots="$1" facts="$2" svc py keys alias host aliases="" engine_roots
    engine_roots="$(
        IFS=:
        echo "${SOURCE_ROOTS_ENGINE_BASE[*]}"
    ):${SOURCE_ROOTS_PY_TARGET}"
    while IFS=$'\t' read -r alias host; do
        aliases+="${aliases:+,}${alias}=/data/${alias}"
        engine_roots+=":/data/${alias}"
    done <<< "$roots"
    printf '%s\n' \
        "# Written by scripts/lib/source_roots.sh (the installer and ./openprocessor start); do not edit." \
        "# The extra source roots of OP_SOURCE_EXTRA_ROOTS, mounted read-only into every service that mounts the" \
        "# photo source folder, so no service can miss one." \
        "services:"
    while IFS=$'\t' read -r svc py keys; do
        [[ -n "$svc" ]] || continue
        printf '  %s:\n' "$svc"
        if [[ "$svc" == "${SOURCE_ROOTS_ENGINE_PREFIX}"* ]]; then
            printf '    environment:\n      - VE_MEDIA_ROOTS=%s\n' "$engine_roots"
        elif [[ "$py" == 1 ]]; then
            printf '    environment:\n      - OP_SOURCE_PATH_ALIASES=%s\n' "$aliases"
        fi
        printf '    volumes:\n'
        while IFS=$'\t' read -r alias host; do
            if [[ "$py" == 1 ]]; then
                printf '      - type: bind\n        source: "%s"\n        target: "/data/%s"\n        read_only: true\n' "$host" "$alias"
            fi
            if [[ "$keys" == 1 ]]; then
                printf '      - type: bind\n        source: "%s"\n        target: "%s/%s"\n        read_only: true\n' "$host" "$SOURCE_ROOTS_KEYS_DIR" "$alias"
            fi
        done <<< "$roots"
    done <<< "$facts"
}

# source_roots_write DIR: writes DIR/docker-compose.source-roots.yml from OP_SOURCE_EXTRA_ROOTS of DIR/.env and
# the merged compose configuration of the install at DIR (through dc()); with no extra roots the overlay is
# removed. The old file is kept when the new one cannot be made. Refuses (return 1) a list that is invalid,
# and one set together with OP_SOURCE_PATH_ALIASES (two lists of the same roots would drift).
source_roots_write() {
    local dir="$1" value aliases roots json facts tmp
    value="$(compose_env_value "$dir/.env" OP_SOURCE_EXTRA_ROOTS)"
    if [[ -z "${value//[[:space:],]/}" ]]; then
        rm -f "${dir}/${SOURCE_ROOTS_OVERLAY}"
        return 0
    fi
    aliases="$(compose_env_value "$dir/.env" OP_SOURCE_PATH_ALIASES)"
    if [[ -n "$aliases" ]]; then
        log_error "OP_SOURCE_EXTRA_ROOTS and OP_SOURCE_PATH_ALIASES are both set in ${dir}/.env: list each extra root once, in OP_SOURCE_EXTRA_ROOTS (alias=/host/folder), and remove OP_SOURCE_PATH_ALIASES and its hand-written mounts; the aliases are then derived (alias=/data/alias)"
        return 1
    fi
    roots="$(source_roots_list "$value")" || return 1
    json="$(dc --profile '*' config --format json)" || {
        log_error "compose config failed; the extra source roots were not written"; return 1
    }
    facts="$(source_roots_facts "$json")"
    if ! grep -q "^[^[:space:]]*[[:space:]]1[[:space:]]" <<< "$facts"; then
        log_error "no service mounts ${SOURCE_ROOTS_PY_TARGET} in the compose configuration; the extra source roots have nowhere to go"
        return 1
    fi
    tmp="$(mktemp "${dir}/${SOURCE_ROOTS_OVERLAY}.XXXXXX")" || return 1
    source_roots_overlay "$roots" "$facts" > "$tmp" || {
        rm -f "$tmp"; return 1
    }
    chmod 644 "$tmp"
    mv -f "$tmp" "${dir}/${SOURCE_ROOTS_OVERLAY}"
}
