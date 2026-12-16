#!/bin/bash
# =============================================================================
# cli_quarantine.sh - `openprocessor quarantine on|off|status`
# =============================================================================
# One command for the quarantine overlay (docs/CURATION.md "Quarantine"): it writes the one key
# OP_QUARANTINE_OVERLAY through the CLI's own .env writer (_vlm_env_set_for_install, vlm_switch.sh), rebuilds the
# compose file list (compose_files.sh) and runs `up -d`, which recreates only the services whose
# configuration changed, then reads the real mount of the front from `docker inspect`. No other .env
# value is read for output. Sourced by `openprocessor`, which supplies dc(), _env_value() and log_*().

_QUARANTINE_USAGE="usage: openprocessor quarantine on | off | status"

_quarantine_is_on() {
    local overlay
    overlay="$(_env_value OP_QUARANTINE_OVERLAY)"
    case "${overlay,,}" in
        1 | true | yes | on) return 0 ;;
        *) return 1 ;;
    esac
}

# _quarantine_mount_state -> prints what `api` has at the source folder (writable or read-only)
_quarantine_mount_state() {
    local target cid rw
    target="$(_env_value OP_QUARANTINE_SOURCE_TARGET)"
    target="${target:-/data/keys/source_root}"
    cid="$(dc ps -q api 2> /dev/null | head -n1 || true)"
    if [[ -z "$cid" ]]; then
        echo "api is not running: its mount of ${target} is set when it starts"
        return 0
    fi
    rw="$(docker inspect --format "{{range .Mounts}}{{if eq .Destination \"${target}\"}}{{.RW}}{{end}}{{end}}" "$cid" 2> /dev/null || true)"
    case "$rw" in
        true) echo "api mount ${target}: writable" ;;
        false) echo "api mount ${target}: read-only" ;;
        *) echo "api mount ${target}: not found in the container" ;;
    esac
}

_quarantine_status() {
    if _quarantine_is_on; then echo "quarantine: on"; else echo "quarantine: off"; fi
    _quarantine_mount_state
}

_quarantine_apply() {
    local value="$1"
    if [[ "$value" == true && ! -f "$PROJECT_DIR/deploy/compose/docker-compose.quarantine.yml" ]]; then
        log_error "${PROJECT_DIR}/deploy/compose/docker-compose.quarantine.yml is missing: this install does not ship the overlay; run ./openprocessor upgrade"
        return 1
    fi
    resolve_project
    _vlm_env_set_for_install OP_QUARANTINE_OVERLAY "$value" || return 1
    compose_file_args "$PROJECT_DIR"
    # shellcheck disable=SC2034  # DC_FILES is read by dc() in openprocessor
    DC_FILES=("${COMPOSE_FILE_ARGS[@]}")
    cd "$PROJECT_DIR" || return 1
    dc up -d || {
        log_error "could not recreate the services; the install now says OP_QUARANTINE_OVERLAY=${value}"; return 1
    }
    _quarantine_status
}

cmd_quarantine() {
    case "${1:-}" in
        on)
            (($# == 1)) || {
                log_error "$_QUARANTINE_USAGE"; return 2
            }
            _quarantine_apply true
            ;;
        off)
            (($# == 1)) || {
                log_error "$_QUARANTINE_USAGE"; return 2
            }
            _quarantine_apply false
            ;;
        status)
            (($# == 1)) || {
                log_error "$_QUARANTINE_USAGE"; return 2
            }
            resolve_project
            _quarantine_status
            ;;
        *)
            log_error "$_QUARANTINE_USAGE"; return 2
            ;;
    esac
}
