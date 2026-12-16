#!/bin/bash
# =============================================================================
# cli_transcribe.sh - `openprocessor transcribe connect|status`: connect OpenTranscribe
# =============================================================================
# Writes OP_TRANSCRIBE_URL and OP_TRANSCRIBE_TOKEN_FILE to .env, copies the token file to
# secrets/transcribe/token (mode 600, never printed) and recreates the services that read them.
# Sourced by `openprocessor`.

# shellcheck source=scripts/lib/transcribe.sh
source "${SCRIPT_DIR}/lib/transcribe.sh"

_TRANSCRIBE_USAGE="usage: openprocessor transcribe connect --url URL [--token-file PATH] | status"
# The services that mount secrets/transcribe and read the address (docker-compose.yml).
_TRANSCRIBE_SERVICES=(api-py periodic-worker library-worker library-scan-worker media-remux-worker)

_transcribe_status() {
    local url token_file
    url="$(_env_value OP_TRANSCRIBE_URL)"
    token_file="$(_env_value OP_TRANSCRIBE_TOKEN_FILE)"
    echo "OpenTranscribe address (OP_TRANSCRIBE_URL): ${url:-not set (not connected)}"
    if [[ -s "${PROJECT_DIR}/secrets/transcribe/token" ]]; then
        echo "Token file: present (secrets/transcribe/token)"
    else
        echo "Token file: not present"
    fi
    echo "OP_TRANSCRIBE_TOKEN_FILE: ${token_file:-not set}"
}

# connect --url URL [--token-file PATH]
_transcribe_connect() {
    local url="" src="" s
    while (($#)); do
        case "$1" in
            --url)
                url="${2:-}"
                shift 2 || break
                ;;
            --token-file)
                src="${2:-}"
                shift 2 || break
                ;;
            *)
                log_error "$_TRANSCRIBE_USAGE"; return 2
                ;;
        esac
    done
    [[ -n "$url" ]] || {
        log_error "$_TRANSCRIBE_USAGE"; return 2
    }
    url="$(transcribe_normalize_url "$url")" || return 2
    if [[ -n "$src" ]]; then
        transcribe_store_token "$src" "$PROJECT_DIR" || return 1
        _vlm_env_set_for_install OP_TRANSCRIBE_TOKEN_FILE "$TRANSCRIBE_TOKEN_FILE_IN_CONTAINER" || return 1
    fi
    _vlm_env_set_for_install OP_TRANSCRIBE_URL "$url" || return 1
    log_success "OpenTranscribe address set to ${url}"
    # On home the services are processes of one container: it is recreated once, not once per name.
    local -a targets
    mapfile -t targets < <(for s in "${_TRANSCRIBE_SERVICES[@]}"; do compose_service_for "$PROJECT_DIR" "$s"; done | awk '!seen[$0]++')
    for s in "${targets[@]}"; do
        cmd_restart "$s" || log_warn "could not recreate ${s}; run ./openprocessor restart ${s} if it is meant to run"
    done
    _transcribe_status
}

cmd_transcribe() {
    local sub="${1:-}"
    case "$sub" in
        status)
            (($# == 1)) || {
                log_error "$_TRANSCRIBE_USAGE"; return 2
            }
            _transcribe_status
            ;;
        connect)
            shift
            _transcribe_connect "$@"
            ;;
        *)
            log_error "$_TRANSCRIBE_USAGE"; return 2
            ;;
    esac
}
