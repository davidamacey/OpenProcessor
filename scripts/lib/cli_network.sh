#!/bin/bash
# =============================================================================
# cli_network.sh - `openprocessor network status|lan|local`: who can open the web app
# =============================================================================
# Moves only where Cropwright (the web app's nginx) is published, OP_CROPWRIGHT_BIND_ADDRESS, and the
# address the API accepts a sign-in from, OP_PUBLIC_URL (cropwright_set_public_url). The backend ports stay
# on OP_BIND_ADDRESS, which this command never writes. Sourced by `openprocessor`.

# The installer's names for the same two steps, backed by the CLI's own .env helpers, so the shared
# functions of cropwright_access.sh (cropwright_sync_origins, verify_cropwright) run unchanged.
# shellcheck source=scripts/lib/cropwright_access.sh
source "${SCRIPT_DIR}/lib/cropwright_access.sh"
read_env_var() { _env_value "$2" "$1"; }
env_set() { _vlm_env_set "$1" "$2"; }

_NETWORK_USAGE="usage: openprocessor network status | lan [--address IPV4] [--url http(s)://HOST[:PORT]] | local"

# _network_bind -> the address the web app is published on, as compose resolves it
_network_bind() {
    local bind
    for key in OP_CROPWRIGHT_BIND_ADDRESS OP_UI_BIND_ADDRESS OP_BIND_ADDRESS; do
        bind="$(_env_value "$key")"
        [[ -n "$bind" ]] && { echo "$bind"; return 0; }
    done
    echo 127.0.0.1
}

_network_require_web_app() {
    local profiles
    profiles="$(_env_value COMPOSE_PROFILES)"
    if [[ ",${profiles}," != *,cropwright,* ]]; then
        log_error "this install has no cropwright tier (COMPOSE_PROFILES=${profiles:-empty}): there is no web app to publish; add it with ./setup-openprocessor.sh --tiers <your tiers>,cropwright"
        return 1
    fi
}

# _network_print_urls BIND PORT -- the addresses a person opens, and what stops a LAN sign-in
_network_print_urls() {
    local bind="$1" port="$2" addr public
    echo "  from this computer:    http://127.0.0.1:${port}"
    if [[ "$bind" == 0.0.0.0 ]]; then
        while read -r addr; do [[ -n "$addr" ]] && echo "  from other computers:  http://${addr}:${port}"; done < <(lan_ipv4_addresses)
    elif [[ "$bind" != 127.* ]]; then
        echo "  from other computers:  http://${bind}:${port}"
    fi
    public="$(_env_value OP_PUBLIC_URL)"
    echo "Sign-in address (OP_PUBLIC_URL): ${public:-not set}"
    if [[ "$bind" != 127.* && ( -z "$public" || "$public" == *//localhost* || "$public" == *//127.* ) ]]; then
        log_warn "the web app is on your network but OP_PUBLIC_URL is ${public:-empty}: the API refuses a sign-in from another computer; run ./openprocessor network lan"
    fi
}

_network_status() {
    local bind port
    bind="$(_network_bind)"
    port="$(_env_value OP_CROPWRIGHT_PORT)"
    port="${port:-5184}"
    echo "Web app (Cropwright), published on ${bind}:${port}"
    if [[ "$bind" == 127.* ]]; then
        echo "  this computer only. Let other computers on your network open it: ./openprocessor network lan"
    else
        echo "  your local network, not the internet; never port-forward it (SECURITY.md)"
    fi
    _network_print_urls "$bind" "$port"
    echo "Backend ports (API, Triton, the database, ...): OP_BIND_ADDRESS=$(_env_value OP_BIND_ADDRESS)"
    echo "  this command never changes them. The API is reached only through the web app's sign-in;"
    echo "  Triton, the database and the other services are not published."
}

# _network_apply BIND [URL] -- write the bind and the sign-in address, recreate the web app and the API (a
# restart does not apply a changed publish address or .env), then run the installer's health checks
_network_apply() {
    local bind="$1" url="${2:-}" port host
    local -a fails=()
    _network_require_web_app || return 1
    ENV_FILE="${PROJECT_DIR}/.env"
    port="$(_env_value OP_CROPWRIGHT_PORT)"
    port="${port:-5184}"
    env_set OP_CROPWRIGHT_BIND_ADDRESS "$bind" || return 1
    cropwright_set_public_url "$bind" "$port" "$url" || return 1
    dc up -d --no-deps --force-recreate cropwright api api-py || { log_error "could not recreate the web app and the API"; return 1; }
    host="$bind"
    [[ "$bind" == 0.0.0.0 ]] && host=127.0.0.1
    OP_CROPWRIGHT_PORT="$port"
    verify_cropwright "$host"
    if (( ${#fails[@]} )); then
        printf '  %s\n' "${fails[@]}" >&2
        log_error "the web app did not come up healthy on ${bind}:${port}: ./openprocessor logs cropwright"
        return 1
    fi
    log_success "Web app published on ${bind}:${port}"
    _network_status
}

_network_lan() {
    local address=0.0.0.0 url="" port
    port="$(_env_value OP_CROPWRIGHT_PORT)"
    while (( $# )); do
        case "$1" in
            --address)
                if [[ -z "${2:-}" ]] || ! lan_ipv4_addresses | grep -qxF -- "$2"; then
                    log_error "--address must be one of this computer's LAN addresses ($(lan_ipv4_addresses | paste -sd' ' -)); ${_NETWORK_USAGE}"
                    return 2
                fi
                address="$2"; shift 2 ;;
            --url)
                if [[ ! "${2:-}" =~ ^https?://[A-Za-z0-9][A-Za-z0-9.-]*(:[0-9]+)?$ ]]; then
                    log_error "--url must be an origin such as http://photos.home.lan:${port:-5184} (no path); ${_NETWORK_USAGE}"
                    return 2
                fi
                url="$2"; shift 2 ;;
            *) log_error "unknown option '$1'; ${_NETWORK_USAGE}"; return 2 ;;
        esac
    done
    if [[ -z "$url" && "$address" != 0.0.0.0 ]]; then url="http://${address}:${port:-5184}"; fi
    _network_apply "$address" "$url"
}

cmd_network() {
    local sub="${1:-}"
    case "$sub" in
        status) (( $# == 1 )) || { log_error "$_NETWORK_USAGE"; return 2; }; _network_status ;;
        lan) shift; _network_lan "$@" ;;
        local) (( $# == 1 )) || { log_error "$_NETWORK_USAGE"; return 2; }; _network_apply 127.0.0.1 ;;
        *) log_error "$_NETWORK_USAGE"; return 2 ;;
    esac
}
