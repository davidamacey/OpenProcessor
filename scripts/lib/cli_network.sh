#!/bin/bash
# =============================================================================
# cli_network.sh - `openprocessor network status|lan|local`: who can open the web app
# =============================================================================
# Moves only where Cropwright (the web app's nginx) and the phone upload door (tusd, which follows it) are
# published, OP_CROPWRIGHT_BIND_ADDRESS, with the certificate and the address the API accepts a sign-in
# from, OP_PUBLIC_URL (configure_lan_access in setup_access.sh, the same steps the installer runs). The backend ports stay on OP_BIND_ADDRESS, which this
# command never writes. Sourced by `openprocessor`.

# shellcheck source=scripts/lib/cropwright_access.sh
source "${SCRIPT_DIR}/lib/cropwright_access.sh"
# shellcheck source=scripts/lib/setup_access.sh
source "${SCRIPT_DIR}/lib/setup_access.sh"
# The installer's names for the two .env steps, backed by the CLI's own helpers.
read_env_var() { _env_value "$2" "$1"; }
env_set() { _vlm_env_set "$1" "$2"; }

_NETWORK_USAGE="usage: openprocessor network status | lan [--address IPV4] [--url https://HOST[:PORT]] [--tls-cert FILE --tls-key FILE] | local"

# _network_bind -> the address the web app is published on, as compose resolves it
_network_bind() {
    local bind key
    for key in OP_CROPWRIGHT_BIND_ADDRESS OP_UI_BIND_ADDRESS OP_BIND_ADDRESS; do
        bind="$(_env_value "$key")"
        [[ -n "$bind" ]] && {
            echo "$bind"; return 0
        }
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
    local bind="$1" port="$2" addr public scheme=http
    _tls_pair_present "$PROJECT_DIR" && scheme=https
    echo "  from this computer:    ${scheme}://localhost:${port}"
    if [[ "$bind" == 0.0.0.0 ]]; then
        while read -r addr; do [[ -n "$addr" ]] && echo "  from other computers:  ${scheme}://${addr}:${port}"; done < <(lan_ipv4_addresses)
    elif [[ "$bind" != 127.* ]]; then
        echo "  from other computers:  ${scheme}://${bind}:${port}"
    fi
    public="$(_env_value OP_PUBLIC_URL)"
    echo "Sign-in address (OP_PUBLIC_URL): ${public:-not set}"
    if [[ "$bind" != 127.* ]]; then
        if [[ -z "$public" || "$public" == *//localhost* || "$public" == *//127.* ]]; then
            log_warn "the web app is on your network but OP_PUBLIC_URL is ${public:-empty}: the API refuses a sign-in from another computer; run ./openprocessor network lan"
        fi
        if [[ "$scheme" == http ]]; then
            log_warn "plain http: a browser keeps no sign-in over http from another computer; run ./openprocessor network lan to add a certificate, then open the https address"
        elif [[ -s "${PROJECT_DIR}/secrets/tls-ca/ca.pem" && -f "${PROJECT_DIR}/.install/self_signed_tls" ]]; then
            echo "Certificate: signed by this install's own authority. Trust ${PROJECT_DIR}/secrets/tls-ca/ca.pem once on each device (INSTALLATION.md)."
        fi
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
    echo "Backend ports (API, the engine's metrics, the database, ...): OP_BIND_ADDRESS=$(_env_value OP_BIND_ADDRESS)"
    echo "  this command never changes them. The API is reached only through the web app's sign-in;"
    echo "  the database and the other services are not published."
}

# _network_apply BIND [URL] -- write the bind, the certificate and the sign-in address, recreate the web app and
# the API (a restart does not apply a changed publish address or .env), then run the installer's health checks
_network_apply() {
    local bind="$1" url="${2:-}" port host
    local -a fails=()
    _network_require_web_app || return 1
    port="$(_env_value OP_CROPWRIGHT_PORT)"
    port="${port:-5184}"
    env_set OP_CROPWRIGHT_BIND_ADDRESS "$bind" || return 1
    configure_lan_access "$PROJECT_DIR" "$bind" "$port" "$url" || return 1
    sync_tls_hsts "$PROJECT_DIR"
    # phone-upload is published where the web app is and serves the same certificate: it moves with it.
    # shellcheck disable=SC2046  # the service names are words: `api` alone on home, `api` and `api-py` on scale
    dc up -d --no-deps --force-recreate cropwright phone-upload $(compose_app_services "$PROJECT_DIR") || {
        log_error "could not recreate the web app, the phone upload service and the API"; return 1
    }
    host="$bind"
    [[ "$bind" == 0.0.0.0 ]] && host=127.0.0.1
    # shellcheck disable=SC2034  # verify_cropwright (cropwright_access.sh) reads OP_CROPWRIGHT_PORT
    OP_CROPWRIGHT_PORT="$port"
    verify_cropwright "$host"
    if ((${#fails[@]})); then
        printf '  %s\n' "${fails[@]}" >&2
        log_error "the web app did not come up healthy on ${bind}:${port}: ./openprocessor logs cropwright"
        return 1
    fi
    log_success "Web app published on ${bind}:${port}"
    _network_status
}

# lan [--address IPV4] [--url URL] [--tls-cert FILE --tls-key FILE]
_network_lan() {
    local address=0.0.0.0 url="" port lan_addresses
    port="$(_env_value OP_CROPWRIGHT_PORT)"
    while (($#)); do
        case "$1" in
            --address)
                lan_addresses="$(lan_ipv4_addresses || true)"
                if [[ -z "${2:-}" ]] || ! grep -qxF -- "$2" <<< "$lan_addresses"; then
                    log_error "--address must be one of this computer's LAN addresses ($(paste -sd' ' - <<< "$lan_addresses")); ${_NETWORK_USAGE}"
                    return 2
                fi
                address="$2"
                # shellcheck disable=SC2034 # OP_LAN_ADDRESS is read by scripts/lib/setup_access.sh (configure_lan_access)
                OP_LAN_ADDRESS="$2"; shift 2
                ;;
            --url)
                if [[ -z "${2:-}" ]] || ! valid_public_url "$2"; then
                    log_error "--url must be an origin such as https://photos.home.lan:${port:-5184} (no path); ${_NETWORK_USAGE}"
                    return 2
                fi
                url="$2"; shift 2
                ;;
            --tls-cert)
                # shellcheck disable=SC2034  # read by _tls_install_supplied (setup_access.sh)
                OP_TLS_CERT_FILE="${2:-}"; shift 2
                ;;
            --tls-key)
                # shellcheck disable=SC2034  # read by _tls_install_supplied (setup_access.sh)
                OP_TLS_KEY_FILE="${2:-}"; shift 2
                ;;
            *)
                log_error "unknown option '$1'; ${_NETWORK_USAGE}"; return 2
                ;;
        esac
    done
    _network_apply "$address" "$url"
}

cmd_network() {
    local sub="${1:-}"
    case "$sub" in
        status)
            (($# == 1)) || {
                log_error "$_NETWORK_USAGE"; return 2
            }
            _network_status
            ;;
        lan)
            shift
            _network_lan "$@"
            ;;
        local)
            (($# == 1)) || {
                log_error "$_NETWORK_USAGE"; return 2
            }
            _network_apply 127.0.0.1
            ;;
        *)
            log_error "$_NETWORK_USAGE"; return 2
            ;;
    esac
}
