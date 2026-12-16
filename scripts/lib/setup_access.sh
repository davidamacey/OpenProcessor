#!/bin/bash
# =============================================================================
# setup_access.sh - the installer's sign-in and HTTPS steps (chapter 13)
# =============================================================================
# Sourced by setup-openprocessor.sh, which supplies log_*, prompt_line, tty_usable, env_set, read_env_var,
# is_loopback_ipv4, _has_tier and the globals OP_BIND_ADDRESS, OP_DIR, ENV_FILE, OP_UNATTENDED, OP_DRY_RUN.
#
#   resolve_public_url     OP_PUBLIC_URL: the one address people open; the API refuses to start without it
#                          when the ports are published beyond this host. An existing value is kept.
#   resolve_certificate    HTTPS for Cropwright: a certificate the owner supplies (HSTS on), one made here
#                          (signed by a local authority: a warning until a device trusts it, no passkeys, HSTS off)
#                          or none (plain http).
#   print_owner_setup_link the install owner's one-time link, only while the owner has not set up.
#   configure_lan_access  the web app on the local network: a certificate (supplied, or made here and signed by
#                          a local authority a device trusts once) and OP_PUBLIC_URL as its https address.
#                          Shared with `openprocessor network lan|local` (scripts/lib/cli_network.sh), which
#                          supplies log_*, env_set and read_env_var from the CLI's own helpers.
# OP_TRUSTED_PROXIES needs no line: the compose files pass `cropwright` when it is empty; a person who puts
# their own reverse proxy in front sets it (INSTALLATION.md).

[[ -n "${_SETUP_ACCESS_SH_LOADED:-}" ]] && return 0
_SETUP_ACCESS_SH_LOADED=1

# The library directory by expansion: no `dirname` process per sourced file (a bare name has no slash).
_SETUP_ACCESS_SH_DIR="${BASH_SOURCE[0]}"
[[ "$_SETUP_ACCESS_SH_DIR" == */* ]] && _SETUP_ACCESS_SH_DIR="${_SETUP_ACCESS_SH_DIR%/*}" || _SETUP_ACCESS_SH_DIR=.
# shellcheck source=secrets_control_plane.sh
source "${_SETUP_ACCESS_SH_DIR}/secrets_control_plane.sh"

# valid_public_url URL: an origin, no path, no spaces: http(s)://host[:port]
valid_public_url() {
    [[ "$1" =~ ^https?://[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?(:[0-9]{1,5})?$ ]]
}

resolve_public_url() {
    is_loopback_ipv4 "$OP_BIND_ADDRESS" && return 0
    [[ "$OP_DRY_RUN" == 1 ]] && return 0
    local url
    url="$(read_env_var "$ENV_FILE" OP_PUBLIC_URL || true)"
    [[ -n "$url" ]] || url="${OP_PUBLIC_URL:-}"
    if [[ -z "$url" ]]; then
        log_info "Ports are published on ${OP_BIND_ADDRESS}: sign-in needs the one address people open, for example https://photos.example.test:5184 (an origin, no path)."
        prompt_line url "Address people open (OP_PUBLIC_URL): " "OP_PUBLIC_URL=https://host[:port]"
    fi
    valid_public_url "$url" || die "OP_PUBLIC_URL must be an origin such as https://photos.example.test:5184 (got '${url}')" "$EXIT_USAGE"
    env_set OP_PUBLIC_URL "$url"
}

# _public_host: the host part of OP_PUBLIC_URL, or empty
_public_host() {
    local url host
    url="$(read_env_var "$ENV_FILE" OP_PUBLIC_URL || true)"
    host="${url#*://}"
    printf '%s' "${host%%:*}"
}

# sync_tls_hsts ROOT: OP_TLS_HSTS follows who made the certificate in ROOT/secrets/tls. One the owner supplied
# turns HSTS on; one made here (marker .install/self_signed_tls) or none keeps it off, because a browser lets
# nobody click through the warning of a certificate it knows only from a host under HSTS.
sync_tls_hsts() {
    local tls="${1}/secrets/tls" marker="${1}/.install/self_signed_tls"
    if [[ -s "${tls}/fullchain.pem" && -s "${tls}/privkey.pem" ]]; then
        if [[ -f "$marker" ]]; then
            env_set OP_TLS_HSTS false
            if [[ -s "${1}/secrets/tls-ca/ca.pem" ]]; then
                log_warn "HTTPS uses a certificate signed by this install's own authority: trust secrets/tls-ca/ca.pem once on each device and browsers stop warning; passkeys will not work. For a trusted one, replace secrets/tls/fullchain.pem and privkey.pem (INSTALLATION.md)."
            else
                log_warn "HTTPS uses a self-signed certificate: browsers warn once and passkeys will not work. For a trusted one, replace secrets/tls/fullchain.pem and privkey.pem (INSTALLATION.md)."
            fi
        else
            env_set OP_TLS_HSTS true
            log_info "HTTPS uses the certificate you supplied in secrets/tls (HSTS on)."
        fi
    else
        env_set OP_TLS_HSTS false
    fi
}

# _tls_spki_pin CERT : the base64 SHA-256 of the public key of the first certificate in CERT (its
# SubjectPublicKeyInfo, the pin format of RFC 7469 and of OkHttp's CertificatePinner). Public data only.
_tls_spki_pin() {
    openssl x509 -in "$1" -noout -pubkey 2> /dev/null | openssl pkey -pubin -outform DER 2> /dev/null \
        | openssl dgst -sha256 -binary | openssl base64 -A
}

# sync_tls_trust ROOT: what a phone needs when the certificate in ROOT/secrets/tls was made by this install's own
# authority (marker .install/self_signed_tls). The authority's PUBLIC certificate is copied next to the served
# pair (secrets/tls/ca.pem, mode 644; Cropwright's nginx serves exactly that file at /trust/ca.pem),
# OP_TLS_LOCAL_CA is true and OP_TLS_PIN_SHA256 is the pin of the served certificate's key: the Phones page's
# code carries it, so a phone trusts this server by scanning the code with nothing installed. The authority's
# key stays in secrets/tls-ca and is never copied. Any other state (a certificate the owner supplied, none)
# removes the copy and turns both settings off: a certificate a phone's system trusts needs no pin.
sync_tls_trust() {
    local tls="${1}/secrets/tls" ca="${1}/secrets/tls-ca/ca.pem" marker="${1}/.install/self_signed_tls" pin
    if [[ -f "$marker" && -s "$ca" ]] && _tls_pair_present "$1"; then
        pin="$(_tls_spki_pin "${tls}/fullchain.pem")"
        [[ -n "$pin" ]] || {
            log_error "cannot read the public key of ${tls}/fullchain.pem"; return 1
        }
        cp -- "$ca" "${tls}/ca.pem" && chmod 644 "${tls}/ca.pem" || return 1
        env_set OP_TLS_LOCAL_CA true
        env_set OP_TLS_PIN_SHA256 "$pin"
    else
        rm -f "${tls}/ca.pem"
        env_set OP_TLS_LOCAL_CA false
        env_set OP_TLS_PIN_SHA256 ""
    fi
}

# --- The web app on the local network ---------------------------------------------------------------------
# A browser keeps the session cookie (Secure, __Host-) only over https, and the API accepts a sign-in only from
# the origin of OP_PUBLIC_URL (src/core/csrf.py: the page's own Host header is not trusted, DNS rebinding forges
# it). So a web app on the LAN needs a certificate that names the address people type, and that address as
# OP_PUBLIC_URL. Cropwright's nginx serves the certificate in secrets/tls (frontend/nginx-tls.conf): one
# certificate, no per-name selection, so a browser that opens a bare IP (it sends no server name) gets it too.

_tls_pair_present() { [[ -s "${1}/secrets/tls/fullchain.pem" && -s "${1}/secrets/tls/privkey.pem" ]]; }

# _tls_covers ROOT NAME... : the certificate in ROOT names every NAME (an IPv4 address or a host name)
_tls_covers() {
    local root="$1" name check verdict
    shift
    for name in "$@"; do
        check=-checkhost
        [[ "$name" =~ ^[0-9.]+$ ]] && check=-checkip
        verdict="$(openssl x509 -in "${root}/secrets/tls/fullchain.pem" -noout "$check" "$name" 2> /dev/null || true)"
        grep -q 'does match' <<< "$verdict" || return 1
    done
}

# _tls_install_supplied ROOT: copy OP_TLS_CERT_FILE and OP_TLS_KEY_FILE (both, a matching pair) into
# ROOT/secrets/tls. The files are mode 644 in a folder under the mode 700 secrets/: nginx runs as uid 101 and
# reads them through a bind mount, where the host's modes apply.
_tls_install_supplied() {
    local root="$1" cert="${OP_TLS_CERT_FILE:-}" key="${OP_TLS_KEY_FILE:-}" tls="${1}/secrets/tls"
    if [[ -z "$cert" || -z "$key" ]]; then
        log_error "give both the certificate and its key (--tls-cert and --tls-key, or OP_TLS_CERT_FILE and OP_TLS_KEY_FILE)"
        return 1
    fi
    [[ -r "$cert" && -r "$key" ]] || {
        log_error "cannot read ${cert} or ${key}"; return 1
    }
    [[ "$(openssl x509 -in "$cert" -noout -pubkey 2> /dev/null)" == "$(openssl pkey -in "$key" -pubout 2> /dev/null)"
        && -n "$(openssl x509 -in "$cert" -noout -pubkey 2> /dev/null)" ]] \
        || {
            log_error "${cert} and ${key} are not a certificate and its own key"; return 1
        }
    ensure_tls_dir "$root" || return 1
    cp -- "$cert" "${tls}/fullchain.pem" && cp -- "$key" "${tls}/privkey.pem" || return 1
    chmod 644 "${tls}/fullchain.pem" "${tls}/privkey.pem"
    rm -f "${root}/.install/self_signed_tls"
    log_info "using your certificate: secrets/tls/fullchain.pem and privkey.pem"
}

# provision_lan_tls ROOT NAME... : the certificate for a web app on the network. The owner's own
# (OP_TLS_CERT_FILE/OP_TLS_KEY_FILE) replaces whatever is there. Otherwise a certificate that is there is kept;
# one made here is made again when it lacks a NAME (a new address); none: one is made, signed by the local
# authority in ROOT/secrets/tls-ca (ca.key mode 600 stays there; ca.pem is the file a device trusts once).
provision_lan_tls() {
    local root="$1" tls ca marker
    shift
    tls="${root}/secrets/tls" ca="${root}/secrets/tls-ca" marker="${root}/.install/self_signed_tls"
    command -v openssl > /dev/null 2>&1 || {
        log_error "openssl is required to make or check the certificate (apt install openssl)"; return 1
    }
    if [[ -n "${OP_TLS_CERT_FILE:-}${OP_TLS_KEY_FILE:-}" ]]; then
        _tls_install_supplied "$root"
        return
    fi
    if _tls_pair_present "$root"; then
        [[ -f "$marker" ]] || return 0
        _tls_covers "$root" "$@" && return 0
        log_info "the certificate lacks an address of this computer: making it again (same authority)"
        rm -f "${tls}/fullchain.pem" "${tls}/privkey.pem"
    fi
    ensure_tls_dir "$root" || return 1
    mkdir -p "$ca" "${root}/.install" || return 1
    chmod 700 "$ca" || return 1
    bash "${root}/scripts/tls/make_self_signed.sh" --ca "$ca" "$tls" "$@" || {
        log_error "could not make the certificate"; return 1
    }
    : > "$marker"
}

# retire_lan_tls ROOT : a certificate made here goes when the web app is back on this computer only (plain
# http://localhost is a secure context); the authority stays, so a later LAN switch needs nothing on a device.
# A certificate the owner supplied stays: the port keeps speaking https.
retire_lan_tls() {
    local root="$1"
    [[ -f "${root}/.install/self_signed_tls" ]] || return 0
    rm -f "${root}/secrets/tls/fullchain.pem" "${root}/secrets/tls/privkey.pem" "${root}/.install/self_signed_tls"
}

# _public_url_is_ours VALUE : an OP_PUBLIC_URL of the plain kind this tooling writes (http or https, an IPv4
# address or localhost, a port); a host name or any other address is the owner's own and is never replaced.
_public_url_is_ours() {
    [[ "$1" =~ ^https?://([0-9]{1,3}(\.[0-9]{1,3}){3}|localhost)(:[0-9]+)?$ ]]
}

# set_lan_public_url ROOT BIND PORT [URL] : OP_PUBLIC_URL for where the web app is published. URL, when given,
# is written as is (it must say https while a certificate is in place). Otherwise a published bind writes
# <scheme>://<OP_LAN_ADDRESS, the bind address, or this computer's first LAN address>:PORT, and a loopback
# bind puts <scheme>://localhost:PORT back; the scheme is https when a certificate is in place. Both replace only
# an empty value or one of this plain kind.
set_lan_public_url() {
    local root="$1" bind="$2" port="$3" url="${4:-}" cur addr scheme=http
    _tls_pair_present "$root" && scheme=https
    cur="$(read_env_var "${root}/.env" OP_PUBLIC_URL 2> /dev/null || true)"
    if [[ -n "$url" ]]; then
        valid_public_url "$url" || {
            log_error "OP_PUBLIC_URL must be an origin such as https://photos.example.test:${port} (got '${url}')"; return 1
        }
        [[ "$scheme" == http || "$url" == https://* ]] || {
            log_error "this install serves https: ${url} must start with https://"; return 1
        }
    else
        [[ -z "$cur" ]] || _public_url_is_ours "$cur" || return 0
        if [[ "$bind" == 127.* ]]; then
            [[ -n "$cur" ]] || return 0
            url="${scheme}://localhost:${port}"
        else
            addr="${OP_LAN_ADDRESS:-}"
            [[ -n "$addr" ]] || addr="$bind"
            [[ "$addr" != 0.0.0.0 ]] || addr="$(lan_ipv4_addresses | head -n1)"
            if [[ -z "$addr" ]]; then
                log_warn "no LAN address found for this computer: set OP_PUBLIC_URL (the address people open) in ${root}/.env, or sign-in from other computers is refused"
                return 0
            fi
            url="${scheme}://${addr}:${port}"
        fi
    fi
    [[ "$url" == "$cur" ]] || env_set OP_PUBLIC_URL "$url"
}

# configure_lan_access ROOT BIND PORT [URL] : the certificate and OP_PUBLIC_URL for the web app published on
# BIND. A published bind gets a certificate naming every LAN address (or the one BIND), this computer's host
# name and the address people were told to use; a loopback bind retires the one made here. The authority a
# phone must trust follows the certificate (sync_tls_trust).
configure_lan_access() {
    local root="$1" bind="$2" port="$3" url="${4:-}" host
    local -a names=()
    if [[ "$bind" == 127.* ]]; then
        retire_lan_tls "$root"
    else
        if [[ "$bind" == 0.0.0.0 ]]; then mapfile -t names < <(lan_ipv4_addresses); else names=("$bind"); fi
        [[ -z "${OP_LAN_ADDRESS:-}" ]] || names+=("$OP_LAN_ADDRESS")
        [[ -z "$url" ]] || {
            host="${url#*://}"
            names+=("${host%%:*}")
        }
        host="$(hostname 2> /dev/null || true)"
        [[ ! "$host" =~ ^[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?$ ]] || names+=("$host")
        provision_lan_tls "$root" "${names[@]}" || return 1
    fi
    sync_tls_trust "$root" || return 1
    set_lan_public_url "$root" "$bind" "$port" "$url"
}

resolve_certificate() {
    _has_tier cropwright || return 0
    [[ "$OP_DRY_RUN" == 1 ]] && return 0
    local tls="${OP_DIR}/secrets/tls" host choice=""
    sync_tls_hsts "$OP_DIR"
    sync_tls_trust "$OP_DIR"
    [[ -s "${tls}/fullchain.pem" && -s "${tls}/privkey.pem" ]] && return 0
    is_loopback_ipv4 "$OP_BIND_ADDRESS" && return 0
    host="$(_public_host)"
    if [[ "$OP_UNATTENDED" == 1 ]] || ! tty_usable || [[ -z "$host" ]]; then
        log_warn "No certificate in secrets/tls: sign-in keys and passwords cross your network in clear text. Add fullchain.pem and privkey.pem there, or put your own HTTPS reverse proxy in front (INSTALLATION.md)."
        return 0
    fi
    log_info "No certificate in secrets/tls. Choose how people reach ${host}:"
    log_info "  1  I will put a trusted certificate there myself (re-run the installer after)"
    log_info "  2  make a self-signed one now (a browser warning, and no passkeys)"
    log_info "  3  stay on plain http (passwords and keys cross the network in clear text)"
    prompt_line choice "Choice [1]: " "put fullchain.pem and privkey.pem in secrets/tls"
    case "${choice:-1}" in
        2)
            provision_lan_tls "$OP_DIR" "$host" || die "could not make the certificate" "$EXIT_VERIFY"
            sync_tls_trust "$OP_DIR"
            log_warn "Self-signed certificate made: browsers warn until secrets/tls-ca/ca.pem is trusted on a device, and passkeys will not work."
            ;;
        3) log_warn "Plain http: passwords and keys cross your network in clear text." ;;
        *) log_info "Add secrets/tls/fullchain.pem and privkey.pem, then re-run ./setup-openprocessor.sh --repair." ;;
    esac
}

# print_owner_setup_link HEALTH_HOST: ask the running API whether the owner is still waiting to set up
# (the public /curation/auth/status) and, only then, print their one-time link. Setting up makes
# a password, so a link is never printed for an owner who already has one. Non-zero when the link could not be made.
print_owner_setup_link() {
    local host="$1" port status
    port="$(read_env_var "$ENV_FILE" API_PORT || true)"
    status="$(curl -fsS --max-time 10 "http://${host}:${port:-4603}/curation/auth/status" 2> /dev/null)" || {
        log_warn "could not ask the API whether the owner has set up; run ./openprocessor user setup-link"
        return 0
    }
    if [[ "$status" != *'"setup_required":true'* ]]; then
        log_info "The install owner has already set up. Locked out? ./openprocessor user reset-link EMAIL"
        return 0
    fi
    echo ""
    log_step "Set up the install owner"
    "${OP_DIR}/openprocessor" user setup-link || {
        log_error "no setup link was made: the owner cannot sign in; run ./openprocessor user setup-link"
        return 1
    }
}
