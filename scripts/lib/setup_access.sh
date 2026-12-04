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
#                          (self-signed: a browser warning, no passkeys, HSTS off) or none (plain http).
#   print_owner_setup_link the install owner's one-time link, only while the owner has not set up.
# OP_TRUSTED_PROXIES needs no line: the compose files pass `cropwright` when it is empty; a person who puts
# their own reverse proxy in front sets it (INSTALLATION.md).

[[ -n "${_SETUP_ACCESS_SH_LOADED:-}" ]] && return 0
_SETUP_ACCESS_SH_LOADED=1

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

resolve_certificate() {
    _has_tier cropwright || return 0
    [[ "$OP_DRY_RUN" == 1 ]] && return 0
    local tls="${OP_DIR}/secrets/tls" marker="${OP_DIR}/.install/self_signed_tls" host choice=""
    if [[ -s "${tls}/fullchain.pem" && -s "${tls}/privkey.pem" ]]; then
        if [[ -f "$marker" ]]; then
            env_set OP_TLS_HSTS false
            log_warn "HTTPS uses a self-signed certificate: browsers warn once and passkeys will not work. For a trusted one, replace secrets/tls/fullchain.pem and privkey.pem (INSTALLATION.md)."
        else
            env_set OP_TLS_HSTS true
            log_info "HTTPS uses the certificate you supplied in secrets/tls (HSTS on)."
        fi
        return 0
    fi
    env_set OP_TLS_HSTS false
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
            if ! { mkdir -p "$tls" && chmod 700 "${OP_DIR}/secrets" "$tls"; }; then die "could not prepare ${tls}" "$EXIT_VERIFY"; fi
            bash "${OP_DIR}/scripts/tls/make_self_signed.sh" "$tls" "$host" || die "could not make the self-signed certificate" "$EXIT_VERIFY"
            : >"$marker"
            log_warn "Self-signed certificate made: browsers warn once and passkeys will not work."
            ;;
        3) log_warn "Plain http: passwords and keys cross your network in clear text." ;;
        *) log_info "Add secrets/tls/fullchain.pem and privkey.pem, then re-run ./setup-openprocessor.sh --repair." ;;
    esac
}

# print_owner_setup_link HEALTH_HOST: ask the running API whether the owner is still waiting to set up
# (the public /curation/auth/status) and, only then, print their one-time link. Setting up makes
# a password, so a link is never printed for an owner who already has one.
print_owner_setup_link() {
    local host="$1" port status
    port="$(read_env_var "$ENV_FILE" API_PORT || true)"
    status="$(curl -fsS --max-time 10 "http://${host}:${port:-4603}/curation/auth/status" 2>/dev/null)" || {
        log_warn "could not ask the API whether the owner has set up; run ./openprocessor user setup-link"
        return 0
    }
    if [[ "$status" != *'"setup_required":true'* ]]; then
        log_info "The install owner has already set up. Locked out? ./openprocessor user reset-link EMAIL"
        return 0
    fi
    echo ""
    log_step "Set up the install owner"
    "${OP_DIR}/openprocessor" user setup-link \
        || log_warn "no setup link was made; run ./openprocessor user setup-link"
}
