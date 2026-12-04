#!/bin/bash
# =============================================================================
# cropwright_access.sh - where Cropwright is published, and its health checks
# =============================================================================
# Shared by setup-openprocessor.sh. The sign-in is the application's own accounts (chapter 13);
# the old basic-auth login in front of nginx is gone.

# The installer-side steps below use its helpers (read_env_var, env_set, prompt_line, die,
# wait_http, ...) and globals; they live here to keep setup-openprocessor.sh within its
# size baseline. `openprocessor network` sources this file too and supplies the same names (env_set,
# read_env_var, ENV_FILE) from the CLI's own helpers (scripts/lib/cli_network.sh).

# _choose_lan_address -> OP_LAN_ADDRESS: the address people on the network will type (default: this computer's
# first LAN address), asked when someone answers the prompt. It becomes OP_PUBLIC_URL.
# shellcheck disable=SC2034 # OP_LAN_ADDRESS is read by setup_cropwright
_choose_lan_address() {
    local detected reply
    detected="$(lan_ipv4_addresses | head -n1)"
    prompt_line reply "Address other computers will use to open it [${detected:-an IP address or name}]: " "--lan"
    OP_LAN_ADDRESS="${reply:-$detected}"
    [[ -z "$OP_LAN_ADDRESS" || "$OP_LAN_ADDRESS" =~ ^[A-Za-z0-9][A-Za-z0-9.-]*$ ]] || die "not an address or host name: ${OP_LAN_ADDRESS}" "$EXIT_USAGE"
}

# choose_cropwright_bind -> OP_CROPWRIGHT_BIND: the web UI serves this computer AND the local LAN
# (0.0.0.0) unless --local-only, or "no" at the prompt, keeps it on 127.0.0.1. Backend ports stay on
# OP_BIND_ADDRESS; LAN browsers reach the API through Cropwright's nginx on the docker network. A
# specific non-loopback --bind (say 10.0.0.5) narrows Cropwright to that interface too. An explicit --lan
# (0.0.0.0) or --local-only (127.0.0.1) beats the value of an earlier install; a plain re-run keeps it.
# shellcheck disable=SC2034 # OP_CROPWRIGHT_BIND is read by setup-openprocessor.sh and install_summary.sh
choose_cropwright_bind() {
    local reply prev
    prev="$(read_env_var "${OP_DIR}/.env" OP_CROPWRIGHT_BIND_ADDRESS 2>/dev/null || true)"
    if [[ "$OP_LOCAL_ONLY" == 1 ]]; then
        OP_CROPWRIGHT_BIND=127.0.0.1
    elif [[ "$OP_BIND_ADDRESS" != 0.0.0.0 ]] && ! is_loopback_ipv4 "$OP_BIND_ADDRESS"; then
        OP_CROPWRIGHT_BIND="$OP_BIND_ADDRESS"
    elif [[ "$OP_LAN" == 1 ]]; then
        OP_CROPWRIGHT_BIND=0.0.0.0
    elif [[ -n "$prev" ]] && is_ipv4 "$prev"; then
        OP_CROPWRIGHT_BIND="$prev"
    elif [[ "$OP_UNATTENDED" != 1 ]] && tty_usable; then
        prompt_line reply "Let other computers on your LAN open the Cropwright web UI? [Y/n]: " "--local-only"
        if [[ -z "$reply" || "${reply,,}" == y* ]]; then
            OP_CROPWRIGHT_BIND=0.0.0.0
            _choose_lan_address
        else
            OP_CROPWRIGHT_BIND=127.0.0.1
        fi
    else
        OP_CROPWRIGHT_BIND=0.0.0.0
    fi
}

# lan_ipv4_addresses -> this computer's IPv4 addresses a LAN browser can reach, one per line: the cards that
# are not docker's own, a hypervisor's or a container veth (those addresses open nothing for a person).
lan_ipv4_addresses() {
    ip -4 -o addr show scope global 2>/dev/null \
        | awk '$2 !~ /^(docker|br-|veth|virbr|cni|flannel|cali|podman)/ { sub("/.*", "", $4); print $4 }'
}

# _cropwright_origin_is_ours VALUE -- an OP_PUBLIC_URL of the plain kind this tooling writes
# (http://<ipv4>[:port] or http://localhost[:port]); a name or an https address the person set is theirs.
_cropwright_origin_is_ours() {
    [[ "$1" =~ ^http://([0-9]{1,3}(\.[0-9]{1,3}){3}|localhost)(:[0-9]+)?$ ]]
}

# cropwright_set_public_url BIND PORT [URL] -- the API accepts a sign-in or a write only from the origin of
# OP_PUBLIC_URL, the loopback ports and OP_EXTRA_ORIGINS (src/core/csrf.py; the page's own Host header is not
# trusted, because DNS rebinding forges it). A browser that opens the web app by a LAN address therefore needs
# that address as OP_PUBLIC_URL. URL, when given, is written as is. Otherwise a LAN bind writes
# http://<the bind address, or this computer's first LAN address>:PORT and a loopback bind puts
# http://localhost:PORT back; both replace only an empty value or one of this plain kind, never an address
# the person set (a name, https).
cropwright_set_public_url() {
    local bind="$1" port="$2" url="${3:-}" cur addr
    cur="$(read_env_var "$ENV_FILE" OP_PUBLIC_URL 2>/dev/null || true)"
    if [[ -z "$url" ]]; then
        [[ -z "$cur" ]] || _cropwright_origin_is_ours "$cur" || return 0
        if [[ "$bind" == 127.* ]]; then
            [[ -n "$cur" ]] || return 0
            url="http://localhost:${port}"
        else
            addr="$bind"
            [[ "$bind" == 0.0.0.0 ]] && addr="$(lan_ipv4_addresses | head -n1)"
            if [[ -z "$addr" ]]; then
                log_warn "no LAN address found for this computer: set OP_PUBLIC_URL (the address people open) in ${ENV_FILE}, or sign-in from other computers is refused"
                return 0
            fi
            url="http://${addr}:${port}"
        fi
    fi
    [[ "$url" == "$cur" ]] || env_set OP_PUBLIC_URL "$url"
}

# choose_cropwright_access -- where Cropwright is published.
choose_cropwright_access() {
    choose_cropwright_bind
}

# verify_cropwright HOST -- health checks of the cropwright tier; appends to the caller's `fails`.
verify_cropwright() {
    local h="$1"
    wait_http "http://${h}:${OP_CROPWRIGHT_PORT}/nginx-health" 120 || fails+=("cropwright /nginx-health not 200")
    wait_http "http://${h}:${OP_CROPWRIGHT_PORT}/" 120 || fails+=("cropwright / not 200")
    # A public route (src/domain/access.py PUBLIC_ROUTES): every other /curation route answers 401 until someone signs in.
    wait_http "http://${h}:${OP_CROPWRIGHT_PORT}/curation/auth/status" 60 || fails+=("cropwright cannot reach the API through its proxy (network ${OP_PROJECT}_triton_net)")
}
