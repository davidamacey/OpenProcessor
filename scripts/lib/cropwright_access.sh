#!/bin/bash
# =============================================================================
# cropwright_access.sh - where Cropwright is published, and its health checks
# =============================================================================
# Shared by setup-openprocessor.sh. The sign-in is the application's own accounts (chapter 13);
# the old basic-auth login in front of nginx is gone.

# The installer-side steps below use its helpers (read_env_var, env_set, prompt_line, die,
# wait_http, ...) and globals; they live here to keep setup-openprocessor.sh within its
# size baseline. `openprocessor network` sources this file too (lan_ipv4_addresses, verify_cropwright) and
# supplies the names it needs (wait_http from api_ready.sh) the same way.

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
    prev="$(read_env_var "${OP_DIR}/.env" OP_CROPWRIGHT_BIND_ADDRESS 2> /dev/null || true)"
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
    ip -4 -o addr show scope global 2> /dev/null \
        | awk '$2 !~ /^(docker|br-|veth|virbr|cni|flannel|cali|podman)/ { sub("/.*", "", $4); print $4 }'
}

# choose_cropwright_access -- where Cropwright is published.
choose_cropwright_access() {
    choose_cropwright_bind
}

# verify_cropwright HOST -- health checks of the cropwright tier; appends to the caller's `fails`.
# With a certificate in secrets/tls the port speaks https only, so the checks ask https and accept the
# certificate unchecked (the address asked is this computer's own, not a name the certificate carries).
verify_cropwright() {
    local h="$1" scheme=http flags=-fsS root="${OP_DIR:-${PROJECT_DIR:-}}"
    if [[ -s "${root}/secrets/tls/fullchain.pem" && -s "${root}/secrets/tls/privkey.pem" ]]; then
        scheme=https
        flags=-fsSk
    fi
    local base="${scheme}://${h}:${OP_CROPWRIGHT_PORT}"
    wait_http "${base}/nginx-health" 120 "" "$flags" || fails+=("cropwright /nginx-health not 200")
    wait_http "${base}/" 120 "" "$flags" || fails+=("cropwright / not 200")
    # A public route (src/domain/access.py PUBLIC_ROUTES): every other /curation route answers 401 until someone signs in.
    wait_http "${base}/curation/auth/status" 60 "" "$flags" || fails+=("cropwright cannot reach the API through its proxy (network ${OP_PROJECT}_triton_net)")
}
