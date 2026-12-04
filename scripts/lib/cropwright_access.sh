#!/bin/bash
# =============================================================================
# cropwright_access.sh - where Cropwright is published, and its health checks
# =============================================================================
# Shared by setup-openprocessor.sh. The sign-in is the application's own accounts (chapter 13);
# the old basic-auth login in front of nginx is gone.

# The installer-side steps below use its helpers (read_env_var, env_set, prompt_line, die,
# wait_http, ...) and globals; they live here to keep setup-openprocessor.sh within its
# size baseline.

# choose_cropwright_bind -> OP_CROPWRIGHT_BIND: the web UI serves this computer AND the local LAN
# (0.0.0.0) unless --local-only, or "no" at the prompt, keeps it on 127.0.0.1. Backend ports stay on
# OP_BIND_ADDRESS; LAN browsers reach the API through Cropwright's nginx on the docker network. A
# specific non-loopback --bind (say 10.0.0.5) narrows Cropwright to that interface too.
# shellcheck disable=SC2034 # OP_CROPWRIGHT_BIND is read by setup-openprocessor.sh and install_summary.sh
choose_cropwright_bind() {
    local reply prev
    prev="$(read_env_var "${OP_DIR}/.env" OP_CROPWRIGHT_BIND_ADDRESS 2>/dev/null || true)"
    if [[ "$OP_LOCAL_ONLY" == 1 ]]; then
        OP_CROPWRIGHT_BIND=127.0.0.1
    elif [[ "$OP_BIND_ADDRESS" != 0.0.0.0 ]] && ! is_loopback_ipv4 "$OP_BIND_ADDRESS"; then
        OP_CROPWRIGHT_BIND="$OP_BIND_ADDRESS"
    elif [[ -n "$prev" ]] && is_ipv4 "$prev"; then
        OP_CROPWRIGHT_BIND="$prev"
    elif [[ "$OP_UNATTENDED" != 1 ]] && tty_usable; then
        prompt_line reply "Let other computers on your LAN open the Cropwright web UI? [Y/n]: " "--local-only"
        if [[ -z "$reply" || "${reply,,}" == y* ]]; then OP_CROPWRIGHT_BIND=0.0.0.0; else OP_CROPWRIGHT_BIND=127.0.0.1; fi
    else
        OP_CROPWRIGHT_BIND=0.0.0.0
    fi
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
