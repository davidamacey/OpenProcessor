#!/bin/bash
# =============================================================================
# Shared port resolution
# =============================================================================
# scripts/openprocessor.sh and scripts/setup.sh used to hardcode
# localhost:4603/4600/4605 directly in curl calls. On a shared host
# running a second isolated OpenProcessor stack (remapped ports via .env,
# see env.template's "Isolation" section) those hardcoded literals read
# ANOTHER stack's health instead of the one the script was invoked for.
#
# `env_port` reads a single KEY=value out of .env without sourcing the
# whole file (.env may hold JSON-ish values in commented-out advanced
# settings that aren't safe to `source`), matching the pattern the
# Makefile uses (`-include .env` + `API_PORT ?= 4603`).

env_port() {
    local key="$1" default="$2" root="${PROJECT_DIR:-.}"
    local -a files=()
    # the installer's computed values first, .env after it: the later line wins, as in Compose
    [[ ! -f "${root}/.install/managed.env" ]] || files+=("${root}/.install/managed.env")
    [[ ! -f "${root}/.env" ]] || files+=("${root}/.env")
    if ((${#files[@]} > 0)); then
        local value
        # `|| true`: grep exits 1 on no match, which under a caller's
        # `set -e` would otherwise abort the whole script on a missing key
        # instead of falling through to the default below.
        value="$(grep -hE "^${key}=" "${files[@]}" 2> /dev/null | tail -n1 | cut -d= -f2- || true)"
        if [[ -n "$value" ]]; then
            echo "$value"
            return 0
        fi
    fi
    echo "$default"
}

# --- Choosing a port to publish -------------------------------------------------
# The installer's port planning and `openprocessor engine-clients publish` share these.

_host_ports_from_docker_ports() {
    grep -oE '[0-9.]*:[0-9]+->' | sed -E 's/.*:([0-9]+)->/\1/' | sort -u
}

# collect_docker_ports PROJECT -> fills OWN_PORTS (PROJECT's containers) and DOCKER_PORTS (every
# container, stopped ones included); 1 when `docker ps` fails.
collect_docker_ports() {
    local out port
    OWN_PORTS=" "
    DOCKER_PORTS=" "
    out="$(docker ps --filter "label=com.docker.compose.project=$1" --format '{{.Ports}}')" || return 1
    while read -r port; do [[ -n "$port" ]] && OWN_PORTS+="${port} "; done < <(printf '%s\n' "$out" | _host_ports_from_docker_ports)
    out="$(docker ps -a --format '{{.Ports}}')" || return 1
    while read -r port; do [[ -n "$port" ]] && DOCKER_PORTS+="${port} "; done < <(printf '%s\n' "$out" | _host_ports_from_docker_ports)
    return 0
}

# port_in_use PORT -- this project's own containers count as free
port_in_use() {
    local port="$1"
    [[ "${OWN_PORTS:- }" == *" ${port} "* ]] && return 1
    [[ "${DOCKER_PORTS:- }" == *" ${port} "* ]] && return 0
    if command -v ss > /dev/null 2>&1; then
        [[ -n "$(ss -ltnH "sport = :${port}" 2> /dev/null)" ]]
        return
    fi
    if command -v lsof > /dev/null 2>&1; then
        lsof -iTCP:"${port}" -sTCP:LISTEN > /dev/null 2>&1
        return
    fi
    (exec 3<> "/dev/tcp/127.0.0.1/${port}") 2> /dev/null
}

# next_free_port PORT TAKEN -> first free port >= PORT not in TAKEN
next_free_port() {
    local port="$1" taken="${2:- }"
    while ((port <= 65535)); do
        if [[ "$taken" != *" ${port} "* ]] && ! port_in_use "$port"; then
            echo "$port"
            return 0
        fi
        port=$((port + 1))
    done
    return 1
}
