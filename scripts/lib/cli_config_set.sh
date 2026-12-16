#!/bin/bash
# =============================================================================
# cli_config_set.sh - `openprocessor config image` and `openprocessor config workers`
# =============================================================================
# Sourced by cli_core.sh (cmd_config dispatches here); it supplies _env_value(), dc(), log_*(), PROJECT_DIR and
# _layout_installed()/_footprint_installed(). Both subcommands write one key of the install's .env with
# env_set_key (scripts/lib/env_generator.sh: mode 600, atomic, the value never an argument of another process) and
# print the one command that applies it. Neither prints a value of .env other than the key it writes.
#
#   config image SERVICE TAG|IMAGE   the image of one service (the OP_*_IMAGE key the installer writes for it)
#   config workers [N]               API_WORKERS, the one knob of the API's process count on both layouts

[[ -n "${_CLI_CONFIG_SET_SH_LOADED:-}" ]] && return 0
_CLI_CONFIG_SET_SH_LOADED=1

# The library directory by expansion: no `dirname` process per sourced file (a bare name has no slash).
_CLI_CONFIG_SET_SH_DIR="${BASH_SOURCE[0]}"
[[ "$_CLI_CONFIG_SET_SH_DIR" == */* ]] && _CLI_CONFIG_SET_SH_DIR="${_CLI_CONFIG_SET_SH_DIR%/*}" || _CLI_CONFIG_SET_SH_DIR=.
# shellcheck source=env_generator.sh
source "${_CLI_CONFIG_SET_SH_DIR}/env_generator.sh"
# shellcheck source=image_keys.sh
source "${_CLI_CONFIG_SET_SH_DIR}/image_keys.sh"

_CONFIG_IMAGE_USAGE="usage: openprocessor config image SERVICE TAG|IMAGE   (TAG keeps the repository; IMAGE is a whole reference such as myrepo/openprocessor:0.8.0-rc1)"
_CONFIG_WORKERS_USAGE="usage: openprocessor config workers [N]"

# How long the registry may take to say an image exists, in seconds.
CONFIG_IMAGE_REGISTRY_TIMEOUT_S=60

# _config_image_lookup SERVICE -> two lines: the .env key that sets SERVICE's image (the variable its `image:` line
# reads first), then every service that reads the same key. The compose files of this install decide it, so the
# home and the scale layout each answer for their own services. Status 3: no such service; 4: its image is not set
# by a variable (a fixed reference); 5: compose could not be read.
_config_image_lookup() {
    local config
    config="$(dc --profile '*' config --no-interpolate --format json 2> /dev/null)" || return 5
    [[ -n "$config" ]] || return 5
    python3 -c '
import json, re, sys

service = sys.argv[1]
services = json.load(sys.stdin).get("services", {})
if service not in services:
    sys.exit(3)


def key_of(name):
    found = re.match(r"\$\{([A-Za-z_][A-Za-z0-9_]*)", services[name].get("image") or "")
    return found.group(1) if found else ""


key = key_of(service)
if not key:
    sys.exit(4)
print(key)
print(" ".join(sorted(n for n in services if key_of(n) == key)))
' "$1" <<< "$config"
}

# _config_image_repo KEY -> the repository (no tag, no digest) the install uses for the image of .env key KEY: the
# registry prefix the installer writes (OP_IMAGE_REPO) with the image name of scripts/lib/image_keys.sh, or the
# upstream repository of a third-party image. Status 1 for a key that table does not know.
_config_image_repo() {
    local key env repo prefix
    for key in $(image_keys); do
        env="$(image_key_field "$key" env)"
        [[ "$env" == "$1" ]] || continue
        if [[ "$(image_key_field "$key" kind)" == build ]]; then
            prefix="$(_env_value OP_IMAGE_REPO)"
            echo "${prefix:-${OP_IMAGE_NAMESPACE:-davidamacey}}/$(image_key_field "$key" image)"
        else
            repo="$(image_key_field "$key" source)"
            repo="${repo%%@*}"
            [[ "${repo##*/}" == *:* ]] && repo="${repo%:*}"
            echo "$repo"
        fi
        return 0
    done
    return 1
}

# _config_image_local REF / _config_image_remote REF: the image is in the local image store / in its registry.
# Two functions so a test can say which one holds it.
_config_image_local() {
    docker image inspect "$1" > /dev/null 2>&1
}

_config_image_remote() {
    timeout "$CONFIG_IMAGE_REGISTRY_TIMEOUT_S" docker manifest inspect "$1" > /dev/null 2>&1
}

# _config_image_services KEYS_SERVICES -> the services as a person runs them: on the home layout the members of the
# combined container are named by the container.
_config_image_services() {
    local name seen=" " shown=()
    for name in $1; do
        name="$(compose_service_for "$PROJECT_DIR" "$name")"
        [[ "$seen" == *" ${name} "* ]] && continue
        seen+="${name} "
        shown+=("$name")
    done
    echo "${shown[*]}"
}

# _config_image_set SERVICE ARG: set the image of SERVICE in .env.
_config_image_set() {
    local service="$1" arg="$2" found rc=0 key services repo ref current
    [[ "$service" =~ ^[a-z0-9][a-z0-9_.-]*$ ]] || {
        log_error "'${service}' is not a service name; ${_CONFIG_IMAGE_USAGE}"
        return 2
    }
    found="$(_config_image_lookup "$service")" || rc=$?
    case "$rc" in
        0) ;;
        3)
            log_error "'${service}' is not a service of this install's compose files (./openprocessor status lists them)"
            return 2
            ;;
        4)
            log_error "the image of '${service}' is a fixed reference in the compose file; there is no .env key to set"
            return 2
            ;;
        *)
            log_error "could not read the compose configuration of this install"
            return 1
            ;;
    esac
    key="$(sed -n 1p <<< "$found")"
    services="$(_config_image_services "$(sed -n 2p <<< "$found")")"
    if [[ "$arg" == *[/:@]* ]]; then
        [[ "$arg" =~ ^[A-Za-z0-9][A-Za-z0-9._/:@-]*$ ]] || {
            log_error "'${arg}' is not an image reference"
            return 2
        }
        ref="$arg"
    else
        [[ "$arg" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$ ]] || {
            log_error "'${arg}' is not an image tag; ${_CONFIG_IMAGE_USAGE}"
            return 2
        }
        repo="$(_config_image_repo "$key")" || {
            log_error "${key} has no known repository: give the whole image reference instead of a tag"
            return 2
        }
        ref="${repo}:${arg}"
    fi
    if ! _config_image_local "$ref" && ! _config_image_remote "$ref"; then
        log_error "image ${ref} is neither in the local image store nor in its registry; build or pull it first (nothing was changed)"
        return 1
    fi
    current="$(_env_value "$key")"
    [[ "$current" != *@sha256:* || "$ref" == *@sha256:* ]] \
        || log_warn "${key} was pinned by digest; ${ref} is run by tag and is not verified against images.lock"
    env_set_key "${PROJECT_DIR}/.env" "$key" "$ref" || return 1
    log_success "${key}=${ref}"
    if [[ "$services" == *" "* ]]; then
        log_warn "${key} is the image of ${services// /, }: compose has one image key for them, so they all change together"
    fi
    echo "apply it with: ./openprocessor restart ${services%% *}   (recreates one service; run it for each of the others you want on the new image)"
}

cmd_config_image() {
    if (($# != 2)); then
        log_error "$_CONFIG_IMAGE_USAGE"
        return 2
    fi
    [[ -f "${PROJECT_DIR}/.env" ]] || {
        log_error "no .env at ${PROJECT_DIR}"
        return 1
    }
    _config_image_set "$1" "$2"
}

# _config_workers_cap -> the worker count the installer proposes for this layout and footprint (the sizing cap).
_config_workers_cap() {
    local key=API_WORKERS_CAP
    [[ "$(_layout_installed)" != home ]] || key=API_WORKERS_CAP_HOME
    footprint_value "$(_footprint_installed)" "$key"
}

_config_workers_show() {
    local current layout cap
    current="$(_env_value API_WORKERS)"
    layout="$(_layout_installed)"
    cap="$(_config_workers_cap)" || cap="?"
    echo "API_WORKERS=${current:-8}  (layout ${layout}; the installer sizes it as min(CPUs, ${cap}))"
    echo "  change it with: ./openprocessor config workers N"
}

# _config_workers_set N: the API's process count. uvicorn reads WEB_CONCURRENCY; the compose files (scale) and the
# member's run script (home) set it from API_WORKERS, so a WEB_CONCURRENCY line in .env changes nothing.
_config_workers_set() {
    local n="$1" total replicas cap
    [[ "$n" =~ ^[0-9]+$ ]] && ((n >= 1)) || {
        log_error "the worker count must be a whole number of 1 or more; ${_CONFIG_WORKERS_USAGE}"
        return 2
    }
    total="$(_env_value OP_DB_API_CONNECTIONS_TOTAL)"
    replicas="$(_env_value OP_API_REPLICAS)"
    total="${total:-128}"
    replicas="${replicas:-1}"
    [[ "$total" =~ ^[0-9]+$ && "$replicas" =~ ^[0-9]+$ ]] || {
        log_error "OP_DB_API_CONNECTIONS_TOTAL and OP_API_REPLICAS in .env must be whole numbers"
        return 1
    }
    if ((n * replicas > total)); then
        log_error "${n} workers x ${replicas} replica(s) is more than the ${total} database connections the API shares (OP_DB_API_CONNECTIONS_TOTAL); every worker needs one"
        return 2
    fi
    cap="$(_config_workers_cap)" || cap=""
    if [[ "$cap" =~ ^[0-9]+$ ]] && ((n > cap)); then
        log_warn "${n} is above the ${cap} the installer proposes for the $(_footprint_installed) footprint on the $(_layout_installed) layout; each worker holds about 400 MiB"
    fi
    if [[ -n "$(_env_value WEB_CONCURRENCY)" ]]; then
        log_warn "WEB_CONCURRENCY in .env is ignored: the API's worker count comes from API_WORKERS alone"
    fi
    env_set_key "${PROJECT_DIR}/.env" API_WORKERS "$n" || return 1
    log_success "API_WORKERS=${n}"
    echo "apply it with: ./openprocessor restart $(compose_python_service "$PROJECT_DIR")"
}

cmd_config_workers() {
    [[ -f "${PROJECT_DIR}/.env" ]] || {
        log_error "no .env at ${PROJECT_DIR}"
        return 1
    }
    case "$#" in
        0) _config_workers_show ;;
        1) _config_workers_set "$1" ;;
        *)
            log_error "$_CONFIG_WORKERS_USAGE"
            return 2
            ;;
    esac
}
