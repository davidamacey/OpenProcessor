#!/bin/bash
# =============================================================================
# cli_footprint.sh - `openprocessor footprint` and the footprint line of `config show`
# =============================================================================
# Sourced by cli_core.sh, which the `openprocessor` CLI loads lazily; it supplies _env_value(), log_*(),
# _run_setup() and PROJECT_DIR. The table of values is footprint.sh.

[[ -n "${_CLI_FOOTPRINT_SH_LOADED:-}" ]] && return 0
_CLI_FOOTPRINT_SH_LOADED=1

# The library directory by expansion: no `dirname` process per sourced file (a bare name has no slash).
_CLI_FOOTPRINT_SH_DIR="${BASH_SOURCE[0]}"
[[ "$_CLI_FOOTPRINT_SH_DIR" == */* ]] && _CLI_FOOTPRINT_SH_DIR="${_CLI_FOOTPRINT_SH_DIR%/*}" || _CLI_FOOTPRINT_SH_DIR=.
# shellcheck source=footprint.sh
source "${_CLI_FOOTPRINT_SH_DIR}/footprint.sh"

# _footprint_installed -> this install's footprint: OP_FOOTPRINT of .env, standard when it has none (an install
# made before footprints existed).
_footprint_installed() {
    local value
    value="$(_env_value OP_FOOTPRINT | tr '[:upper:]' '[:lower:]')"
    echo "${value:-standard}"
}

# _config_footprint_line: the one line `config show` prints for the footprint.
_config_footprint_line() {
    echo "footprint: $(_footprint_installed)"
}

# _footprint_off_line: the tiers this install does not run, from OP_TIERS.
_footprint_off_line() {
    local tier tiers off=()
    tiers=",$(_env_value OP_TIERS),"
    for tier in core curation segmenter vlm trainer cropwright render video; do
        [[ "$tiers" == *",${tier},"* ]] || off+=("$tier")
    done
    ((${#off[@]} > 0)) || return 0
    local IFS=,
    echo "  off: ${off[*]} (tiers not installed; add them with: ./openprocessor upgrade --tiers LIST)"
}

# _footprint_show: the footprint, its layout and the values in force.
_footprint_show() {
    local name key value
    name="$(_footprint_installed)"
    footprint_valid "$name" || {
        log_error "OP_FOOTPRINT=${name} in ${PROJECT_DIR}/.env is not tiny, small or standard"
        return 1
    }
    echo "footprint: ${name}"
    echo "  layout: $(_layout_installed) (./openprocessor layout shows and changes it)"
    _footprint_off_line
    echo "  values in force (.install/managed.env, then .env):"
    for key in API_WORKERS "${FOOTPRINT_ENV_KEYS[@]}" OP_MODEL_PRELOAD; do
        value="$(_env_value "$key")"
        [[ -z "$value" ]] || echo "    ${key}=${value}"
    done
    echo "  change it with: ./openprocessor footprint set auto|tiny|small|standard"
}

# _footprint_set NAME [installer options]: re-run this install's own installer with --footprint, the one code
# path that writes the footprint's values, checks the host against its floors and restarts the services.
# Refused while a train, probe or bake-off job holds cards (the restart would kill it); the check is the one
# `vlm use` makes, inside the API container, and a stack that is not running holds no claim.
_footprint_set() {
    local name="${1:-}"
    [[ "$name" =~ ^(auto|tiny|small|standard)$ ]] || {
        log_error "usage: openprocessor footprint set auto|tiny|small|standard"
        return 2
    }
    shift
    if _vlm_in_api lock-check; then
        log_error "a training, probe or bake-off run holds the GPUs (see GET /pause); change the footprint after it finishes"
        return 1
    fi
    _run_setup --footprint "$name" "$@"
}

cmd_footprint() {
    local sub="${1:-show}"
    shift 2> /dev/null || true
    case "$sub" in
        show) _footprint_show ;;
        set) _footprint_set "$@" ;;
        *)
            log_error "unknown footprint subcommand: ${sub} (use show or set)"
            return 2
            ;;
    esac
}
