#!/bin/bash
# =============================================================================
# cli_layout.sh - `openprocessor layout` and `openprocessor reload`
# =============================================================================
# Sourced by cli_core.sh, which the `openprocessor` CLI loads lazily; it supplies _env_value(), dc(), log_*(),
# _run_setup(), PROJECT_DIR and OP_PROJECT. The layouts and their rules are footprint.sh and compose_files.sh;
# docs/design/v080_rust/07_deployment_layouts_plan.md sections 5 and 6.

[[ -n "${_CLI_LAYOUT_SH_LOADED:-}" ]] && return 0
_CLI_LAYOUT_SH_LOADED=1

# The library directory by expansion: no `dirname` process per sourced file (a bare name has no slash).
_CLI_LAYOUT_SH_DIR="${BASH_SOURCE[0]}"
[[ "$_CLI_LAYOUT_SH_DIR" == */* ]] && _CLI_LAYOUT_SH_DIR="${_CLI_LAYOUT_SH_DIR%/*}" || _CLI_LAYOUT_SH_DIR=.
# shellcheck source=footprint.sh
source "${_CLI_LAYOUT_SH_DIR}/footprint.sh"
# shellcheck source=compose_files.sh
source "${_CLI_LAYOUT_SH_DIR}/compose_files.sh"

# The wait for running jobs of `layout set --wait`: bound and step, in seconds.
LAYOUT_WAIT_DEFAULT_S=1800
LAYOUT_WAIT_STEP_S=10

# _layout_running_jobs -> the number of jobs that are running (or being cancelled), printed. A stack that is not
# up holds none (0). The jobs table is row-level secured, so the read sets the deployment scope for its one
# transaction (the multi-statement -c string is one transaction and prints the last result).
# Non-zero, nothing printed, when the database is up and does not answer: the caller refuses.
_layout_running_jobs() {
    local count
    [[ -n "$(dc ps --status running -q postgres 2> /dev/null)" ]] || {
        echo 0
        return 0
    }
    count="$(dc exec -T postgres psql -U op_owner -d openprocessor -Atc \
        "SELECT set_config('op.scope', 'deployment', true); SELECT count(*) FROM jobs WHERE status IN ('running', 'cancelling')" \
        2> /dev/null | tail -n 1 | tr -d '[:space:]')" || return 1
    [[ "$count" =~ ^[0-9]+$ ]] || return 1
    echo "$count"
}

# _layout_wait_idle TIMEOUT_S -> 0 when no job is running, waiting up to TIMEOUT_S seconds for the running ones;
# 1 when work is still running after that (or the database does not answer).
_layout_wait_idle() {
    local deadline=$((SECONDS + $1)) count
    while :; do
        count="$(_layout_running_jobs)" || {
            log_error "could not read the running jobs from the database"
            return 1
        }
        ((count == 0)) && return 0
        ((SECONDS < deadline)) || return 1
        log_info "${count} job(s) running; waiting for them to finish (bounded by --timeout)"
        sleep "$LAYOUT_WAIT_STEP_S"
    done
}

# _layout_installed -> this install's layout (OP_LAYOUT, else the one its footprint implies).
_layout_installed() {
    compose_layout "$PROJECT_DIR"
}

# _config_layout_line: the one line `config show` prints for the layout.
_config_layout_line() {
    layout_line "$(_layout_installed)" || echo "layout: $(_layout_installed) (not home or scale)"
}

_layout_show() {
    local name
    name="$(_layout_installed)"
    layout_valid "$name" || {
        log_error "OP_LAYOUT=${name} in ${PROJECT_DIR}/.env is not home or scale"
        return 1
    }
    layout_line "$name"
    echo "  footprint: $(_footprint_installed)"
    echo "  change it with: ./openprocessor layout set home|scale"
}

# _layout_set NAME [--wait] [--timeout SECONDS]: re-run this install's own installer with --layout, the one code
# path that writes the layout's values, stops the services the new layout does not start (compose_stop_inactive),
# starts the new set and waits until the API answers. There is no data step: volumes, bind mounts, the database
# and the queue are the same in both layouts. A message delivered and not acknowledged is redelivered after the
# visibility timeout, and the reaper handles abandoned jobs as before. Rollback is `layout set` back.
# Refused while a training, probe or bake-off run holds the GPUs, and while any job runs unless --wait.
_layout_set() {
    local name="${1:-}" wait=0 timeout="$LAYOUT_WAIT_DEFAULT_S" footprint
    layout_valid "$name" || {
        log_error "usage: openprocessor layout set home|scale [--wait] [--timeout SECONDS]"
        return 2
    }
    shift
    while (($#)); do
        case "$1" in
            --wait)
                wait=1
                shift
                ;;
            --timeout)
                [[ "${2:-}" =~ ^[0-9]+$ ]] || {
                    log_error "--timeout needs a number of seconds"
                    return 2
                }
                timeout="$2"
                shift 2
                ;;
            *)
                log_error "unknown option '$1'; usage: openprocessor layout set home|scale [--wait] [--timeout SECONDS]"
                return 2
                ;;
        esac
    done
    footprint="$(_footprint_installed)"
    layout_pair_valid "$name" "$footprint" || {
        log_error "the ${name} layout needs the standard footprint and this install is ${footprint}: ./openprocessor footprint set standard first"
        return 2
    }
    if [[ "$(_layout_installed)" == "$name" ]]; then
        log_info "this install already runs the ${name} layout"
        return 0
    fi
    if _vlm_in_api lock-check; then
        log_error "a training, probe or bake-off run holds the GPUs (see GET /pause); change the layout after it finishes"
        return 1
    fi
    if ((wait)); then
        _layout_wait_idle "$timeout" || {
            log_error "jobs are still running after ${timeout} s; the layout was not changed"
            return 1
        }
    else
        local count
        count="$(_layout_running_jobs)" || {
            log_error "could not read the running jobs from the database; the layout was not changed (--wait waits for them)"
            return 1
        }
        if ((count > 0)); then
            log_error "${count} job(s) are running; changing the layout restarts the app. Wait for them, or pass --wait"
            return 1
        fi
    fi
    _run_setup --layout "$name"
}

cmd_layout() {
    local sub="${1:-show}"
    shift 2> /dev/null || true
    case "$sub" in
        show) _layout_show ;;
        set) _layout_set "$@" ;;
        *)
            log_error "unknown layout subcommand: ${sub} (use show or set)"
            return 2
            ;;
    esac
}

# reload MEMBER: restart one process of the combined container, not the container. It applies code edits only
# (a changed .env key or mount needs `restart`, which recreates the container). On the split layout the service
# keeps its container and its source mount, so a plain restart reloads the code.
cmd_reload() {
    local member="${1:-}"
    if [[ -z "$member" ]]; then
        log_error "usage: openprocessor reload MEMBER (home: ${COMPOSE_HOME_MEMBERS[*]}; scale: a service name)"
        return 2
    fi
    if compose_home_layout "$PROJECT_DIR"; then
        compose_reload_members "$PROJECT_DIR" "$member" || return $?
        log_success "${member} restarted inside api (code edits only; a changed .env needs: ./openprocessor restart api)"
    else
        dc restart "$member"
    fi
}
