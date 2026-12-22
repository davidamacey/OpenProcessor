#!/bin/bash
# api_ready.sh - wait for the API to be READY (its models loaded), bounded, with progress.
#
# The api-py container's healthcheck asks /live: is the process up and serving. `compose up` and
# `service_healthy` dependents therefore resolve in seconds. Whether the required models
# are READY is readiness, and that is what this waits for (docker docs, HEALTHCHECK: a check says
# the container works; the engine loads its preload list before it serves, in minutes on
# TensorRT engines, after the server is up). `./openprocessor start` and the installer both use it.
# Sourced by `openprocessor` and by setup-openprocessor.sh, which supply log_info/warn/error/success.
# It also holds wait_http, the bounded wait for one URL, shared the same way (the installer's health
# checks and `openprocessor network`).

[[ -n "${_API_READY_SH_LOADED:-}" ]] && return 0
_API_READY_SH_LOADED=1

# One hour: a first start under heavy host load loaded the engines in about 31 minutes. OP_READY_TIMEOUT
# (seconds) replaces it; OP_HEALTH_TIMEOUT, the installer's cap on every wait, still lowers it.
API_READY_DEFAULT_TIMEOUT_S=3600
# The wait also ends when the engine answers, no model is loading and nothing has changed this long
# (OP_READY_STALL_S replaces it): waiting longer cannot help, and the hour above would be spent for nothing.
API_READY_DEFAULT_STALL_S=600
_API_READY_STEP_S=5
_API_READY_HEARTBEAT_S=60

# _api_ready_fetch URL -- the HTTP code on the first line, then the body. 000 when nothing answers.
_api_ready_fetch() {
    local url="$1" tmp code
    tmp="$(mktemp)" || {
        echo 000; return 0
    }
    code="$(curl -sS -o "$tmp" -w '%{http_code}' --max-time 10 "$url" 2> /dev/null)" || code=000
    printf '%s\n' "${code:-000}"
    cat "$tmp" 2> /dev/null
    rm -f "$tmp"
}

_api_ready_sleep() { sleep "$1"; }

# _api_ready_pending BODY -- one `name|state|reason` line per required model that is not READY,
# from `services.models.not_ready` of a 503 /ready (src/routers/health.py).
_api_ready_pending() {
    local body="${1//$'\n'/ }"
    { grep -o '"name":"[^"]*","state":"[^"]*","reason":"[^"]*"' <<< "$body" || true; } \
        | sed -E 's/^"name":"([^"]*)","state":"([^"]*)","reason":"([^"]*)"$/\1|\2|\3/'
}

# _api_ready_loadable BODY -- how many models `services.models.loadable` names: the required models the start list
# leaves out, which only have to be loadable. They are not waited for, so they are left
# out of "n of m". 0 for a body that has no such list.
_api_ready_loadable() {
    local list
    list="$({ grep -o '"loadable":\[[^]]*\]' <<< "${1//$'\n'/ }" || true; } | head -n1)"
    list="${list#*:}"
    { grep -o '"[^"]*"' <<< "$list" || true; } | wc -l
}

# _api_ready_failed STATE REASON -- 0 when the model will not load by waiting: not in the
# repository, a size that does not match, or a load that failed (an UNAVAILABLE with a reason that
# is not a plain "unloaded").
_api_ready_failed() {
    case "$1" in
        MISSING | MISCONFIGURED) return 0 ;;
        UNAVAILABLE)
            [[ -z "$2" ]] && return 1
            case "$2" in *[Uu]nload*) return 1 ;; esac
            return 0
            ;;
    esac
    return 1
}

# _api_ready_assess CODE BODY -- what one /ready answer says. Sets _API_READY_VERDICT (ready |
# waiting | failed), _API_READY_LINE (one line: "models READY n of m: waiting for ...") and
# _API_READY_FAILED (one `name (STATE): reason` line per model not READY). _API_READY_IDLE is set when the
# engine judged every such model and none of them is LOADING: it then holds what the next answer must
# change for the wait to be moving. _API_READY_ENGINE_DOWN is 1 when the API answers and the engine does not.
_api_ready_assess() {
    local code="$1" body="${2//$'\n'/ }" pending required n=0 names="" all_failed=1 name state reason
    local moving=0
    _API_READY_VERDICT=waiting _API_READY_FAILED="" _API_READY_IDLE="" _API_READY_ENGINE_DOWN=0
    if [[ "$code" == 200 ]]; then
        _API_READY_VERDICT=ready _API_READY_LINE="ready"
        return 0
    fi
    pending="$(_api_ready_pending "$body")"
    if [[ -z "$pending" ]]; then
        if [[ "$code" == 000 ]]; then
            _API_READY_LINE="the API does not answer yet"
        elif grep -q '"frame_engine":{"ok":false' <<< "$body"; then
            _API_READY_LINE="waiting for the frame engine (HTTP ${code})" _API_READY_ENGINE_DOWN=1
        else
            _API_READY_LINE="the API answered HTTP ${code}, not ready yet"
        fi
        return 0
    fi
    required="$({ grep -o '"required":[0-9]*' <<< "$body" || true; } | head -n1 | cut -d: -f2)"
    [[ -n "$required" ]] && required=$((required - $(_api_ready_loadable "$body")))
    while IFS='|' read -r name state reason; do
        n=$((n + 1))
        _api_ready_failed "$state" "$reason" || all_failed=0
        # UNKNOWN: the index could not be read (an engine busy loading), so nothing is known about this model.
        [[ "$state" != LOADING && "$state" != UNKNOWN ]] || moving=1
        ((n <= 4)) && names+="${names:+, }${name} (${state})"
        _API_READY_FAILED+="${name} (${state}): ${reason:-no reason given}"$'\n'
    done <<< "$pending"
    ((n > 4)) && names+=", and $((n - 4)) more"
    if [[ -n "$required" ]]; then
        _API_READY_LINE="models READY $((required - n)) of ${required}: waiting for ${names}"
    else
        _API_READY_LINE="models not READY: ${names}"
    fi
    ((all_failed)) && _API_READY_VERDICT=failed
    ((moving)) || _API_READY_IDLE="${_API_READY_LINE}"$'\n'"${_API_READY_FAILED}"
    return 0
}

# _api_ready_report HEADLINE -- the models of the last answer (state and engine reason) and the one command
# that repairs them.
_api_ready_report() {
    local row
    log_error "$1"
    while IFS= read -r row; do [[ -n "$row" ]] && echo "  ${row}"; done <<< "$_API_READY_FAILED"
    log_error "Repair them with ./openprocessor models repair; logs: ./openprocessor logs frame-engine"
}

# api_ready_status_line BASE_URL -- for `status`: one line while the API is not ready, nothing when it is.
api_ready_status_line() {
    local out code
    out="$(_api_ready_fetch "$1/ready")"
    code="${out%%$'\n'*}"
    _api_ready_assess "$code" "${out#*$'\n'}"
    [[ "$_API_READY_VERDICT" == ready ]] && return 0
    printf '  %-20s%s\n' "Models:" "${_API_READY_LINE}"
}

# api_ready_wait BASE_URL [SECONDS]
# 0 ready | 1 a model cannot load, or nothing is loading and nothing changes (each model named, with its
# reason) | 2 still loading, or the engine does not answer, when the bound ran out.
api_ready_wait() {
    local base="$1" secs="${2:-$API_READY_DEFAULT_TIMEOUT_S}" waited=0 shown_at=0 last="" out code step
    local stall="${OP_READY_STALL_S:-$API_READY_DEFAULT_STALL_S}" idle="" idle_since=0
    [[ -n "${OP_HEALTH_TIMEOUT:-}" ]] && ((OP_HEALTH_TIMEOUT < secs)) && secs=$OP_HEALTH_TIMEOUT
    if [[ ! "$stall" =~ ^[1-9][0-9]*$ ]]; then
        log_warn "OP_READY_STALL_S=${stall} is not a whole number of seconds: using ${API_READY_DEFAULT_STALL_S}"
        stall=$API_READY_DEFAULT_STALL_S
    fi
    log_info "Waiting for the API to be ready: the models load after the services start (bound ${secs}s, OP_READY_TIMEOUT)"
    while :; do
        out="$(_api_ready_fetch "${base}/ready")"
        code="${out%%$'\n'*}"
        _api_ready_assess "$code" "${out#*$'\n'}"
        case "$_API_READY_VERDICT" in
            ready)
                log_success "API is ready"
                return 0
                ;;
            failed)
                _api_ready_report "Models that will not load by waiting:"
                return 1
                ;;
        esac
        if [[ -z "$_API_READY_IDLE" || "$_API_READY_IDLE" != "$idle" ]]; then
            idle="$_API_READY_IDLE" idle_since=$waited
        elif ((waited - idle_since >= stall)); then
            _api_ready_report "Stopped waiting: no model is loading and nothing changed for ${stall} s. Not READY:"
            return 1
        fi
        if [[ "$_API_READY_LINE" != "$last" ]] || ((waited - shown_at >= _API_READY_HEARTBEAT_S)); then
            log_info "${_API_READY_LINE}  [${waited}s of ${secs}s]"
            last="$_API_READY_LINE" shown_at=$waited
        fi
        if ((waited >= secs)); then
            if ((_API_READY_ENGINE_DOWN)); then
                log_warn "Stopped waiting after ${secs}s; the frame engine does not answer. See ./openprocessor logs frame-engine: a model of its start list that it cannot load ends its start"
            else
                log_warn "Stopped waiting after ${secs}s; still loading: ${last}. The services keep running and keep loading; see ./openprocessor status, or wait longer with OP_READY_TIMEOUT=<seconds> ./openprocessor start"
            fi
            return 2
        fi
        step=$((secs - waited < _API_READY_STEP_S ? secs - waited : _API_READY_STEP_S))
        _api_ready_sleep "$step"
        waited=$((waited + step))
    done
}

# _wait_http_dead SERVICE -- why the service's container will not answer by waiting ("" when it may).
_wait_http_dead() {
    local row state="" code=0 id=""
    row="$(dc ps -a --format json "$1" 2> /dev/null)" || return 0
    [[ "$row" =~ \"State\":\"([a-z]+)\" ]] && state="${BASH_REMATCH[1]}"
    [[ "$row" =~ \"ExitCode\":([0-9]+) ]] && code="${BASH_REMATCH[1]}"
    case "$state" in
        exited) echo "exited with code ${code}" ;;
        restarting)
            if ((code != 0)); then
                echo "restarting after exit code ${code}"
            elif [[ "$row" =~ \"ID\":\"([^\"]+)\" ]]; then
                id="${BASH_REMATCH[1]}"
                [[ "$(docker inspect --format '{{.State.OOMKilled}}' "$id" 2> /dev/null)" != true ]] \
                    || echo "restarting after it ran out of memory"
            fi
            ;;
    esac
}

# wait_http URL SECONDS [GREP_FIXED [CURL_FLAGS [CURL_CONFIG [COMPOSE_SERVICE]]]] -- until 200 (and body contains
# GREP); -sS accepts any status. With a COMPOSE_SERVICE (the caller supplies dc) the wait also ends, showing the
# container's last log lines, when that container has stopped or is crash looping (read every sixth poll).
wait_http() {
    local url="$1" secs="$2" want="${3:-}" waited=0 step body curlf="${4:--fsS}" cfg="${5:-}" service="${6:-}"
    local polls=0 dead
    local -a extra=()
    [[ -n "$cfg" ]] && extra=(-K "$cfg")
    local cap="${OP_HEALTH_TIMEOUT:-}"
    [[ -n "$cap" ]] && ((cap < secs)) && secs=$cap
    while :; do
        if body="$(curl "$curlf" ${extra[@]+"${extra[@]}"} --max-time 10 "$url" 2> /dev/null)"; then
            body="${body//[[:space:]]/}"
            if [[ -z "$want" || "$body" == *"$want"* ]]; then
                return 0
            fi
        fi
        ((waited >= secs)) && return 1
        # The last pause stops at the deadline, so OP_HEALTH_TIMEOUT=1 waits 1 s, not 5.
        step=$((secs - waited < 5 ? secs - waited : 5))
        sleep "$step"
        waited=$((waited + step))
        polls=$((polls + 1))
        if [[ -n "$service" ]] && ((polls % 6 == 0)); then
            dead="$(_wait_http_dead "$service")"
            if [[ -n "$dead" ]]; then
                log_error "${service}: the container ${dead}, so ${url} will not answer; its last log lines:"
                dc logs --no-color --tail 30 "$service" >&2 || true
                return 1
            fi
        fi
    done
}
