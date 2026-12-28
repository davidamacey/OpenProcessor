#!/bin/bash
# =============================================================================
# acceptance_lib.sh - state, evidence, HTTP, polling and cleanup helpers
# =============================================================================
# Sourced by acceptance_run.sh, which owns the options, WORKDIR and the
# phase runner. Not runnable on its own.

# Variables are assigned by acceptance_run.sh before this file is sourced.
# shellcheck disable=SC2154

# ---------------------------------------------------------------------------
# helpers: state, evidence, HTTP, polling
# ---------------------------------------------------------------------------
st_set() { printf '%s' "$2" > "$WORKDIR/state/$1"; }
st_get() { [[ -f "$WORKDIR/state/$1" ]] && cat "$WORKDIR/state/$1" || true; }
st_add() { printf '%s\n' "$2" >> "$WORKDIR/state/$1"; }

EV_FILE=""
ev() { printf '%s\n' "$*" >> "$EV_FILE"; }
# `exit` inside $(...) or <(...) leaves only that subshell, so fail also drops a marker file the phase
# runner checks: a failure anywhere under a phase fails the phase (bash manual, "Command Execution
# Environment": command substitution and process substitution run in a subshell environment).
fail() {
    ev "FAIL: $*"
    : > "${EV_FILE}.failed"; exit 1
}
skip() {
    ev "SKIP: $*"; exit 77
}

HTTP_CODE=000
BODY=""
# api METHOD PATH [extra curl args...]: sets HTTP_CODE and BODY (a file). A 503 with Retry-After and the code
# engine_unavailable (the models are loading), database_busy or rate_limiter_unavailable means "ask again" and nothing
# was stored: as every client of the product does, the call waits the answer's Retry-After and is sent again, until
# MODELS_WAIT_S have passed since the first answer. Then the 503 stands, so the phase fails when the server never
# becomes ready. The time it took is evidence. An answer that names a model that does
# not load (load_failed, and not for a full card) is no wait: it stands at once.
api() {
    local began now
    _api_once "$@"
    _asked_to_wait || return 0
    began=$(date +%s)
    while _asked_to_wait; do
        now=$(date +%s)
        if ((now + RETRY_AFTER > began + MODELS_WAIT_S)); then
            ev "$1 $2: the server still asked to wait after $((now - began)) s (bound ${MODELS_WAIT_S} s)"
            return 0
        fi
        sleep "$RETRY_AFTER"
        _api_once "$@"
    done
    ev "$1 $2: waited $(($(date +%s) - began)) s more as the server asked, then HTTP ${HTTP_CODE}"
}
RETRY_AFTER=""
# The longest single request since a phase last set it to 0, in seconds: each try that was asked to wait counts alone.
HTTP_LONGEST_S=0
_asked_to_wait() {
    [[ "$HTTP_CODE" == 503 && "$RETRY_AFTER" =~ ^[0-9]+$ ]] \
        && jq -e '((.code? // .detail.error?) | IN("engine_unavailable", "database_busy", "rate_limiter_unavailable"))
            and .load_failed?.card_full != false' "$BODY" > /dev/null 2>&1
}
_api_once() {
    local method="$1" path="$2" headers="$WORKDIR/headers.$RANDOM$RANDOM" wrote failed=0 seconds=""
    shift 2
    BODY="$WORKDIR/body.$RANDOM$RANDOM"
    wrote="$(curl -sS -D "$headers" -o "$BODY" -w '%{http_code} %{time_total}' --max-time "$HTTP_TIMEOUT" \
        -H "@${AUTH_HEADER_FILE}" -X "$method" "$@" "${BASE_URL}${path}" 2>> "$WORKDIR/curl.err")" || failed=1
    read -r HTTP_CODE seconds <<< "$wrote" || true
    ((failed == 0)) || HTTP_CODE=000
    HTTP_LONGEST_S="$(awk -v a="$HTTP_LONGEST_S" -v b="${seconds:-0}" 'BEGIN { print (b + 0 > a + 0) ? b : a }')"
    RETRY_AFTER="$(awk 'tolower($1) == "retry-after:" { v = $2 } END { sub(/\r$/, "", v); print v }' "$headers" 2> /dev/null)"
    rm -f "$headers"
}
api_json() { api "$1" "$2" -H 'Content-Type: application/json' --data "${3:-{\}}"; }
# api_known PATH: GET a list until its total is known and fail on anything but 200. A count that missed its 50 ms budget
# answers total_unknown with a total of 0, as designed (the rule of tests/live/_totals.py: 40 asks, 0.5 s apart).
api_known() {
    local ask
    for ((ask = 0; ask < 40; ask++)); do
        ((ask == 0)) || sleep 0.5
        api GET "$1"
        expect 200
        ! jq -e '.total_unknown == true' "$BODY" > /dev/null 2>&1 || continue
        return 0
    done
    fail "GET $1: the total is still unknown after 40 asks"
}
snippet() { head -c 300 "$BODY" 2> /dev/null | tr '\n' ' '; }
# expect CODE...: fail unless HTTP_CODE is one of the listed codes
expect() {
    local c
    for c in "$@"; do [[ "$HTTP_CODE" == "$c" ]] && return 0; done
    fail "HTTP ${HTTP_CODE} (wanted $*): $(snippet)"
}
jqb() { jq -r "$1" "$BODY" 2> /dev/null; }
# transport_error: curl's last line (HTTP_CODE 000 means no HTTP answer at all).
transport_error() { tail -n 1 "$WORKDIR/curl.err" 2> /dev/null; }
# need_absent WHAT NAME PATH: the phase may create NAME only when GET PATH answers 404. A 200 means it exists, and
# the run refuses to reuse it and later delete what it did not make. Any other answer fails with what was said: a
# transport failure (HTTP 000) is a down API, never "exists".
need_absent() {
    api GET "$3"
    case "$HTTP_CODE" in
        404) return 0 ;;
        200) fail "$1 '$2' already exists; refusing to reuse and later delete it" ;;
        000) fail "cannot check whether $1 '$2' exists: the API at ${BASE_URL} does not answer ($(transport_error))" ;;
        *) fail "cannot check whether $1 '$2' exists: HTTP ${HTTP_CODE}: $(snippet)" ;;
    esac
}
# poll TIMEOUT_S CMD...: run CMD every POLL_S until it returns 0.
poll() {
    local timeout="$1" deadline
    shift
    deadline=$(($(date +%s) + timeout))
    while true; do
        "$@" && return 0
        (($(date +%s) >= deadline)) && return 1
        sleep "$POLL_S"
    done
}

is_selected() {
    local n="$1"
    if [[ -n "$ONLY" ]]; then
        [[ ",${ONLY}," == *",${n},"* ]] || return 1
    fi
    return 0
}
is_skipped() { [[ ",${SKIP}," == *",$1,"* ]]; }

# ---------------------------------------------------------------------------
# curation-evaluator: on demand, never part of a plain `curation up`
# ---------------------------------------------------------------------------
evaluator_ids() {
    [[ -n "$PROJECT_NAME" ]] || return 0
    docker ps -q --filter "label=com.docker.compose.project=${PROJECT_NAME}" \
        --filter "label=com.docker.compose.service=curation-evaluator"
}
# start_evaluator: succeeds when the evaluator runs; remembers that this run
# started it so stop_evaluator (and cleanup) only stops what it started.
start_evaluator() {
    [[ -z "$(evaluator_ids)" ]] || return 0
    [[ -n "$PROJECT_NAME" && -n "$INSTALL_DIR" && -x "${INSTALL_DIR}/openprocessor" ]] || return 1
    "${INSTALL_DIR}/openprocessor" curation up curation-evaluator >> "$WORKDIR/evaluator.log" 2>&1 || return 1
    st_set evaluator_started 1
    [[ -n "$(evaluator_ids)" ]]
}
stop_evaluator() {
    [[ "$(st_get evaluator_started)" == 1 ]] || return 0
    local ids
    ids="$(evaluator_ids | tr '\n' ' ')"
    # shellcheck disable=SC2086
    [[ -z "$ids" ]] || docker stop $ids >> "$WORKDIR/evaluator.log" 2>&1 || return 1
    st_set evaluator_started 0
}

# ---------------------------------------------------------------------------
# cleanup: always delete the throwaway project and the models this run promoted
# ---------------------------------------------------------------------------
# cancel_project_jobs: cancel what the project reports as running (the dry-run
# delete lists it) so the delete is not refused with project_busy. A bake-off
# has no cancel route: it needs the evaluator to drain, so make sure one runs.
cancel_project_jobs() {
    api DELETE "${PROJECT_API}?confirm=${SLUG}&dry_run=true"
    [[ "$HTTP_CODE" == 200 ]] || return 0
    local kind id jobs
    jobs="$(jq -r '.running_jobs[]? | "\(.kind) \(.id)"' "$BODY" 2> /dev/null)"
    while read -r kind id; do
        [[ -n "$kind" ]] || continue
        case "$kind" in
            train) api POST "${PROJECT_API}/train/cancel/${id}" ;;
            autolabel) api POST "${PROJECT_API}/pipeline/auto_label/cancel" ;;
            bakeoff) start_evaluator || true ;;
        esac
        ev "cleanup: cancelled/drained ${kind} ${id}"
    done <<< "$jobs"
}

# wait_project_gone [SLUG]: DELETE answers 202 and removes the project in the background (job
# project_delete); the documented end signal is GET /projects/{project} -> 404. Bounded;
# HTTP_CODE keeps the last answer for the caller's message. Default: the run's own project.
wait_project_gone() {
    local slug="${1:-$SLUG}"
    _gone() {
        api GET "${API_PREFIX}/projects/${slug}"
        [[ "$HTTP_CODE" == 404 ]]
    }
    poll "${GONE_TIMEOUT}" _gone && return 0
    GONE_MSG="project ${slug} still resolves after ${GONE_TIMEOUT}s (last HTTP ${HTTP_CODE}); DELETE answered 202 and the project_delete job has not finished"
    echo "acceptance_run.sh: ${GONE_MSG}" >&2
    return 1
}

# api_answers: the API gives any HTTP answer on /live (the front answers it without the database).
api_answers() {
    api GET /live
    [[ "$HTTP_CODE" != 000 ]]
}

cleanup_resources() {
    [[ "$(st_get cleaned)" == 1 ]] && return 0
    # --keep-data: the projects stay; an evaluator this run started is still stopped
    if ((KEEP_DATA)); then
        stop_evaluator
        return
    fi
    # Every delete below is a bounded poll; against a down API each one would wait its whole bound (RR11: 90 min in the
    # teardown, then the exit trap again until the tier's timeout). No answer within API_DOWN_TIMEOUT: give up at once.
    if [[ -n "$(st_get promoted_models)$(st_get extra_projects)" || "$(st_get project_created)" == 1 ]] \
        && ! poll "$API_DOWN_TIMEOUT" api_answers; then
        GONE_MSG="the API at ${BASE_URL} gave no answer for ${API_DOWN_TIMEOUT}s ($(transport_error)): the stack is down, so nothing of project ${SLUG} could be deleted"
        echo "acceptance_run.sh: ${GONE_MSG}" >&2
        stop_evaluator || true
        return 1
    fi
    local rc=0 m
    local models
    models="$(st_get promoted_models)"
    if [[ -n "$models" ]]; then
        while IFS= read -r m; do
            [[ -z "$m" ]] && continue
            api DELETE "${PROJECT_API}/models/${m}?force=true"
            case "$HTTP_CODE" in 200 | 202 | 404) ;; *) rc=1 ;; esac
        done <<< "$models"
    fi
    # throwaway projects of the import and combine phases (listed before they are created)
    local extra
    while IFS= read -r extra; do
        [[ -z "$extra" ]] && continue
        _delete_extra() {
            api DELETE "${API_PREFIX}/projects/${extra}?confirm=${extra}&force=true"
            case "$HTTP_CODE" in 200 | 202 | 404) return 0 ;; esac
            return 1
        }
        # the delete is asynchronous: wait for the project_delete job's end signal (404), bounded
        { poll "$PHASE_TIMEOUT" _delete_extra && wait_project_gone "$extra"; } || rc=1
    done <<< "$(st_get extra_projects)"
    if [[ "$(st_get project_created)" == 1 ]]; then
        # project_busy (409) while a job runs: cancel it and retry until it drains
        _delete_project() {
            api DELETE "${PROJECT_API}?confirm=${SLUG}&force=true"
            case "$HTTP_CODE" in
                200 | 202 | 404) return 0 ;;
                409) cancel_project_jobs ;;
            esac
            return 1
        }
        poll "$PHASE_TIMEOUT" _delete_project || rc=1
    fi
    if [[ "$(st_get project_created)" == 1 && $rc == 0 ]]; then
        # project delete is asynchronous (status "deleting"): wait for 404
        wait_project_gone || rc=1
    fi
    stop_evaluator || rc=1
    ((rc == 0)) && st_set cleaned 1
    return "$rc"
}

on_exit() {
    local code=$?
    trap - EXIT INT TERM
    cleanup_resources || echo "acceptance_run.sh: WARNING: cleanup of project '${SLUG}' did not complete" >&2
    rm -f "${AUTH_HEADER_FILE:-}"
    exit "$code"
}
CHILD=""
on_signal() {
    echo "acceptance_run.sh: interrupted" >&2
    if [[ -n "$CHILD" ]]; then
        pkill -TERM -P "$CHILD" 2> /dev/null || true
        kill -TERM "$CHILD" 2> /dev/null || true
    fi
    exit 130
}
trap on_exit EXIT
trap on_signal INT TERM
