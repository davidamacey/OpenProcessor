#!/bin/bash
# =============================================================================
# model_setup.sh - the model install groups: verified weights into the model repository
# =============================================================================
# Shared by setup-openprocessor.sh and the `openprocessor models` CLI. One implementation, per the
# installer plan (the installer design section 4).
#
# The frame engine serves every model itself from <name>/<version>/model.safetensors plus model.json,
# so a group downloads each model's publisher checkpoint (pinned by SHA-256) and converts it on this machine
# into that pair (export/install_weights.py, run in the export image); nothing is republished and nothing
# is built for a GPU by the weights groups. The last group, `engines`, builds the TensorRT engines of those models
# on the engine's card (plan 09 section 4.3; skipped with --executor rust). The engine loads its preload list when
# it starts, so the groups run before it does and a restart picks up new weights and engines.
#
# Every compose invocation here goes through the caller's dc() wrapper;
# this file never calls `docker compose` directly
# (tests/installer/test_static.py enforces this).
#
# Caller contract (all read at call time, never at source time):
#   dc()                  compose wrapper (always passes -p and --env-file)
#   OP_DIR                install dir (holds models/, pytorch_models/, .install/)
#   OP_DRY_RUN            "1": print the plan, run nothing, record "planned"
#   MODEL_SETUP_LOGDIR    step logs (default $OP_DIR/.install/logs, mode 700)
#   MODEL_SETUP_GROUPS_FILE  per-group results, TSV name<TAB>status<TAB>seconds
#   OP_FRAME_ENGINE_EXECUTOR, OP_FRAME_ENGINE_EXECUTOR_FAMILIES  the executor settings: with rust the engines group is left out
#   MODEL_SETUP_ENGINES_REBUILD  "1": the engines group builds even a current engine
#   GPU_PROFILE           minimal|small|standard|library|full: the profile pass writes each config.pbtxt for it

[[ -n "${_MODEL_SETUP_SH_LOADED:-}" ]] && return 0
_MODEL_SETUP_SH_LOADED=1

# The library directory by expansion: no `dirname` process per sourced file (a bare name has no slash).
_MODEL_SETUP_SH_DIR="${BASH_SOURCE[0]}"
[[ "$_MODEL_SETUP_SH_DIR" == */* ]] && _MODEL_SETUP_SH_DIR="${_MODEL_SETUP_SH_DIR%/*}" || _MODEL_SETUP_SH_DIR=.

# Logging: reuse the caller's log_* if it has them (the installer defines
# its own self-contained set); otherwise load the repo's colors.sh.
if ! declare -F log_info > /dev/null 2>&1; then
    # shellcheck source=colors.sh
    source "$(cd "${_MODEL_SETUP_SH_DIR}" && pwd)/colors.sh"
fi

# -----------------------------------------------------------------------------
# Redaction (plan section 7): every step log goes through this filter.
# -----------------------------------------------------------------------------
model_setup_redact() {
    sed -u -E \
        -e 's/hf_[A-Za-z0-9]{10,}/hf_***REDACTED***/g' \
        -e 's#(/setup/)[A-Za-z0-9._~-]+#\1***REDACTED***#g' \
        -e 's/(Bearer)[[:space:]]+[^[:space:]"]+/\1 ***REDACTED***/g' \
        -e 's/(^|[^A-Za-z0-9_])([A-Z0-9_]*(_API_KEY|_TOKEN|_SECRET|_PASSWORD))=[^[:space:]]*/\1\2=***REDACTED***/g'
}

# -----------------------------------------------------------------------------
# Failure classification (section 4.2)
# -----------------------------------------------------------------------------
# The JSON line build_engines.py prints for an engine it failed to build.
ENGINE_FAILED_LINE='^\{"model": "[^"]*", "precision": "[^"]*", "status": "failed", "reason": "'
# A Python traceback with a frame in build_engines.py: the builder died on an exception it did not catch
# (a ModelOpt KeyError), which writes no failed-status line.
ENGINE_TRACEBACK_FRAME='^  File "[^"]*build_engines\.py", line [0-9]+'

# export/source_fetch.py: a file the read-only model store does not hold.
STORE_REFUSAL='the folder is read-only: nothing is downloaded elsewhere'

# classify_failure LOGFILE [EXIT_CODE]
# Prints one of: transient | permanent:<why> | unknown
classify_failure() {
    local logfile="$1" rc="${2:-}"
    # 137 = 128 + SIGKILL: nothing in the log says so (the process never got to write), and on an install it is
    # nearly always the kernel's out-of-memory killer. The same step climbs to the same size again: no retry.
    if [[ "$rc" == 137 ]]; then
        echo "permanent:out_of_memory"
        return 0
    fi
    [[ -f "$logfile" ]] || {
        echo "unknown"; return 0
    }

    # Permanent, checked first: no point retrying these.
    if grep -qE 'ModuleNotFoundError' "$logfile"; then
        echo "permanent:stale_image"
        return 0
    fi
    # export/install_weights.py: a model that is not published and was not supplied (not a fault of the install).
    if grep -q 'model unavailable' "$logfile"; then
        echo "permanent:not_supplied"
        return 0
    fi
    # a second attempt reads the same read-only folder
    if grep -qF "$STORE_REFUSAL" "$logfile"; then
        echo "permanent:store"
        return 0
    fi
    # 401/403 only in an HTTP/status context: a bare " 403 " (e.g.
    # "downloaded 403 files") is not an auth failure.
    if grep -qE 'GatedRepoError|HTTP[^0-9]{0,12}(401|403)([^0-9]|$)|[Ss]tatus( code)?[: =]+(401|403)([^0-9]|$)|(401|403) (Client Error|Unauthorized|Forbidden)' "$logfile"; then
        echo "permanent:gated"
        return 0
    fi
    if grep -qiE 'no space left' "$logfile"; then
        echo "permanent:disk"
        return 0
    fi
    # build_engines.py writes one JSON line per engine; a line with status failed is a build that refused
    # (a source that does not export, an identity proof that fails, a plan TensorRT cannot build): the
    # same inputs fail the same way, so no retry, and the hint names each model and its reason.
    if grep -qE "$ENGINE_FAILED_LINE" "$logfile"; then
        echo "permanent:engine_build"
        return 0
    fi
    # Transient: known GPU-init / network races that clear on retry.
    if grep -qE \
        'Connection reset|Read timed out|HTTP/1\.1" 5[0-9]{2}|Temporary failure in name resolution' \
        "$logfile"; then
        echo "transient"
        return 0
    fi
    if grep -qE "$ENGINE_TRACEBACK_FRAME" "$logfile" && grep -q '^Traceback (most recent call last):' "$logfile"; then
        echo "permanent:engine_build"
        return 0
    fi

    echo "unknown"
}

# engine_build_failures LOGFILE: "<model> <precision>: <first line of the reason>" for each engine whose
# build failed, joined with "; " (the reasons are JSON strings, their line breaks written \n).
engine_build_failures() {
    local line out=""
    while IFS= read -r line; do
        out+="${out:+; }${line}"
    done < <(
        sed -nE 's/^\{"model": "([^"]*)", "precision": "([^"]*)", "status": "failed", "reason": "(([^"\\]|\\.)*)".*/\1 \2: \3/p' "$1" \
            | sed -E 's/\\n.*//'
    )
    if [[ -z "$out" ]]; then
        # No failed-status line: the builder died on an exception; its last line names it.
        out="$(grep -E '^[A-Za-z_][A-Za-z0-9_.]*(Error|Exception|Exit|Interrupt)\b' "$1" | tail -n 1)"
    fi
    printf '%s\n' "$out"
}

# permanent_hint CLASS [LOGFILE]
permanent_hint() {
    case "$1" in
        permanent:engine_build)
            echo "the engine build failed for: $(engine_build_failures "${2:?permanent_hint engine_build needs the log}") (full reasons in ${2})"
            ;;
        permanent:stale_image)
            echo "image is stale or wrong; run 'openprocessor repair --images'"
            ;;
        permanent:not_supplied)
            echo "the plate detector is not published: put a one-class detector (.pt or ONNX export) at <model cache>/pytorch_models/plate_detector/plate_detector.pt (under the model store instead, when one is set), then run ./openprocessor models install --only plate_detector and turn the plate detector on under Models; plate finding stays off until then"
            ;;
        permanent:store)
            grep -F "$STORE_REFUSAL" "${2:?permanent_hint store needs the log}" | tail -n 1
            ;;
        permanent:gated)
            echo "token or license issue: accept the model's license and re-check the token"
            ;;
        permanent:out_of_memory)
            echo "the step was killed (exit 137), almost always because the machine ran out of memory; close other work or add memory or swap, then run the install again"
            ;;
        permanent:disk)
            echo "no space left on the install filesystem"
            ;;
        *)
            echo ""
            ;;
    esac
}

_model_setup_logdir() {
    local d="${MODEL_SETUP_LOGDIR:-${OP_DIR:?OP_DIR not set}/.install/logs}"
    (
        umask 077
        mkdir -p "$d"
    )
    chmod 700 "$d"
    printf '%s\n' "$d"
}

# -----------------------------------------------------------------------------
# Retry/backoff (section 4.2)
# -----------------------------------------------------------------------------
# retry_step NAME MAX_ATTEMPTS -- CMD...
# Runs CMD, retrying on a "transient" classification with 15s/45s backoff.
# An "unknown" failure gets exactly one retry. A "permanent" failure fails
# immediately with its hint. Returns 0 on success, the last exit code
# otherwise. The caller's errexit setting is left exactly as it was.
# The last attempt's output is written, redacted and mode 600, to
# <logdir>/<NAME>.log.
retry_step() {
    local t0="" rc=0
    # the installer records one timing row per model step (the CLI has no timings)
    ! declare -F op_now_us > /dev/null || op_now_us t0
    _ms_retry_attempts "$@" || rc=$?
    if [[ -n "$t0" ]]; then
        op_timing_row "$1" "$t0" "$( ((rc == 0)) && echo ok || echo failed)"
    fi
    return "$rc"
}

_ms_retry_attempts() {
    local name="$1" max="${2:-3}"
    shift 2
    [[ "${1:-}" == "--" ]] && shift

    local logdir logfile
    logdir="$(_model_setup_logdir)"
    logfile="${logdir}/${name}.log"

    local attempt=1 last_rc=1 cls sleep_s
    local backoffs=(15 45)

    while ((attempt <= max)); do
        # `if` keeps errexit out of play without touching the caller's
        # shell options; PIPESTATUS[0] is the step's own exit code.
        # fd 9 is the console: a long step's progress lines go there, past the step log.
        if (
            umask 077
            _MS_PROGRESS_FD=9
            "$@" 2>&1 | model_setup_redact > "$logfile"; exit "${PIPESTATUS[0]}"
        ) 9>&1; then
            log_success "step ${name}: ok (attempt ${attempt})"
            # build_engines.py fails the run only for an engine that must exist (a product model's, or one
            # the settings require); a person's model whose engine auto only prefers keeps its failed line
            # and runs on rust, so it is named here rather than left in the log.
            if grep -qE "$ENGINE_FAILED_LINE" "$logfile"; then
                log_warn "step ${name}: no TensorRT engine for: $(engine_build_failures "$logfile") (full reasons in ${logfile})"
            fi
            return 0
        else
            last_rc=$?
        fi

        cls="$(classify_failure "$logfile" "$last_rc")"

        if [[ "$cls" == permanent:* ]]; then
            log_error "step ${name}: permanent failure (${cls#permanent:}): $(permanent_hint "$cls" "$logfile")"
            return "$last_rc"
        fi
        if [[ "$cls" == "unknown" ]] && ((attempt >= 2)); then
            log_error "step ${name}: unknown failure, no more retries (log: ${logfile})"
            return "$last_rc"
        fi
        if ((attempt >= max)); then
            log_error "step ${name}: exhausted ${max} attempts (log: ${logfile})"
            return "$last_rc"
        fi

        sleep_s="${backoffs[$((attempt - 1))]:-45}"
        log_warn "step ${name}: ${cls} failure (attempt ${attempt}/${max}), retrying in ${sleep_s}s"
        sleep "$sleep_s"
        attempt=$((attempt + 1))
    done

    return "$last_rc"
}

# Groups: the tables live in model_groups.sh.
# shellcheck source=model_groups.sh
source "$(cd "${_MODEL_SETUP_SH_DIR}" && pwd)/model_groups.sh"

# One-shot export-image container (never needs a running API or engine): it carries the installer's
# Python helpers (export/install_weights.py, the preflight, the model-repo seed).
_ms_export() { dc run --rm --no-deps -T -w /app model-export "$@"; }

# _ms_install_weights MODEL...: download each model's publisher checkpoint and convert it into the verified
# weights pair at models/<name>/1/ (the sources are kept in the model cache's pytorch_models/).
_ms_install_weights() { _ms_export python /app/export/install_weights.py --models-dir /app/models "$@"; }

# _ms_engines_needed: the engines of every model the install has put in the repository (`op-frame-engine engines
# needed --all`, the one source of truth for models, shapes and batch sizes), one JSON request line each, on stdout.
# `--all` and not the start list: the start list is the library ingest set alone (model_start_list), and every other
# installed model needs its engines for its first use; the engine leaves out a model whose weights are not installed
# (the repository holds its config only).
# With its dependency: a fresh install reaches this first, and only `volumes-init` makes the folder the
# engine's volume mount reads.
_ms_engines_needed() { dc run --rm -T frame-engine engines needed --all --model-dir /models; }

# _ms_engines_build_from FILE: build the engines FILE lists (request lines of `engines needed`) on the engine's card;
# the builder writes each engine next to its model (plan 09 section 4.3). MODEL_SETUP_ENGINES_REBUILD=1 builds even
# a current engine; --prune removes what the new engines replace. A failing stage fails the step. Also called one
# model at a time by scripts/release/install_steps_check.sh.
_ms_engines_build_from() {
    local -a rebuild=()
    [[ "${MODEL_SETUP_ENGINES_REBUILD:-0}" == 1 ]] && rebuild=(--rebuild)
    dc run --rm --no-deps -T engine-build python /app/export/trt/build_engines.py \
        --needed - --models-dir /app/models --prune "${rebuild[@]}" < "$1"
}

# _ms_engines_keep FILE MODEL...: FILE's request lines that are MODEL's (a line begins `{"model": "NAME", `), in
# place. Returns 1 when none is left (every family of the models runs on the rust executor, or they have no TensorRT form).
_ms_engines_keep() {
    local file="$1" patterns kept rc=0 m
    shift
    patterns="$(mktemp)" || return 2
    kept="$(mktemp)" || return 2
    for m in "$@"; do printf '{"model": "%s", \n' "$m"; done > "$patterns"
    grep -F -f "$patterns" -- "$file" > "$kept" || rc=$?
    cat -- "$kept" > "$file"
    rm -f -- "$patterns" "$kept"
    return "$rc"
}

# _ms_engines_build_each FILE: FILE's engines built one model at a time, each with a progress line and a timing
# row. One model's lines stay together: --prune removes, in that model's folder, what its lines do not name.
# A failed model does not stop the next; exit 137 (out of memory) does.
_ms_engines_build_each() {
    local file="$1" line name part t0="" rc=0 one n=0
    local -a names=()
    local -A lines=()
    while IFS= read -r line; do
        [[ -n "$line" ]] || continue
        if ! [[ "$line" =~ \"model\":\ *\"([^\"]+)\" ]]; then
            log_error "not an engine request line: ${line}"
            return 1
        fi
        name="${BASH_REMATCH[1]}"
        [[ -n "${lines[$name]:-}" ]] || names+=("$name")
        lines[$name]+="${line}"$'\n'
    done < "$file"
    part="$(mktemp)" || return 1
    for name in ${names[@]+"${names[@]}"}; do
        n=$((n + 1))
        printf '[INFO] engine %d of %d: %s\n' "$n" "${#names[@]}" "$name" >&"${_MS_PROGRESS_FD:-1}"
        printf '%s' "${lines[$name]}" > "$part"
        ! declare -F op_now_us > /dev/null || op_now_us t0
        one=0
        _ms_engines_build_from "$part" || one=$?
        if [[ -n "$t0" ]]; then
            op_timing_row "engine ${name}" "$t0" "$( ((one == 0)) && echo ok || echo failed)"
        fi
        ((one == 0)) || rc=$one
        ((one != 137)) || break
    done
    rm -f -- "$part"
    return "$rc"
}

# _ms_engines_build [MODEL...]: the needed engines (see the helpers above), built: every installed model's, or only
# the named MODELs'. Nothing to build for the named models is not a failure.
_ms_engines_build() {
    local needed rc=0
    needed="$(mktemp)" || return 1
    _ms_engines_needed > "$needed" || rc=$?
    # A dry run prints the compose line instead of running it: show it, it is not an engine list.
    if [[ "${OP_DRY_RUN:-0}" == "1" ]]; then
        cat -- "$needed"
    elif ((rc == 0 && $# > 0)) && ! _ms_engines_keep "$needed" "$@"; then
        log_info "no TensorRT engine to build for: $*"
        rm -f -- "$needed"
        return 0
    fi
    if ((rc == 0)); then
        if [[ "${OP_DRY_RUN:-0}" == "1" ]]; then
            _ms_engines_build_from "$needed" || rc=$?
        else
            _ms_engines_build_each "$needed" || rc=$?
        fi
    fi
    rm -f -- "$needed"
    return "$rc"
}

# model_setup_run_group_engines GROUP: after a single group's install (`models install --only GROUP`), the engines of
# that group's models, when the install's executor builds engines (model_setup_engines_enabled). A full install
# builds them in its last group, `engines`, so only a single-group run needs this: without it the weights are
# installed and the executor refuses the model for want of an engine. Returns 0 when nothing is to be built.
model_setup_run_group_engines() {
    local group="$1" models rc=0
    models="$(model_setup_group_models "$group")"
    [[ -n "$models" ]] || return 0
    model_setup_engines_enabled || rc=$?
    ((rc == 1)) && return 0
    ((rc == 0)) || return 2
    if [[ "${OP_DRY_RUN:-0}" == "1" ]]; then
        # shellcheck disable=SC2086  # a list of model names
        _ms_dry_step "${group}_engines" _ms_engines_build $models
        return 0
    fi
    log_step "engines of model group: ${group}"
    # shellcheck disable=SC2086  # a list of model names
    _ms_retry3 "${group}_engines" _ms_engines_build $models
}

# model_setup_engines_check: every needed engine (the list of _ms_engines_needed) is current for this card and
# library (`engines check` exits 0 only then); prints each engine's status.
model_setup_engines_check() { dc run --rm --no-deps -T frame-engine engines check --all --model-dir /models; }

# _ms_run_group_steps GROUP RUNNER
# Calls RUNNER STEP_NAME CMD... once per step. The installer passes a
# retrying runner; dry-run passes one that only prints, so both paths walk
# exactly the same step list.
_ms_run_group_steps() {
    local group="$1" runner="$2" models
    case "$group" in
        preflight)
            "$runner" preflight_image _ms_export python -m export.preflight || return 1
            "$runner" preflight_seed dc run --rm --no-deps -T --entrypoint python model-export \
                /app/export/sync_model_seed.py /opt/openprocessor/model_repo_seed /app/models || return 1
            "$runner" preflight_profile _ms_export bash -c \
                'PROJECT_DIR=/app; source /app/scripts/lib/config.sh && generate_all_configs "$1" 0' \
                _ "${GPU_PROFILE:-standard}" || return 1
            ;;
        yolo | mobileclip | faces | ocr | plate_reader | plate_detector | pose | pe)
            models="$(model_setup_group_models "$group")"
            # shellcheck disable=SC2086  # a list of model names
            "$runner" "${group}_weights" _ms_install_weights $models || return 1
            ;;
        video)
            # The publishers' YOLO26 and SCRFD files (pinned by SHA-256) go to pytorch_models/, where the export reads them.
            "$runner" video_sources _ms_export python /app/export/install_weights.py --sources-only \
                --models-dir /app/models yolo26_small_trt scrfd_10g_bnkps || return 1
            # FP32 ONNX that the engine's nvinfer builds as FP16 (the engine's default precision), so no
            # calibration photos are needed; INT8 is `make export-video-models` in a checkout.
            "$runner" video_models _ms_export python /app/export/video_models.py \
                --models yolo26_small,scrfd_10g --precision fp16 || return 1
            ;;
        engines)
            "$runner" engines_build _ms_engines_build || return 1
            ;;
        *)
            log_error "unknown model group: ${group}"
            return 2
            ;;
    esac
}

_ms_record() {
    local group="$1" status="$2" secs="$3"
    local f="${MODEL_SETUP_GROUPS_FILE:-${OP_DIR:?OP_DIR not set}/.install/groups.tsv}"
    local tmp
    tmp="$(mktemp "${f}.XXXXXX")"
    if [[ -f "$f" ]]; then
        awk -F'\t' -v g="$group" '$1 != g' "$f" > "$tmp"
    fi
    printf '%s\t%s\t%s\n' "$group" "$status" "$secs" >> "$tmp"
    mv -f "$tmp" "$f"
}

# model_setup_group_status NAME -> recorded status or ""
model_setup_group_status() {
    local f="${MODEL_SETUP_GROUPS_FILE:-${OP_DIR:?OP_DIR not set}/.install/groups.tsv}"
    [[ -f "$f" ]] || return 0
    awk -F'\t' -v g="$1" '$1 == g { s = $2 } END { if (s != "") print s }' "$f"
}

# model_setup_installed MODEL: the model's weights are in the repository (a loadable pair is the
# engine's own rule; the install checks it with export/install_weights.py).
model_setup_installed() {
    local d="${OP_DIR:?OP_DIR not set}/models/$1/1"
    [[ -s "$d/model.safetensors" && -s "$d/model.json" ]]
}

_ms_dry_step() {
    local name="$1"
    shift
    echo "DRY: step ${name}:"
    "$@"
}

_ms_retry3() {
    local name="$1"
    shift
    retry_step "$name" 3 -- "$@"
}

# _ms_model_unsupplied GROUP: the group's last step log carries the "model unavailable" marker.
_ms_model_unsupplied() {
    local log
    for log in "$(_model_setup_logdir)/${1}"_*.log; do
        [[ -f "$log" ]] && grep -q 'model unavailable' "$log" && return 0
    done
    return 1
}

# model_setup_run_group NAME
# Returns 0 on success, 1 on failure, and 5 when the group's model is not published and was not supplied
# (recorded "unavailable"; not a failure of the install: the group is skipped and says so).
# Records the result.
model_setup_run_group() {
    local group="$1" started
    if [[ "${OP_DRY_RUN:-0}" == "1" ]]; then
        log_info "group ${group}: planned (dry-run, nothing executed)"
        _ms_run_group_steps "$group" _ms_dry_step
        _ms_record "$group" planned 0
        return 0
    fi
    started=$SECONDS
    log_step "model group: ${group}"
    if ! _ms_run_group_steps "$group" _ms_retry3; then
        if _ms_model_unsupplied "$group"; then
            log_warn "group ${group}: its model is not published and none was supplied; it is skipped and the install goes on. The plate detector goes at <model cache>/pytorch_models/plate_detector/plate_detector.pt (under the model store instead, when one is set), then run ./openprocessor models install --only ${group}"
            _ms_record "$group" unavailable $((SECONDS - started))
            return 5
        fi
        _ms_record "$group" failed $((SECONDS - started))
        return 1
    fi
    _ms_record "$group" ok $((SECONDS - started))
    return 0
}

# model_setup_run_groups "TIERS" [ONLY_GROUP]
# Runs every group for the tiers (or just ONLY_GROUP). A failed group does
# not stop later independent groups. Prints the failed groups on stdout's
# last line as "failed_groups=a,b" and returns the number that failed. A group whose model is not published
# and was not supplied is not a failure: it is listed in MODEL_SETUP_UNAVAILABLE_GROUPS (space separated)
# for the caller to report.
model_setup_run_groups() {
    local tiers="$1" only="${2:-}" g rc failed=()
    local groups=()
    MODEL_SETUP_UNAVAILABLE_GROUPS=""
    if [[ -n "$only" ]]; then
        groups=("$only")
        if [[ "$only" == faces ]] && ! model_setup_faces_enabled; then
            log_error "the faces group is off (OP_FACES_ENABLED=false in .env)"
            echo "failed_groups=faces"
            return 1
        fi
    else
        mapfile -t groups < <(model_setup_groups_for_tiers "$tiers")
        # mapfile hides the substitution's status; a malformed switch must stop the run.
        model_setup_faces_enabled || (($? == 1)) || return 2
    fi
    for g in "${groups[@]}"; do
        if model_setup_run_group "$g"; then
            if [[ -n "$only" ]] && ! model_setup_run_group_engines "$g"; then
                failed+=("${g}_engines")
            fi
            continue
        else
            rc=$?
        fi
        if ((rc == 5)); then
            MODEL_SETUP_UNAVAILABLE_GROUPS+="${MODEL_SETUP_UNAVAILABLE_GROUPS:+ }${g}"
        else
            failed+=("$g")
        fi
        # A failed preflight means the image is unusable: nothing after it
        # can succeed, so stop here instead of burning retries.
        if [[ "$g" == "preflight" ]]; then
            break
        fi
    done

    local IFS=,
    echo "failed_groups=${failed[*]}"
    return "${#failed[@]}"
}

# model_setup_places [--force]
# The GeoNames place names (CC BY 4.0, see ATTRIBUTION.md) the library's place job matches photo
# positions against: fetched and loaded by one command in the API image, which needs the database
# and the network. A data set that is already loaded is left alone unless --force. Exit 1 means
# "places: not loaded" (no network, or files that are not GeoNames).
model_setup_places() {
    dc_py_run "$OP_DIR" -- python -m scripts.library.install_places "$@" < /dev/null
}

# model_setup_sample_coco [--full]
# Public COCO sample (plan section 6.3), fetched inside the export image.
model_setup_sample_coco() {
    local manifest=scripts/datasets/manifests/coco_va_200.json n=200
    if [[ "${1:-}" == "--full" ]]; then
        manifest=scripts/datasets/manifests/coco_va_800.json
        n=800
    fi
    _ms_export python -m scripts.datasets.fetch_coco_subset \
        --out /app/data/samples/coco_va_readme --n "$n" \
        --manifest "$manifest" --cache-dir /app/data/.cache/datasets
}
