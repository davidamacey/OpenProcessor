#!/bin/bash
# =============================================================================
# model_setup.sh - the model install groups: verified weights into the model repository
# =============================================================================
# Shared by setup-openprocessor.sh and the `openprocessor models` CLI. One implementation, per the
# installer plan (the installer design section 4).
#
# The frame engine serves every model itself from <name>/<version>/model.safetensors plus model.json,
# so a group fetches those two files per model from the published asset set and checks them
# (export/install_weights.py, run in the export image); nothing is built at install, so there is no
# GPU step and no engine to wait for. The engine loads its preload list when it starts, so the groups
# run before it does and a restart picks up new weights.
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
#   GPU_PROFILE           minimal|small|standard|full: the profile pass writes each config.pbtxt for it

[[ -n "${_MODEL_SETUP_SH_LOADED:-}" ]] && return 0
_MODEL_SETUP_SH_LOADED=1

# Logging: reuse the caller's log_* if it has them (the installer defines
# its own self-contained set); otherwise load the repo's colors.sh.
if ! declare -F log_info > /dev/null 2>&1; then
    # shellcheck source=colors.sh
    source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/colors.sh"
fi

# -----------------------------------------------------------------------------
# Redaction (plan section 7): every step log goes through this filter.
# -----------------------------------------------------------------------------
model_setup_redact() {
    sed -u -E \
        -e 's/hf_[A-Za-z0-9]{10,}/hf_***REDACTED***/g' \
        -e 's/(Bearer)[[:space:]]+[^[:space:]"]+/\1 ***REDACTED***/g' \
        -e 's/(^|[^A-Za-z0-9_])([A-Z0-9_]*(_API_KEY|_TOKEN|_SECRET|_PASSWORD))=[^[:space:]]*/\1\2=***REDACTED***/g'
}

# -----------------------------------------------------------------------------
# Failure classification (section 4.2)
# -----------------------------------------------------------------------------
# classify_failure LOGFILE
# Prints one of: transient | permanent:<why> | unknown
classify_failure() {
    local logfile="$1"
    [[ -f "$logfile" ]] || {
        echo "unknown"; return 0
    }

    # Permanent, checked first: no point retrying these.
    if grep -qE 'ModuleNotFoundError' "$logfile"; then
        echo "permanent:stale_image"
        return 0
    fi
    # export/export_identity_text_detector.py: no asset set to install from (not a fault of the install).
    if grep -q 'ONNX assets unavailable' "$logfile"; then
        echo "permanent:assets_unavailable"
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
    # Transient: known GPU-init / network races that clear on retry.
    if grep -qE \
        'Connection reset|Read timed out|HTTP/1\.1" 5[0-9]{2}|Temporary failure in name resolution' \
        "$logfile"; then
        echo "transient"
        return 0
    fi

    echo "unknown"
}

# permanent_hint CLASS
permanent_hint() {
    case "$1" in
        permanent:stale_image)
            echo "image is stale or wrong; run 'openprocessor repair --images'"
            ;;
        permanent:assets_unavailable)
            echo "no asset set to install the weights from; set OP_ONNX_ASSET_SOURCE in .env to a folder, a file:// URL or an https:// URL of one (scripts/release/publish_onnx_assets.py builds it)"
            ;;
        permanent:gated)
            echo "token or license issue: accept the model's license and re-check the token"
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
        if (
            umask 077
            "$@" 2>&1 | model_setup_redact > "$logfile"; exit "${PIPESTATUS[0]}"
        ); then
            log_success "step ${name}: ok (attempt ${attempt})"
            return 0
        else
            last_rc=$?
        fi

        cls="$(classify_failure "$logfile")"

        if [[ "$cls" == permanent:* ]]; then
            log_error "step ${name}: permanent failure (${cls#permanent:}): $(permanent_hint "$cls")"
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
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/model_groups.sh"

# One-shot export-image container (never needs a running API or engine): it carries the installer's
# Python helpers (export/install_weights.py, the preflight, the model-repo seed).
_ms_export() { dc run --rm --no-deps -T -w /app ${_MS_ENV[@]+"${_MS_ENV[@]}"} model-export "$@"; }

# _ms_onnx_source_env: the OP_ONNX_ASSET_SOURCE=... the export container must be given, or nothing. The order
# of export/onnx_assets.py: a value the user set (this shell, else .env, which compose's env_file hands over
# on its own), then the release bundle's onnx_assets/ folder as the container sees it (/app/onnx_assets), then
# nothing: the install falls back to the release URL.
_ms_onnx_source_env() {
    local in_env
    if [[ -n "${OP_ONNX_ASSET_SOURCE:-}" ]]; then
        printf 'OP_ONNX_ASSET_SOURCE=%s' "$OP_ONNX_ASSET_SOURCE"
        return 0
    fi
    in_env="$(awk '{ i = index($0, "=") } i > 1 && substr($0, 1, i - 1) == "OP_ONNX_ASSET_SOURCE" { v = substr($0, i + 1) } END { print v }' "${OP_DIR:?OP_DIR not set}/.env" 2> /dev/null || true)"
    [[ -n "$in_env" ]] && return 0
    [[ -f "${OP_DIR}/onnx_assets/manifest.json" ]] && printf 'OP_ONNX_ASSET_SOURCE=/app/onnx_assets'
    return 0
}

# _ms_env: what the one-shot containers must see (`dc run` does not inherit this shell's environment).
_ms_env() {
    local onnx_src
    _MS_ENV=()
    onnx_src="$(_ms_onnx_source_env)"
    [[ -n "$onnx_src" ]] && _MS_ENV+=(-e "$onnx_src")
    return 0
}
_MS_ENV=()

# _ms_install_weights MODEL...: the verified weights pair of each model into models/<name>/1/.
_ms_install_weights() { _ms_export python /app/export/install_weights.py --models-dir /app/models "$@"; }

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
        yolo | mobileclip | faces | ocr | identity_text | identity_text_detector | pe)
            models="$(model_setup_group_models "$group")"
            # shellcheck disable=SC2086  # a list of model names
            "$runner" "${group}_weights" _ms_install_weights $models || return 1
            ;;
        video)
            # FP32 ONNX that the engine's nvinfer builds as FP16 (the engine's default precision), so no
            # calibration photos are needed; INT8 is `make export-video-models` in a checkout.
            "$runner" video_models _ms_export python /app/export/video_models.py \
                --models yolo26_small,scrfd_10g --precision fp16 || return 1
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
    chmod 600 "$tmp"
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

# _ms_assets_unavailable GROUP: the group's last step log carries the "no asset set" marker.
_ms_assets_unavailable() {
    local log
    for log in "$(_model_setup_logdir)/${1}"_*.log; do
        [[ -f "$log" ]] && grep -q 'ONNX assets unavailable' "$log" && return 0
    done
    return 1
}

# model_setup_run_group NAME
# Returns 0 on success, 1 on failure, and 5 when the asset set does not carry the group's weights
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
    _ms_env
    started=$SECONDS
    log_step "model group: ${group}"
    if ! _ms_run_group_steps "$group" _ms_retry3; then
        if _ms_assets_unavailable "$group"; then
            log_warn "group ${group}: the asset set has no verified weights for it yet; it is skipped and the install goes on. Set OP_ONNX_ASSET_SOURCE in .env, then run ./openprocessor models install --only ${group}"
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
# last line as "failed_groups=a,b" and returns the number that failed. A group the asset set has no
# weights for is not a failure: it is listed in MODEL_SETUP_UNAVAILABLE_GROUPS (space separated) for the
# caller to report.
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
    dc run --rm --no-deps -T -w /app api-py python -m scripts.library.install_places "$@" < /dev/null
}

# model_setup_sample_coco [--full]
# Public COCO sample (plan section 6.3), fetched inside the export image.
model_setup_sample_coco() {
    _ms_env
    local manifest=scripts/datasets/manifests/coco_va_200.json n=200
    if [[ "${1:-}" == "--full" ]]; then
        manifest=scripts/datasets/manifests/coco_va_800.json
        n=800
    fi
    _ms_export python -m scripts.datasets.fetch_coco_subset \
        --out /app/data/samples/coco_va_readme --n "$n" \
        --manifest "$manifest" --cache-dir /app/data/.cache/datasets
}
