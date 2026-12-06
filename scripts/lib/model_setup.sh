#!/bin/bash
# =============================================================================
# model_setup.sh - model export/load groups, retry classifier, skip logic
# =============================================================================
# Shared by setup-openprocessor.sh and the `openprocessor models` CLI. One
# implementation, per the installer plan
# (the installer design section 4).
#
# Every compose invocation here goes through the caller's dc() wrapper;
# this file never calls `docker compose` directly
# (tests/installer/test_static.py enforces this).
#
# Caller contract (all read at call time, never at source time):
#   dc()                  compose wrapper (always passes -p and --env-file)
#   OP_DIR                install dir (holds models/, pytorch_models/, .install/)
#   OP_DRY_RUN            "1": print the plan, run nothing, record "planned"
#   TRITON_HTTP_PORT      host port Triton's HTTP endpoint is published on
#   OP_HEALTH_HOST        host to reach published ports on (default 127.0.0.1)
#   MODEL_SETUP_LOGDIR    step logs (default $OP_DIR/.install/logs, mode 700)
#   MODEL_SETUP_GROUPS_FILE  per-group results, TSV name<TAB>status<TAB>seconds
#   GPU_PROFILE           minimal|small|standard|full (preflight's config pass); minimal and small build
#                         engines with the small target (scripts/lib/trt_settings.sh)
#   OP_TRT_BUILD_TARGET / OP_TRT_WORKSPACE_GB   optional overrides of the build target / workspace
#   PE_CROP_SIZE                                crop encoder input, 224 (default) or 336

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
    # TensorRT reports an exhausted card as "CUDA initialization failure with
    # error: 2" (cudaErrorMemoryAllocation), not as "out of memory". Retrying
    # does not help: the memory is held by Triton's loaded engines (#111).
    if grep -qiE 'out of memory|CUDA initialization failure with error: 2([^0-9]|$)|cudaErrorMemoryAllocation' "$logfile"; then
        echo "permanent:oom"
        return 0
    fi

    # Transient: known GPU-init / network races that clear on retry.
    if grep -qE \
        'CUDA initialization failure|error 100|factory function returned nullptr|CUDA error: an illegal memory access|cudaErrorDevicesUnavailable|Connection reset|Read timed out|HTTP/1\.1" 5[0-9]{2}' \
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
            echo "no ONNX asset set to install from; set OP_ONNX_ASSET_SOURCE in .env to a folder, a file:// URL or an https:// URL of one (scripts/release/publish_onnx_assets.py builds it)"
            ;;
        permanent:gated)
            echo "token or license issue: accept the model's license and re-check the token"
            ;;
        permanent:disk)
            echo "no space left on the install filesystem"
            ;;
        permanent:oom)
            echo "out of GPU memory (the build card also holds loaded Triton engines); free the card, move Triton with --gpu-plan triton=N, or rebuild with './openprocessor models repair --build-target small' (2 GB workspace, half the max batch)"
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
        if declare -F wait_for_gpu_memory > /dev/null 2>&1; then
            wait_for_gpu_memory || true
        fi
        sleep "$sleep_s"
        attempt=$((attempt + 1))
    done

    return "$last_rc"
}

# -----------------------------------------------------------------------------
# Triton load + READY wait (section 4.2)
# -----------------------------------------------------------------------------
# shellcheck source=scripts/lib/triton_load.sh
source "${BASH_SOURCE[0]%/*}/triton_load.sh"

_ms_triton_url() {
    printf 'http://%s:%s' "${OP_HEALTH_HOST:-127.0.0.1}" "${TRITON_HTTP_PORT:-4600}"
}

# triton_model_ready NAME
triton_model_ready() {
    curl -fsS --max-time 5 "$(_ms_triton_url)/v2/models/${1}/ready" > /dev/null 2>&1
}

# triton_load_and_wait NAME [TIMEOUT_S] [strict]
# strict: a load request Triton answers with an error fails at once (return 1: the model
# cannot be loaded) instead of waiting for a READY that will not come, and a Triton that
# cannot be reached fails with return 2 (not the model's fault; the caller must not
# conclude "invalid"). A request that merely outlasts curl's timeout is a load still
# running: it is waited for like in the default mode.
triton_load_and_wait() {
    local name="$1" timeout="${2:-120}" strict="${3:-}" waited=0 code rc=0
    triton_unload_if_ready "$(_ms_triton_url)" "$name" || {
        rc=$?
        log_warn "${name} is loaded and did not unload cleanly (rc ${rc}); not loading it again"
        [[ "$strict" == strict ]] && return "$rc"
        return 1
    }
    code="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 60 -X POST \
        "$(_ms_triton_url)/v2/repository/models/${name}/load" 2> /dev/null)" || rc=$?
    if ((rc != 0 || code >= 400)); then
        if [[ "$strict" == strict ]]; then
            ((rc == 0)) && return 1
            ((rc == 28)) || return 2
        fi
        log_warn "load request for ${name} was rejected; waiting for READY anyway"
    fi
    while ((waited < timeout)); do
        if triton_model_ready "$name"; then
            return 0
        fi
        sleep 2
        waited=$((waited + 2))
    done
    return 1
}

# -----------------------------------------------------------------------------
# Skip logic (section 4.2, "Idempotent skip")
# -----------------------------------------------------------------------------
# group_should_skip OUTPUTS TRITON_MODELS
# OUTPUTS: space-separated file paths. TRITON_MODELS: space-separated model
# names ("" for none). Returns 0 (skip) only if every output exists and every
# model reports READY (Triton loaded it: this GPU, this TensorRT, this config).
# What the engines were built from is the build stamp's business
# (model_setup_stamp_stale), not the Triton image's: every release has a new
# image digest and none of that is a reason to rebuild an unchanged engine.
group_should_skip() {
    local outputs="$1" models="$2" f m
    local -a out_list model_list
    read -ra out_list <<< "$outputs"
    read -ra model_list <<< "$models"

    for f in ${out_list[@]+"${out_list[@]}"}; do
        [[ -e "$f" ]] || return 1
    done
    for m in ${model_list[@]+"${model_list[@]}"}; do
        triton_model_ready "$m" || return 1
    done
    return 0
}

# _ms_load_present_engines GROUP OUTPUTS MODELS: asks Triton to load the models of a group
# whose output files all exist but are not READY. Triton loads models only at its own start
# (explicit model control), so engines placed on disk after it started, or copied in from
# another install, are READY only after this; whether Triton can load them (this GPU, this
# TensorRT, this config) is the proof they are valid. A load Triton refuses is logged and
# left to the rebuild. Returns 1 when Triton cannot be reached: that says nothing about the
# engines, so the caller stops instead of rebuilding them.
_ms_load_present_engines() {
    local group="$1" outputs="$2" models="$3" f m rc
    local -a out_list
    read -ra out_list <<< "$outputs"
    for f in ${out_list[@]+"${out_list[@]}"}; do
        [[ -s "$f" ]] || return 0
    done
    for m in $models; do
        triton_model_ready "$m" && continue
        rc=0
        triton_load_and_wait "$m" 60 strict || rc=$?
        case "$rc" in
            0) log_info "group ${group}: loaded the existing ${m}" ;;
            2)
                log_error "group ${group}: Triton is not reachable at $(_ms_triton_url); the existing ${m} was not judged (start it: ./openprocessor logs triton-server)"
                return 1
                ;;
            *) log_info "group ${group}: Triton could not load the existing ${m} (built for another GPU or TensorRT, or damaged); it will be rebuilt" ;;
        esac
    done
}

# Groups (section 4.2 table): the tables live in model_groups.sh.
# shellcheck source=trt_settings.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/trt_settings.sh"
# shellcheck source=model_groups.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/model_groups.sh"
# shellcheck source=model_stamps.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/model_stamps.sh"

# One-shot export-image container (never needs a running API). The export image holds TensorRT,
# Polygraphy, ModelOpt and the model-repo seed; every engine is built, and its TensorRT version
# read, here and never in triton-server, which only serves engines. The API image has none of them.
_ms_export() { dc run --rm --no-deps -T -w /app "${_MS_TRT_ENV[@]}" model-export "$@"; }

# _ms_onnx_source_env: the OP_ONNX_ASSET_SOURCE=... the export container must be given, or nothing. The order
# of export/onnx_assets.py: a value the user set (this shell, else .env, which compose's env_file hands over
# on its own), then the release bundle's onnx_assets/ folder as the container sees it (/app/onnx_assets), then
# nothing: the export falls back to the release URL.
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

# _ms_trt_env: the build target, workspace and crop encoder size the one-shot export containers must see.
# `dc run` does not inherit this shell's environment, so they are passed with -e; the
# target is always explicit (GPU_PROFILE=minimal or small resolves to small here, once).
_ms_trt_env() {
    local target onnx_src
    target="$(trt_target)" || return 1
    _MS_TRT_ENV=(-e "OP_TRT_BUILD_TARGET=${target}")
    onnx_src="$(_ms_onnx_source_env)"
    [[ -n "$onnx_src" ]] && _MS_TRT_ENV+=(-e "$onnx_src")
    [[ -n "${OP_TRT_WORKSPACE_GB:-}" ]] && _MS_TRT_ENV+=(-e "OP_TRT_WORKSPACE_GB=${OP_TRT_WORKSPACE_GB}")
    [[ -n "${PE_CROP_SIZE:-}" ]] && _MS_TRT_ENV+=(-e "PE_CROP_SIZE=${PE_CROP_SIZE}")
    return 0
}
_MS_TRT_ENV=()

# Same as PE_NORMALIZE in export/build_pe_trt.sh (a test keeps them equal).
_MS_PE_NORMALIZE="--mean 0.5 0.5 0.5 --std 0.5 0.5 0.5"

# _ms_pe_uint8_prepare MODEL: uint8 input prefix after the FP16 bake (which keeps the I/O
# float32), then fail unless the input datatype is the one config.pbtxt declares.
_ms_pe_uint8_prepare() {
    local model="$1"
    # shellcheck disable=SC2086
    _ms_export python /app/export/uint8_input.py "/app/models/${model}.build.onnx" \
        "/app/models/${model}.build.u8.onnx" $_MS_PE_NORMALIZE \
        && _ms_export python /app/export/check_input_dtype.py \
            "/app/models/${model}.build.u8.onnx" "/app/models/${model}/config.pbtxt" \
        || {
            log_error "${model}: the engine input would not match config.pbtxt; Triton would refuse to load it"; return 1
        }
}

# _ms_config_input_dtype MODEL: the input datatype (UINT8, FP32, ...) the shipped
# config.pbtxt declares, empty when there is no config.
_ms_config_input_dtype() {
    local cfg="${OP_DIR:?OP_DIR not set}/models/$1/config.pbtxt"
    [[ -f "$cfg" ]] || return 0
    awk '/^input[[:space:]]*[\[{]/ {in_in=1} in_in && /data_type:/ {sub(/.*TYPE_/, ""); print $1; exit}' "$cfg"
}

# _ms_pe_build_plan MODEL ONNX: builds MODEL's plan from ONNX (a file name under /app/models) in the export
# image, with the profile and workspace _ms_pe_flags stamps. A PE plan is built on the card Triton serves
# from, so the one-shot runs with API_GPU_ID set to that card (_ms_build_gpu_id): the model-export service
# reserves ${API_GPU_ID}, and a shell variable overrides .env in Compose interpolation.
_ms_pe_build_plan() {
    local model="$1" onnx="$2" size gpu max shape
    size="$(_ms_pe_size "$model")" || return 1
    max="$(trt_max_batch "$model")" || return 1
    gpu="$(_ms_build_gpu_id "$model")"
    shape="x3x${size}x${size}"
    API_GPU_ID="$gpu" _ms_export python /app/export/build_pe_engine.py \
        --onnx "/app/models/${onnx}" \
        --plan "/app/models/${model}/1/model.plan" \
        --min-shapes "images:1${shape}" \
        --opt-shapes "images:8${shape}" \
        --max-shapes "images:${max}${shape}" \
        --workspace-gb "$(trt_workspace_gb "$model")"
}

# _ms_warn_if_degraded GROUP: prints a warning per fallback-precision model of
# the group; returns 0 when the group is degraded, 1 when it is clean.
_ms_warn_if_degraded() {
    local group="$1" model precision reason degraded=1 m
    local -a group_models
    read -ra group_models <<< "$(model_setup_group_models "$group")"
    while IFS=$'\t' read -r model precision reason; do
        [[ -n "$model" ]] || continue
        for m in "${group_models[@]}"; do
            [[ "$m" == "$model" ]] || continue
            degraded=0
            log_warn "model ${model}: shipped as FP32, NOT the FP16 default (${precision}). Reason: ${reason}"
            log_warn "  Consequence: a roughly twice-as-large engine, about twice the GPU memory and lower throughput than FP16."
            log_warn "  Group '${group}' is recorded as 'degraded'. Fix the cause, then run: ./openprocessor models install --only ${group}"
        done
    done < <(model_setup_precision_report)
    return "$degraded"
}

# _ms_pe_build_engine MODEL: FP16-baked ONNX first, FP32 retry (the same
# fallback export/build_pe_trt.sh has), entirely inside the containers. The
# FP32 retry is kept (an FP32 engine beats none) but is recorded in the
# precision ledger with the FP16 failure reason, never as a clean build.
_ms_pe_build_engine() {
    local model="$1" attempt_log raw reason onnx_rel="pytorch_models/${1}.onnx" build="${1}.build"
    if [[ "${OP_DRY_RUN:-0}" == "1" ]]; then
        _ms_export python /app/export/trt_utils.py "/app/${onnx_rel}" "/app/models/${build}.onnx"
        _ms_pe_uint8_prepare "$model"
        _ms_pe_build_plan "$model" "${build}.u8.onnx"
        return 0
    fi
    attempt_log="$(_model_setup_logdir)/${model%_encoder}_trt.fp16_attempt.log"
    raw="$(mktemp "${attempt_log}.XXXXXX")"
    _ms_export mkdir -p "/app/models/${model}/1"
    if { _ms_export python /app/export/trt_utils.py "/app/${onnx_rel}" "/app/models/${build}.onnx" \
        && _ms_pe_uint8_prepare "$model" \
        && _ms_pe_build_plan "$model" "${build}.u8.onnx"; } > "$raw" 2>&1; then
        (
            umask 077
            model_setup_redact < "$raw" > "$attempt_log"
        )
        rm -f "$raw"
        cat "$attempt_log"
        _ms_export rm -f "/app/models/${build}.onnx" "/app/models/${build}.u8.onnx"
        _ms_record_precision "$model" fp16 "" "$onnx_rel" "$(_ms_pe_flags "$model")"
        return 0
    fi
    (
        umask 077
        model_setup_redact < "$raw" > "$attempt_log"
    )
    rm -f "$raw"
    cat "$attempt_log"
    reason="$(grep -m1 -E 'bake_fp16_onnx failed|\[E\]|Error' "$attempt_log" | cut -c1-300)"
    reason="${reason:-FP16 build failed, see ${attempt_log}}"
    echo "FP16 engine build failed (${reason}); retrying from the FP32 ONNX"
    _ms_export cp "/app/${onnx_rel}" "/app/models/${build}.onnx"
    if _ms_pe_uint8_prepare "$model" && _ms_pe_build_plan "$model" "${build}.u8.onnx"; then
        _ms_export rm -f "/app/models/${build}.onnx" "/app/models/${build}.u8.onnx"
        _ms_record_precision "$model" fp32_fallback "FP16 build failed: ${reason}" "$onnx_rel" "$(_ms_pe_flags "$model")"
        return 0
    fi
    return 1
}

# _ms_run_group_steps GROUP RUNNER
# Calls RUNNER STEP_NAME CMD... once per step. The installer passes a
# retrying runner; dry-run passes one that only prints, so both paths walk
# exactly the same step list.
_ms_run_group_steps() {
    local group="$1" runner="$2"
    case "$group" in
        preflight)
            "$runner" preflight_image _ms_export python -m export.preflight || return 1
            "$runner" preflight_seed dc run --rm --no-deps -T --entrypoint python model-export \
                /app/export/sync_model_seed.py /opt/openprocessor/model_repo_seed /app/models || return 1
            "$runner" preflight_profile _ms_export bash -c \
                'PROJECT_DIR=/app; source /app/scripts/lib/config.sh && generate_all_configs "$1" 0' \
                _ "${GPU_PROFILE:-standard}" || return 1
            ;;
        base)
            "$runner" base_weights _ms_export bash -c 'source scripts/lib/download.sh && download_essential_models' || return 1
            ;;
        yolo)
            "$runner" yolo_export _ms_export python /app/export/ultralytics_export.py --models small \
                --formats trt || return 1
            "$runner" yolo_stamp _ms_record_group_stamps yolo || return 1
            ;;
        mobileclip)
            "$runner" mobileclip_weights _ms_export bash -c 'source scripts/lib/download.sh && download_model mobileclip_s2.pt' || return 1
            "$runner" mobileclip_image _ms_export python /app/export/export_mobileclip_image_encoder.py || return 1
            "$runner" mobileclip_text _ms_export python /app/export/export_mobileclip_text_encoder.py || return 1
            "$runner" mobileclip_stamp _ms_record_group_stamps mobileclip || return 1
            ;;
        faces)
            "$runner" faces_download _ms_export python /app/export/download_face_models.py || return 1
            "$runner" faces_arcface _ms_export python /app/export/export_face_recognition.py || return 1
            "$runner" faces_scrfd _ms_export python /app/export/export_scrfd.py || return 1
            "$runner" faces_arcface_uint8 _ms_export python /app/export/export_face_recognition.py --uint8 || return 1
            "$runner" faces_scrfd_uint8 _ms_export python /app/export/export_scrfd.py --uint8 || return 1
            "$runner" faces_stamp _ms_record_group_stamps faces || return 1
            ;;
        ocr)
            "$runner" ocr_download _ms_export python /app/export/download_paddleocr.py || return 1
            "$runner" ocr_det _ms_export python /app/export/export_paddleocr_det.py || return 1
            "$runner" ocr_rec _ms_export python /app/export/export_paddleocr_rec.py || return 1
            "$runner" ocr_stamp _ms_record_group_stamps ocr || return 1
            ;;
        identity_text)
            "$runner" identity_text_reader _ms_export python /app/export/export_identity_text_reader.py || return 1
            "$runner" identity_text_stamp _ms_record_group_stamps identity_text || return 1
            ;;
        identity_text_detector)
            "$runner" identity_text_detector_export _ms_export python /app/export/export_identity_text_detector.py || return 1
            "$runner" identity_text_detector_stamp _ms_record_group_stamps identity_text_detector || return 1
            ;;
        video)
            # FP32 ONNX that the engine's nvinfer builds as FP16 (the engine's default precision), so no
            # calibration photos are needed; INT8 is `make export-video-models` in a checkout.
            "$runner" video_models _ms_export python /app/export/video_models.py \
                --models yolo26_small,scrfd_10g --precision fp16 || return 1
            ;;
        pe)
            # Refuse a bad PE_CROP_SIZE now, not after the frame engine's build.
            _ms_pe_size pe_crop_encoder > /dev/null || return 1
            "$runner" pe_weights _ms_export python /app/export/download_pe_weights.py || return 1
            "$runner" pe_image_onnx _ms_export python /app/export/export_pe_image_encoder.py || return 1
            "$runner" pe_image_trt _ms_pe_build_engine pe_image_encoder || return 1
            "$runner" pe_crop_onnx _ms_export python /app/export/export_pe_image_encoder.py --crop || return 1
            "$runner" pe_crop_trt _ms_pe_build_engine pe_crop_encoder || return 1
            "$runner" pe_text _ms_export python /app/export/export_pe_text_encoder.py \
                --install-triton --models-dir /app/models || return 1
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

# _ms_keep_old_engines GROUP REFRESH SECS: what a failed rebuild of a group means when its engines were
# already there (REFRESH=1, the rebuild was a stamp refresh). Returns 0 when Triton still serves every
# model of the group: the old build stays in use, the group is recorded as "stale" and each stale
# engine is named with the command that rebuilds it. Returns 1 otherwise, and the failure stands.
_ms_keep_old_engines() {
    local group="$1" refresh="$2" secs="$3" m model onnx_rel why
    ((refresh == 1)) || return 1
    for m in $(model_setup_group_models "$group"); do
        triton_model_ready "$m" || return 1
    done
    while IFS=$'\t' read -r model onnx_rel _; do
        why="$(model_setup_stamp_stale "$model" "$onnx_rel")" || continue
        log_warn "stale: ${model} (${why}); it keeps serving its old build"
    done < <(model_setup_group_engines "$group")
    log_warn "group ${group}: the rebuild failed; rebuild it with: ./openprocessor models repair --only ${group}"
    _ms_record "$group" stale "$secs"
}

# _ms_assets_unavailable GROUP: the group's last step log carries the "no ONNX asset set" marker.
_ms_assets_unavailable() {
    local log
    for log in "$(_model_setup_logdir)/${1}"_*.log; do
        [[ -f "$log" ]] && grep -q 'ONNX assets unavailable' "$log" && return 0
    done
    return 1
}

# model_setup_run_group NAME
# Returns 0 on success or skip, 1 on failure, 3 when a rebuilt engine did not load, 4 when the
# rebuild of an existing engine failed but the old build keeps serving (_ms_keep_old_engines), and 5 when
# the group has no ONNX asset set to install from (recorded "unavailable"; not a failure).
# Records the result.
model_setup_run_group() {
    local group="$1" started models m outputs refresh=0
    models="$(model_setup_group_models "$group")"
    outputs="$(model_setup_group_outputs "$group")"

    if [[ "${OP_DRY_RUN:-0}" == "1" ]]; then
        log_info "group ${group}: planned (dry-run, nothing executed)"
        _ms_run_group_steps "$group" _ms_dry_step
        for m in $models; do
            echo "DRY: POST $(_ms_triton_url)/v2/repository/models/${m}/load"
        done
        _ms_record "$group" planned 0
        return 0
    fi

    # A degraded group (fallback precision) is never "up to date": re-running
    # retries the preferred precision.
    if [[ -n "$outputs" ]] && [[ "$(model_setup_group_status "$group")" != degraded ]]; then
        # An explicit statement, not part of the skip test: loading engines into Triton is a
        # side effect (up to 60 s a model) and its failure must stop the group, not be
        # swallowed by the condition.
        if ! _ms_load_present_engines "$group" "$outputs" "$models"; then
            _ms_record "$group" failed 0
            return 1
        fi
        if ! _ms_group_stamp_stale "$group" \
            && group_should_skip "$outputs" "$models"; then
            log_info "group ${group}: up to date, skipped"
            _ms_record "$group" skipped 0
            return 0
        fi
        refresh=1
    fi

    _ms_trt_env || return 1
    started=$SECONDS
    log_step "model group: ${group}"
    if ! _ms_run_group_steps "$group" _ms_retry3; then
        if _ms_assets_unavailable "$group"; then
            log_warn "group ${group}: no ONNX asset set to install from; it is skipped and the install goes on. Set OP_ONNX_ASSET_SOURCE in .env, then run ./openprocessor models install --only ${group}"
            _ms_record "$group" unavailable $((SECONDS - started))
            return 5
        fi
        _ms_keep_old_engines "$group" "$refresh" $((SECONDS - started)) && return 4
        _ms_record "$group" failed $((SECONDS - started))
        return 1
    fi
    for m in $models; do
        if ! triton_load_and_wait "$m" 120; then
            log_warn "model ${m} did not reach READY after load"
            _ms_record "$group" load_failed $((SECONDS - started))
            return 3
        fi
    done
    if _ms_warn_if_degraded "$group"; then
        _ms_record "$group" degraded $((SECONDS - started))
    else
        _ms_record "$group" ok $((SECONDS - started))
    fi
    return 0
}

# model_setup_restart_triton_fallback API_PORT
# Section 4.2: a failed load falls back to a Triton restart, a READY wait
# and the API's reload_promoted.
model_setup_restart_triton_fallback() {
    local api_port="${1:-${API_PORT:-4603}}" waited=0
    log_warn "falling back to a Triton restart after a failed load"
    dc restart triton-server || return 1
    while ((waited < 180)); do
        if curl -fsS --max-time 5 "$(_ms_triton_url)/v2/health/ready" > /dev/null 2>&1; then
            break
        fi
        sleep 3
        waited=$((waited + 3))
    done
    curl -fsS --max-time 30 -X POST \
        "http://${OP_HEALTH_HOST:-127.0.0.1}:${api_port}/curation/projects/${OP_CURATION_PROJECT:-default}/train/reload_promoted" \
        > /dev/null 2>&1 || true
    return 0
}

# model_setup_run_groups "TIERS" [ONLY_GROUP]
# Runs every group for the tiers (or just ONLY_GROUP). A failed group does
# not stop later independent groups. Prints the failed groups on stdout's
# last line as "failed_groups=a,b" and returns the number that failed. A group whose rebuild
# failed while its old engines keep serving is not a failure: it is listed in
# MODEL_SETUP_STALE_GROUPS (space separated) for the caller to report; a group with no ONNX asset set to
# install from is not a failure either: it is listed in MODEL_SETUP_UNAVAILABLE_GROUPS.
model_setup_run_groups() {
    local tiers="$1" only="${2:-}" g rc failed=() load_failed=()
    local groups=()
    MODEL_SETUP_STALE_GROUPS=""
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
        if ((rc == 3)); then
            load_failed+=("$g")
        elif ((rc == 4)); then
            MODEL_SETUP_STALE_GROUPS+="${MODEL_SETUP_STALE_GROUPS:+ }${g}"
        elif ((rc == 5)); then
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

    if ((${#load_failed[@]} > 0)) && [[ "${OP_DRY_RUN:-0}" != "1" ]]; then
        model_setup_restart_triton_fallback "${API_PORT:-4603}" || true
        for g in "${load_failed[@]}"; do
            local m ok=1
            for m in $(model_setup_group_models "$g"); do
                triton_load_and_wait "$m" 120 || ok=0
            done
            if ((ok == 1)); then
                if _ms_warn_if_degraded "$g"; then
                    _ms_record "$g" degraded 0
                else
                    _ms_record "$g" ok 0
                fi
            else
                _ms_record "$g" failed 0
                failed+=("$g")
            fi
        done
    fi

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
    local manifest=scripts/datasets/manifests/coco_va_200.json n=200
    if [[ "${1:-}" == "--full" ]]; then
        manifest=scripts/datasets/manifests/coco_va_800.json
        n=800
    fi
    _ms_export python -m scripts.datasets.fetch_coco_subset \
        --out /app/data/samples/coco_va_readme --n "$n" \
        --manifest "$manifest" --cache-dir /app/data/.cache/datasets
}
