#!/bin/bash
# =============================================================================
# paddleocr_export.sh - logging, compose helpers, ONNX download and TensorRT export steps
# =============================================================================
# Sourced by scripts/export_paddleocr.sh, which supplies the plan paths and ports.
# Not runnable on its own.

# Variables are assigned by export_paddleocr.sh before this file is sourced.
# shellcheck disable=SC2154

[[ -n "${_PADDLEOCR_EXPORT_SH_LOADED:-}" ]] && return 0
_PADDLEOCR_EXPORT_SH_LOADED=1

# =============================================================================
# Helper Functions
# =============================================================================

log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Compose with an explicit project: a bare `docker compose` takes the project
# from the directory name, which is not the stack's COMPOSE_PROJECT_NAME.
dc() {
    local project="${COMPOSE_PROJECT_NAME:-$(env_port COMPOSE_PROJECT_NAME openprocessor)}"
    local -a cmd=(docker compose -p "$project")
    [[ -f "$PROJECT_DIR/.env" ]] && cmd+=(--env-file "$PROJECT_DIR/.env")
    "${cmd[@]}" --project-directory "$PROJECT_DIR" "$@"
}

# True when the compose SERVICE has a running container. Container names are
# ${COMPOSE_PROJECT_NAME}-<service>, so a bare name match never hits.
check_container() {
    [[ -n "$(dc ps -q "$1" 2> /dev/null)" ]]
}

wait_for_triton() {
    log_info "Waiting for Triton to be ready..."
    for _ in {1..30}; do
        if curl -s "localhost:${TRITON_HTTP_PORT}/v2/health/ready" > /dev/null 2>&1; then
            log_success "Triton is ready"
            return 0
        fi
        sleep 2
    done
    log_error "Triton did not become ready in time"
    return 1
}

unload_models_for_memory() {
    log_info "Unloading models to free GPU memory..."

    local models_to_unload=(
        "paddleocr_det_trt_uint8"
        "paddleocr_rec_trt_uint8"
        "yolov11_small_trt_end2end"
        "scrfd_10g_bnkps"
        "arcface_w600k_r50"
        "scrfd_10g_bnkps_uint8"
        "arcface_w600k_r50_uint8"
        "mobileclip2_s2_image_encoder"
        "mobileclip2_s2_text_encoder"
    )

    for model in "${models_to_unload[@]}"; do
        curl -s -X POST "localhost:${TRITON_HTTP_PORT}/v2/repository/models/${model}/unload" > /dev/null 2>&1 || true
    done

    sleep 3
    log_success "Models unloaded"
}

# =============================================================================
# Download Functions
# =============================================================================

download_models() {
    log_info "Downloading PP-OCRv6 ONNX models (detection + multilingual recognition)..."

    local download_ok=false

    # Try host .venv first (no Docker dependency)
    local venv_python="$PROJECT_DIR/.venv/bin/python"
    if [ -f "$venv_python" ]; then
        log_info "Using host .venv for download..."
        cd "$PROJECT_DIR" || return 1
        if "$venv_python" export/download_paddleocr.py 2>&1; then
            download_ok=true
        fi
    fi

    # Fall back to Docker container if host .venv didn't work
    if [ "$download_ok" = false ]; then
        log_info "Using a temporary model-export container for download..."
        if dc run --rm --no-deps -T model-export python /app/export/download_paddleocr.py; then
            download_ok=true
        fi
    fi

    if [ "$download_ok" = true ]; then
        log_success "ONNX models downloaded (detection + multilingual recognition)"
    else
        log_error "Model download failed"
        log_info "Ensure either .venv or api container image is built"
        return 1
    fi
}

# =============================================================================
# TensorRT Export Functions
# =============================================================================

# The two engines the frame engine runs: the exporters build the uint8 plans and write their
# config.pbtxt. A temporary model-export container runs them, so no Triton has to be up.
export_detection() {
    log_info "Exporting detection model (paddleocr_det_trt_uint8) to TensorRT..."
    dc run --rm --no-deps -T model-export python /app/export/export_paddleocr_det.py \
        2>&1 | tee /tmp/export_paddleocr_det.log
    if [ -s "$DET_PLAN" ]; then
        log_success "Detection TensorRT engine created: $(du -h "$DET_PLAN" | cut -f1)"
    else
        log_error "Detection TensorRT conversion failed"
        log_info "Check log: /tmp/export_paddleocr_det.log"
        return 1
    fi
}

export_recognition() {
    log_info "Exporting recognition model (paddleocr_rec_trt_uint8) to TensorRT..."
    log_warn "This may take 10-20 minutes for dynamic width optimization..."
    dc run --rm --no-deps -T model-export python /app/export/export_paddleocr_rec.py \
        2>&1 | tee /tmp/export_paddleocr_rec.log
    if [ -s "$REC_PLAN" ]; then
        log_success "Recognition TensorRT engine created: $(du -h "$REC_PLAN" | cut -f1)"
    else
        log_error "Recognition TensorRT conversion failed"
        log_info "Check log: /tmp/export_paddleocr_rec.log"
        return 1
    fi
}

export_all_trt() {
    log_info "Converting all models to TensorRT..."

    # Try to unload models if Triton is running (frees GPU memory)
    if check_container "triton-server"; then
        unload_models_for_memory
    fi

    export_detection || return 1
    export_recognition || return 1

    log_success "All TensorRT exports complete"
}
