#!/bin/bash
# =============================================================================
# PP-OCRv6 Model Export Script for Triton Inference Server
# =============================================================================
#
# This script automates the full export pipeline for PP-OCRv6 OCR models:
# 1. Download ONNX models (detection + recognition)
# 2. Build the TensorRT engines the frame engine runs (paddleocr_det_trt_uint8 and
#    paddleocr_rec_trt_uint8; export/export_paddleocr_det.py and export_paddleocr_rec.py write
#    their config.pbtxt)
#
# Usage:
#   ./scripts/export_paddleocr.sh [command]
#
# Commands:
#   all        - Run complete export pipeline (default)
#   download   - Download ONNX models only
#   trt        - Convert ONNX to TensorRT only
#   det        - Export detection model only
#   rec        - Export recognition model only
#   restart    - Restart Triton server
#   reload     - Reload the OCR models without a restart
#   test       - Run OCR test
#   clean      - Remove all OCR model files
#   status     - Check model status
#
# Requirements:
#   - Docker with triton-server and api containers running
#   - NVIDIA GPU with sufficient memory (4GB+ for TRT build)
#
# =============================================================================

# Paths and ports are read by the sourced lib/paddleocr_*.sh functions.
# shellcheck disable=SC2034
set -eo pipefail # Exit on error; propagate pipe failures

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
MODELS_DIR="$PROJECT_DIR/models"

# shellcheck source=lib/ports.sh
source "${SCRIPT_DIR}/lib/ports.sh"

# resolve from THIS deployment's .env instead of hardcoding
# localhost:4600/4603 -- a remapped port (second isolated stack) must
# still export/test against the right containers.
API_PORT="$(env_port API_PORT 4603)"
TRITON_HTTP_PORT="$(env_port TRITON_HTTP_PORT 4600)"

# Model paths
DET_PLAN="$MODELS_DIR/paddleocr_det_trt_uint8/1/model.plan"
REC_PLAN="$MODELS_DIR/paddleocr_rec_trt_uint8/1/model.plan"

# shellcheck source=lib/paddleocr_export.sh
source "${SCRIPT_DIR}/lib/paddleocr_export.sh"
# shellcheck source=lib/paddleocr_ops.sh
source "${SCRIPT_DIR}/lib/paddleocr_ops.sh"

# =============================================================================
# Full Pipeline
# =============================================================================

run_full_pipeline() {
    echo ""
    echo "=========================================="
    echo "PP-OCRv6 Full Export Pipeline"
    echo "=========================================="
    echo ""

    # 1. Download the detection and recognition ONNX
    log_info "Step 1/2: Downloading ONNX models..."
    download_models || return 1

    # 2. Export to TensorRT (uses docker compose run, no running Triton needed)
    log_info "Step 2/2: Exporting to TensorRT..."
    export_all_trt || return 1

    echo ""
    log_success "Export pipeline complete!"
    show_status
}

# =============================================================================
# Main
# =============================================================================

show_help() {
    echo "PP-OCRv6 Model Export Script"
    echo ""
    echo "Usage: $0 [command]"
    echo ""
    echo "Commands:"
    echo "  all        Run complete export pipeline (default)"
    echo "  download   Download ONNX models only"
    echo "  trt        Convert ONNX to TensorRT only"
    echo "  det        Export detection model only"
    echo "  rec        Export recognition model only"
    echo "  restart    Restart Triton server"
    echo "  reload     Reload OCR models without restart"
    echo "  test       Run OCR test"
    echo "  status     Check model status"
    echo "  clean      Remove all OCR model files"
    echo "  help       Show this help"
    echo ""
    echo "Examples:"
    echo "  $0 all           # Full pipeline: download + TRT"
    echo "  $0 trt           # Convert existing ONNX to TensorRT"
    echo "  $0 det           # Export detection model only"
    echo "  $0 status        # Check current status"
    echo ""
}

main() {
    local command="${1:-all}"

    case "$command" in
        all)
            run_full_pipeline
            ;;
        download)
            download_models
            ;;
        trt)
            export_all_trt
            ;;
        det)
            unload_models_for_memory
            export_detection
            ;;
        rec)
            unload_models_for_memory
            export_recognition
            ;;
        restart)
            restart_triton
            ;;
        reload)
            reload_models
            ;;
        test)
            run_test
            ;;
        status)
            show_status
            ;;
        clean)
            clean_all
            ;;
        help | --help | -h)
            show_help
            ;;
        *)
            log_error "Unknown command: $command"
            show_help
            exit 1
            ;;
    esac
}

main "$@"
