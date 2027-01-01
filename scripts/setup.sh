#!/bin/bash
# =============================================================================
# OpenProcessor Setup Script
# =============================================================================
# One-command setup for OpenProcessor visual AI system
#
# Usage:
#   ./scripts/setup.sh              # Interactive setup
#   ./scripts/setup.sh --profile=standard --gpu=0 --yes
#   curl -fsSL <repo>/setup.sh | bash
#
# This script will:
#   1. Check prerequisites (Docker, NVIDIA drivers, etc.)
#   2. Detect GPU and select appropriate profile
#   3. Download required models
#   4. Export models to TensorRT
#   5. Generate configuration files
#   6. Start services
#   7. Run smoke tests
# =============================================================================

# Option flags and ports are read by the sourced lib/setup_*.sh step functions.
# shellcheck disable=SC2034
set -eo pipefail

# =============================================================================
# Configuration
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
export PROJECT_DIR

# Source library functions
source "${SCRIPT_DIR}/lib/colors.sh"
source "${SCRIPT_DIR}/lib/gpu.sh"
source "${SCRIPT_DIR}/lib/api_ready.sh"
source "${SCRIPT_DIR}/lib/model_setup.sh"
source "${SCRIPT_DIR}/lib/config.sh"
source "${SCRIPT_DIR}/lib/ports.sh"
source "${SCRIPT_DIR}/lib/data_dir.sh"
source "${SCRIPT_DIR}/lib/lost_files.sh"
source "${SCRIPT_DIR}/lib/backup_nas.sh"
source "${SCRIPT_DIR}/lib/compose_files.sh"
source "${SCRIPT_DIR}/lib/setup_prereq.sh"
source "${SCRIPT_DIR}/lib/setup_services.sh"

# Installer plan §1: docker-compose.yml is deploy-safe (no `build:`, no
# source mounts) as of this split; every `build:` block and source mount
# now lives in deploy/compose/docker-compose.dev.yml. This script only ever runs from a
# checkout (it lives in scripts/), so it always needs that overlay --
# detect it the same way the Makefile's COMPOSE var does, by checking for
# src/main.py next to the compose file.
compose_file_args "$PROJECT_DIR"
DC_FILES=("${COMPOSE_FILE_ARGS[@]}")
# The installer's computed values (.install/managed.env) come before .env, so a person's value wins; both are
# read when they exist at the time of the call (setup.sh writes them while it runs).
dc() {
    compose_env_file_args "$PROJECT_DIR"
    docker compose ${COMPOSE_ENV_FILE_ARGS[@]+"${COMPOSE_ENV_FILE_ARGS[@]}"} "${DC_FILES[@]}" "$@"
}

# env_port() (scripts/lib/ports.sh) reads a single KEY=value
# out of .env without sourcing the whole file. Smoke tests below hit
# whatever ports THIS deployment's .env actually configured, not the
# hardcoded defaults -- a remapped API_PORT/FRAME_ENGINE_METRICS_PORT
# (e.g. a second isolated stack) must still smoke-test correctly.
API_PORT="$(env_port API_PORT 4603)"
FRAME_ENGINE_METRICS_PORT="$(env_port FRAME_ENGINE_METRICS_PORT 4613)"
GRAFANA_PORT="$(env_port GRAFANA_PORT 4605)"

# Default options
AUTO_YES=false
SKIP_MODELS=false
SKIP_START=false
SELECTED_GPU=""
FORCE_PROFILE=""
FOOTPRINT_CHOICE=""
# G-04: never clobber an existing .env on a shared host without an
# explicit --force -- a re-run (or a second operator on the same
# checkout) must not silently overwrite someone else's port/GPU choices.
FORCE_ENV=false
# G-04: print the curation-subsystem next steps at the end of setup
# instead of leaving it undiscoverable. Runs the core pipeline setup
# either way; this only controls whether the extra printout happens.
SHOW_CURATION_NEXT_STEPS=false

# =============================================================================
# Argument Parsing
# =============================================================================

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --yes | -y)
                AUTO_YES=true
                shift
                ;;
            --profile=*)
                FORCE_PROFILE="${1#*=}"
                shift
                ;;
            --gpu=*)
                SELECTED_GPU="${1#*=}"
                shift
                ;;
            --footprint=*)
                FOOTPRINT_CHOICE="${1#*=}"
                footprint_valid "$FOOTPRINT_CHOICE" || {
                    log_error "--footprint must be tiny, small or standard"; exit 2
                }
                OP_FOOTPRINT="$FOOTPRINT_CHOICE" # api_workers_for_host reads it
                shift
                ;;
            --skip-models)
                SKIP_MODELS=true
                shift
                ;;
            --skip-start)
                SKIP_START=true
                shift
                ;;
            --force)
                FORCE_ENV=true
                shift
                ;;
            --curation)
                SHOW_CURATION_NEXT_STEPS=true
                shift
                ;;
            --help | -h)
                show_help
                exit 0
                ;;
            *)
                log_error "Unknown option: $1"
                show_help
                exit 1
                ;;
        esac
    done
}

show_help() {
    cat << EOF
OpenProcessor Setup Script

One-Line Setup:
  git clone https://github.com/davidamacey/OpenProcessor.git && cd OpenProcessor && ./scripts/setup.sh

Usage: ./scripts/setup.sh [OPTIONS]

Options:
  --yes, -y           Skip confirmation prompts (auto-accept defaults)
  --profile=NAME      Force GPU profile (minimal, small, standard, library, full)
  --gpu=ID            Use specific GPU ID (default: 0)
  --footprint=NAME    tiny, small or standard: write that footprint's values (workers, memory, engine
                      preload) into a new .env; exits 4 when this host is below its floors.
                      The installer (setup-openprocessor.sh) also takes auto and picks it from the host
  --skip-models       Skip installing the model weights (use the ones in models/)
  --skip-start        Don't start services after setup
  --force             Re-apply profile and GPU to an existing .env, keeping its other values (default: never touch one)
  --curation          Print the curation/labeling subsystem next steps at the end
  --help, -h          Show this help

Examples:
  ./scripts/setup.sh                          # Interactive setup
  ./scripts/setup.sh --yes                    # Auto-accept defaults
  ./scripts/setup.sh --profile=minimal --yes  # Minimal profile, non-interactive
  ./scripts/setup.sh --skip-models            # Keep the model weights already in models/
  ./scripts/setup.sh --profile=standard --gpu=1 --yes  # Use GPU 1
  ./scripts/setup.sh --curation --yes         # Also print curation setup steps

Shared-host note: this script only ever stops/removes containers in ITS
OWN compose project (the directory it runs from, or COMPOSE_PROJECT_NAME
if set) and never touches an existing .env unless you pass --force.
Running a second isolated stack on the same host? Clone to a second
directory (or set COMPOSE_PROJECT_NAME) and re-map any port this .env
already claims -- see env.template's "Isolation" section.

GPU Profiles:
  minimal   6-8GB VRAM (RTX 3060, RTX 4060) - core models only
  small     12-15GB VRAM (RTX 3080 Ti, RTX 3060 12GB) - all models, smaller engines
  standard  16-24GB VRAM (RTX 4080, RTX 4090) - all models, balanced
  full      40GB+ VRAM (A6000, A100) - maximum parallelism
EOF
}

# =============================================================================
# Banner
# =============================================================================

print_banner() {
    echo ""
    echo -e "${CYAN}${BOLD}"
    cat << 'EOF'
   ___                   ____
  / _ \ _ __   ___ _ __ |  _ \ _ __ ___   ___ ___  ___ ___  ___  _ __
 | | | | '_ \ / _ \ '_ \| |_) | '__/ _ \ / __/ _ \/ __/ __|/ _ \| '__|
 | |_| | |_) |  __/ | | |  __/| | | (_) | (_|  __/\__ \__ \ (_) | |
  \___/| .__/ \___|_| |_|_|   |_|  \___/ \___\___||___/___/\___/|_|
       |_|
EOF
    echo -e "${NC}"
    echo -e "  ${DIM}Visual AI API - GPU image engine in Rust${NC}"
    echo -e "  ${DIM}https://github.com/davidamacey/OpenProcessor${NC}"
    echo ""
}

# =============================================================================
# Docker Image Build
# =============================================================================

build_docker_images() {
    if [[ "$SKIP_START" == "true" ]]; then
        log_info "Skipping Docker build (start skipped)"
        return 0
    fi

    print_section "Pulling/Building Docker Images"

    # Try pulling pre-built images from Docker Hub first (fast path).
    # Fall back to building from Dockerfiles if pull fails (e.g., first release,
    # no internet, or user wants a custom build).
    log_step "Pulling pre-built images from Docker Hub..."
    # shellcheck disable=SC2046  # the service names are words
    if dc pull $(compose_app_services "$PROJECT_DIR") frame-engine 2> /dev/null; then
        log_success "Pre-built images pulled from Docker Hub"
        return 0
    else
        log_warn "Could not pull pre-built images from Docker Hub"
        log_info "Building from source instead (first run pulls base images)..."
        echo ""
    fi

    # The root Dockerfile takes ffmpeg from a local image only this script builds (skipped when present).
    log_step "Building the local ffmpeg base image (about 2 hours once, skipped when it exists)..."
    if ! "$PROJECT_DIR/scripts/release/build_ffmpeg_base.sh"; then
        log_error "Failed to build the local ffmpeg base image"
        return 1
    fi

    # Build from Dockerfiles
    local svc
    # shellcheck disable=SC2046  # the service names are words
    for svc in $(compose_app_services "$PROJECT_DIR") frame-engine; do
        log_step "Building ${svc} image..."
        if ! dc build "$svc"; then
            log_error "Failed to build ${svc} image"
            log_info "Check your internet connection and disk space (need ~5GB free per image)"
            return 1
        fi
        log_success "${svc} image ready"
    done

    log_success "Docker images ready"
}

# =============================================================================
# Model weights
# =============================================================================

install_models_step() {
    if [[ "$SKIP_MODELS" == "true" ]]; then
        log_info "Skipping the model weights (--skip-models)"
        return 0
    fi

    print_section "Model weights"

    # The groups run in the export image and write models/<name>/1/ (verified safetensors and model.json);
    # the engine loads them when it starts. A group whose model is not published and was not supplied is skipped, not fatal.
    local rc=0
    OP_DIR="$PROJECT_DIR"
    export OP_DIR
    model_setup_run_groups "core curation" || rc=$?
    if [[ $rc -ne 0 ]]; then
        log_warn "Some model groups failed (see .install/logs)"
        log_info "Setup will continue with the models that installed. Retry: ./openprocessor models install"
    fi
    if [[ -n "${MODEL_SETUP_UNAVAILABLE_GROUPS:-}" ]]; then
        log_warn "No model was supplied for: ${MODEL_SETUP_UNAVAILABLE_GROUPS} (the plate detector goes at <model cache>/pytorch_models/plate_detector/plate_detector.pt, or under the model store when one is set)"
    fi
}

# =============================================================================
# Configuration Generation
# =============================================================================

generate_configs_step() {
    print_section "Generating Configuration"

    if [[ -n "$FOOTPRINT_CHOICE" ]]; then
        local why
        why="$(footprint_fits "$FOOTPRINT_CHOICE" "$(host_memory_mb || echo 0)" "$(((${GPU_VRAM_MB:-0} - ${GPU_VRAM_USED_MB:-0})))")" || {
            log_error "$why"
            exit 4
        }
    fi

    # Generate the model configs
    export GPU_PROFILE="$SELECTED_PROFILE"
    generate_all_configs "$SELECTED_PROFILE" "$GPU_ID"

    # Generate .env file (G-04: never overwrites an existing one unless
    # --force was passed)
    generate_env_file "$SELECTED_PROFILE" "$FORCE_ENV"

    log_success "Configuration generated"
}

# =============================================================================
# Main
# =============================================================================

main() {
    parse_args "$@"

    print_banner

    local setup_start=$SECONDS

    # Step 1: Prerequisites
    check_prerequisites || exit 1
    lost_files_refuse "$PROJECT_DIR" --secrets-dir "${OP_SECRETS_DIR:-}" || exit 1

    # Step 2: GPU detection and profile selection
    detect_and_select_gpu || exit 1

    # Step 3: Create directories
    create_directories || exit 1

    # Step 5: Pull or build Docker images
    step_start=$SECONDS
    if ! build_docker_images; then
        log_error "Docker image setup failed. Cannot continue without container images."
        log_info "Troubleshooting:"
        log_info "  - Check internet connectivity"
        log_info "  - Check disk space: df -h"
        log_info "  - Try manually: docker compose pull"
        log_info "  - Or build locally: docker compose build"
        exit 1
    fi
    log_info "Docker image step: $(format_elapsed $((SECONDS - step_start)))"

    # Step 6: Generate configuration (before the weights so the seed and the profile configs are in place)
    generate_configs_step

    # Step 7: Install the model weights
    step_start=$SECONDS
    install_models_step
    log_info "Model weights step: $(format_elapsed $((SECONDS - step_start)))"

    # Step 8: Start services
    step_start=$SECONDS
    local start_rc=0
    start_services_step || start_rc=$?
    if [[ $start_rc -ne 0 ]]; then
        log_warn "Some services may not be fully ready yet."
        log_info "Check status: ./scripts/openprocessor.sh status"
    fi
    log_info "Service startup step: $(format_elapsed $((SECONDS - step_start)))"

    # Step 9: Smoke tests
    if [[ "$SKIP_START" != "true" ]]; then
        run_smoke_test
    fi

    # Step 10: Success summary
    local total_elapsed=$((SECONDS - setup_start))
    print_success_summary
    log_info "Total setup time: $(format_elapsed $total_elapsed)"
}

main "$@"
