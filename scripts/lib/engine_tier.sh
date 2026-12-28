#!/bin/bash
# =============================================================================
# engine_tier.sh - the `engine` tier: the image engine alone, with nothing of the product
# =============================================================================
# `--tiers engine` runs frame-engine and volumes-init (deploy/compose/docker-compose.engine-only.yml): no database,
# no accounts, no web page and no port of those. Sourced by compose_files.sh, so the installer and `openprocessor`
# both have it. The callers supply dc(), log_*(), secrets_control_plane.sh and the values named at each function.

[[ -n "${_ENGINE_TIER_SH_LOADED:-}" ]] && return 0
_ENGINE_TIER_SH_LOADED=1

# engine_tier_installed DIR -- 0 when the install at DIR records the engine tier. Read from DIR's files, never the
# shell: the installer's own OP_TIERS is what was asked for, which may differ from what is installed.
engine_tier_installed() {
    [[ "$(compose_env_value "$1/.env" OP_TIERS)" == engine ]]
}

# engine_tier_files ROOT -- every file and folder the engine-only config mounts, which Docker would otherwise make
# root-owned, and no secret of the product: the clients file and the operator client's secret, the certificate
# folder of the published port, the (empty) HuggingFace token of the model download, the model repository and the
# default source root.
engine_tier_files() {
    local root="$1"
    ensure_engine_client_files "$root" || return 1
    ensure_tls_dir "$root" || return 1
    (
        umask 077
        mkdir -p "$root/secrets/huggingface"
    ) || return 1
    chmod 700 "$root/secrets/huggingface" || return 1
    _cp_ensure_empty_file "$root/secrets/huggingface/token" || return 1
    mkdir -p "$root/models" "$root/data/source" || return 1
    if [[ "$(id -u)" != 1000 ]]; then
        echo "note: the engine image runs as uid 1000; secrets owned by uid $(id -u) need a matching host user" >&2
    fi
}

# engine_tier_wait -- bounded wait until the engine's container is healthy, which it is once its start list is
# loaded (`docker compose up --wait`, https://docs.docker.com/reference/cli/docker/compose/up/). OP_READY_TIMEOUT
# seconds, lowered by the installer's OP_HEALTH_TIMEOUT.
engine_tier_wait() {
    local secs="${OP_READY_TIMEOUT:-3600}"
    if [[ -n "${OP_HEALTH_TIMEOUT:-}" ]] && ((OP_HEALTH_TIMEOUT < secs)); then secs=$OP_HEALTH_TIMEOUT; fi
    log_info "waiting for the engine to load its start list (bound ${secs}s, OP_READY_TIMEOUT)"
    dc up -d --wait --wait-timeout "$secs" --no-deps frame-engine
}

# --- The installer -------------------------------------------------------------

# engine_tier_refuse_options -- an option that only the product has is refused, not ignored. Reads the installer's
# option variables; dies with EXIT_USAGE.
engine_tier_refuse_options() {
    local option=""
    if [[ "${OP_WITH_MONITORING:-0}" == 1 ]]; then
        option=--with-monitoring
    elif [[ "${OP_SAMPLE_DATA:-0}" == 1 ]]; then
        option=--sample-data
    elif [[ -n "${STORAGE_FLAG:-}" && "$STORAGE_FLAG" != local ]]; then
        option="--storage ${STORAGE_FLAG}"
    elif [[ "${LAYOUT_FLAG:-}" == home ]]; then
        option="--layout home"
    elif [[ -n "${OP_DATA_DIR:-}" ]]; then
        option=--data-dir
    elif [[ -n "${OP_BACKUP_DIR:-}" ]]; then
        option=--backup-dir
    elif [[ -n "${OP_VLM_URL:-}" ]]; then
        option=--vlm-remote
    elif [[ -n "${TRANSCRIBE_URL_FLAG:-}${TRANSCRIBE_TOKEN_SRC:-}" ]]; then
        option="the OpenTranscribe connection"
    fi
    [[ -z "$option" ]] || die "${option} belongs to the product, and --tiers engine installs the image engine alone: leave it out" "$EXIT_USAGE"
}

# engine_tier_run_health -- the installer's health check of an engine install: sets HEALTH_RESULT.
engine_tier_run_health() {
    if [[ "${OP_SKIP_MODELS:-0}" == 1 ]]; then
        log_warn "--skip-models: the engine is not ready until ./openprocessor models install has run"
        return 0
    fi
    if engine_tier_wait; then
        HEALTH_RESULT="ok"
        log_success "the engine is ready"
        return 0
    fi
    HEALTH_RESULT="failed"
    # shellcheck disable=SC2034 # read by the installer's step timings
    _OP_STEP_RESULT=failed
    log_error "health: the frame engine is not ready: ./openprocessor logs frame-engine"
    return 1
}

# engine_tier_summary HOST -- the closing summary of an engine install (print_summary, install_summary.sh).
engine_tier_summary() {
    local host="$1" metrics published port
    metrics="$(read_env_var "$ENV_FILE" FRAME_ENGINE_METRICS_PORT || true)"
    log_step "Summary"
    echo "  install dir : ${OP_REAL_DIR}"
    echo "  release     : $(_short_ref "$INSTALL_REF") (${RESOLVED_MODE}; images: ${IMAGE_MODE})"
    echo "  project     : ${OP_PROJECT}"
    echo "  tiers       : engine (the image engine alone: no database, no accounts, no web page)"
    echo "  GPU         : $(read_env_var "$ENV_FILE" FRAME_ENGINE_GPU_ID || true), profile ${GPU_PROFILE:-}"
    echo "  health      : ${HEALTH_RESULT}"
    echo ""
    echo "  Engine:"
    echo "    from another compose project  join the network ${OP_PROJECT}_engine_net, call openprocessor-engine:8001"
    published="$(read_env_var "$ENV_FILE" OP_ENGINE_BIND_ADDRESS || true)"
    if [[ -n "$published" ]]; then
        port="$(read_env_var "$ENV_FILE" OP_ENGINE_PORT || true)"
        echo "    signed port on this host      ${published}:${port:-4620}"
    fi
    echo "    clients                       ${OP_REAL_DIR}/secrets/engine/clients.toml"
    echo "    metrics                       http://${host}:${metrics:-4613}/metrics"
    summary_model_groups
    echo ""
    echo "  Manage: cd ${OP_REAL_DIR} && ./openprocessor status|health|logs|models|stop|start"
    echo "          ./setup-openprocessor.sh --repair   (also --rollback, --uninstall)"
    [[ "${OP_NO_START:-0}" != 1 ]] || echo "  Nothing was started (--no-start): run ./openprocessor models install, then ./openprocessor start"
}

# --- `openprocessor` -----------------------------------------------------------
# These also use PROJECT_DIR, resolve_project, assert_project_owned, _env_value and status_probe of the CLI.

# engine_tier_gate COMMAND [ARG] -- 0 when `openprocessor COMMAND` works on an engine install. The rest are the
# product's, and some of them would start its database.
engine_tier_gate() {
    case "$1" in
        help | --help | -h | version | upgrade | repair | uninstall | start | stop | status | health | logs | models | download | engine-clients) return 0 ;;
        update) [[ "${IS_CHECKOUT:-0}" == 1 ]] || return 0 ;;
        restart) [[ -n "${2:-}" && "$2" != frame-engine ]] || return 0 ;;
    esac
    log_error "'openprocessor $*' is part of the product, and this install is the image engine alone (OP_TIERS=engine)"
    return 1
}

engine_tier_start() {
    log_step "Starting the image engine..."
    cd "$PROJECT_DIR" || return 1
    engine_tier_files "$PROJECT_DIR" || return 1
    resolve_project
    if [[ -n "$(_env_value OP_SOURCE_EXTRA_ROOTS)" || -f "$PROJECT_DIR/$SOURCE_ROOTS_OVERLAY" ]]; then
        source_roots_write "$PROJECT_DIR" || return 1
    fi
    assert_project_owned "$OP_PROJECT" "$PROJECT_DIR"
    dc up -d --remove-orphans || return 1
    engine_tier_wait || {
        log_error "the engine is not ready: ./openprocessor logs frame-engine"
        return 1
    }
    log_success "the engine is ready"
}

# engine_tier_health -- asks the engine itself (the container's own health command), nothing else.
engine_tier_health() {
    if dc exec -T frame-engine op-frame-engine health; then
        log_success "the engine is ready"
        return 0
    fi
    log_error "the engine is not ready: ./openprocessor logs frame-engine"
    return 1
}

engine_tier_status() {
    print_header "OpenProcessor Status (the image engine alone)"
    cd "$PROJECT_DIR" || return 1
    echo -e "${BOLD}Containers:${NC}"
    dc ps --format "table {{.Name}}\t{{.Status}}\t{{.Ports}}" 2> /dev/null || dc ps
    echo ""
    echo -e "${BOLD}Health Checks:${NC}"
    status_probe "Frame engine (${FRAME_ENGINE_METRICS_PORT}): " "" frame-engine \
        "localhost:${FRAME_ENGINE_METRICS_PORT}/metrics" "$RED"
    engine_tier_health || true
}
