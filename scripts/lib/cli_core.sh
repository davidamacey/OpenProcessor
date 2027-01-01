#!/bin/bash
# =============================================================================
# cli_core.sh - models, curation, update, help, sample, config and lifecycle commands
# =============================================================================
# Sourced lazily by the `openprocessor` CLI, which supplies dc(), _env_value(),
# log_*(), require_checkout(), PROJECT_DIR, SCRIPT_DIR and IS_CHECKOUT.

# The CLI runs under `set -e`, so a failed cd already aborts the command.
# shellcheck disable=SC2164

[[ -n "${_CLI_CORE_SH_LOADED:-}" ]] && return 0
_CLI_CORE_SH_LOADED=1

# The library directory by expansion: no `dirname` process per sourced file (a bare name has no slash).
_CLI_CORE_SH_DIR="${BASH_SOURCE[0]}"
[[ "$_CLI_CORE_SH_DIR" == */* ]] && _CLI_CORE_SH_DIR="${_CLI_CORE_SH_DIR%/*}" || _CLI_CORE_SH_DIR=.
# shellcheck source=cli_footprint.sh
source "${_CLI_CORE_SH_DIR}/cli_footprint.sh"
# shellcheck source=cli_layout.sh
source "${_CLI_CORE_SH_DIR}/cli_layout.sh"
# shellcheck source=cli_config_set.sh
source "${_CLI_CORE_SH_DIR}/cli_config_set.sh"

# =============================================================================
# Model Management
# =============================================================================

cmd_models() {
    local sub="${1:-status}"
    shift 2> /dev/null || true
    case "$sub" in
        status | list) cmd_models_status ;;
        install | repair)
            local only=""
            while [[ $# -gt 0 ]]; do
                case "$1" in
                    --only)
                        only="${2:?--only needs a group name}"; shift 2
                        ;;
                    --yes | -y) shift ;; # never prompts; accepted so scripted callers can pass the same flag everywhere
                    *)
                        log_error "unknown option: $1"; return 2
                        ;;
                esac
            done
            cmd_models_install "$only"
            ;;
        engines)
            local rebuild=0
            while [[ $# -gt 0 ]]; do
                case "$1" in
                    --rebuild)
                        rebuild=1; shift
                        ;;
                    *)
                        log_error "unknown option: $1"; return 2
                        ;;
                esac
            done
            cmd_models_engines "$rebuild"
            ;;
        *)
            log_error "usage: openprocessor models status|install|repair [--only GROUP] [--yes] | models engines [--rebuild]"
            return 2
            ;;
    esac
}

# models engines [--rebuild]: the engines step of the installer on its own (plan 09 section 4.3): builds the
# TensorRT engines the frame engine's settings need and are missing or stale, or all of them with --rebuild,
# checks them, and restarts the frame engine to load them. Refused while the executor setting keeps every
# family on rust.
cmd_models_engines() {
    local rebuild="$1" rc=0
    _models_load_env
    model_setup_engines_enabled || rc=$?
    if ((rc == 1)); then
        log_error "OP_FRAME_ENGINE_EXECUTOR=rust: no TensorRT engine is used, so none is built (set auto or tensorrt in .env to build them)"
        return 1
    fi
    ((rc == 0)) || return 2
    MODEL_SETUP_ENGINES_REBUILD="$rebuild"
    export MODEL_SETUP_ENGINES_REBUILD
    cmd_models_install engines
}

# _models_engines_verify: `engines check` after a build or an image pull: 0 when every engine the settings need
# is current (or none is needed), 1 when one is missing, corrupt or stale (its status line says which field).
_models_engines_verify() {
    local rc=0
    model_setup_engines_enabled || rc=$?
    ((rc == 1)) && return 0
    ((rc == 0)) || return 2
    model_setup_engines_check
}

# Every model of the install's groups against the model repository: its verified weights are there or
# not. Local files only, so it prints even when the engine is down.
cmd_models_status() {
    _models_load_env
    local group model any=0
    local -a groups=()
    mapfile -t groups < <(model_setup_groups_for_tiers "$_MODELS_TIERS")
    echo -e "${BOLD}Models (weights in ${PROJECT_DIR}/models):${NC}"
    for group in "${groups[@]}"; do
        for model in $(model_setup_group_models "$group"); do
            any=1
            if model_setup_installed "$model"; then
                echo -e "  ${GREEN}[INSTALLED]${NC} ${model} (group ${group})"
            else
                echo -e "  ${YELLOW}[MISSING]${NC} ${model} (group ${group}): ./openprocessor models install --only ${group}"
            fi
        done
    done
    ((any)) || log_info "no model groups for the tiers of this install"
    echo ""
    log_info "What the engine has loaded: ./openprocessor status (the API's /ready lists the models it waits for)"
}

# _models_load_env: the settings scripts/lib/model_setup.sh reads, from .env and .install/state.json
# (OP_DIR and the rest, exported), and the tiers the install runs in _MODELS_TIERS. Sources model_setup.sh.
_models_load_env() {
    local profiles
    # shellcheck source=scripts/lib/model_setup.sh
    source "${SCRIPT_DIR}/lib/model_setup.sh"
    _MODELS_TIERS="core"
    profiles="$(_env_value COMPOSE_PROFILES)"
    [[ ",${profiles}," == *",curation,"* ]] && _MODELS_TIERS="core curation"
    ! engine_tier_installed "$PROJECT_DIR" || _MODELS_TIERS="engine"
    OP_DIR="$PROJECT_DIR"
    OP_FACES_ENABLED="$(_env_value OP_FACES_ENABLED)"
    OP_CORE_ENCODER="$(_env_value OP_CORE_ENCODER)"
    OP_FRAME_ENGINE_EXECUTOR="$(_env_value OP_FRAME_ENGINE_EXECUTOR)"
    OP_FRAME_ENGINE_EXECUTOR_FAMILIES="$(_env_value OP_FRAME_ENGINE_EXECUTOR_FAMILIES)"
    GPU_PROFILE="$(_env_value GPU_PROFILE)"
    if [[ -f "$PROJECT_DIR/.install/state.json" ]]; then
        # --encoder both was recorded: both model sets are installed whichever one serves.
        [[ "$(sed -n -E 's/^  "encoders": "([^"]*)",?$/\1/p' "$PROJECT_DIR/.install/state.json" | head -n1)" == both ]] \
            && MODEL_SETUP_BOTH_ENCODERS=1
    fi
    export OP_DIR OP_FACES_ENABLED OP_CORE_ENCODER OP_FRAME_ENGINE_EXECUTOR OP_FRAME_ENGINE_EXECUTOR_FAMILIES MODEL_SETUP_BOTH_ENCODERS GPU_PROFILE
}

# One implementation with the installer: scripts/lib/model_setup.sh. The weights go in, then the engine
# is (re)started, because it loads its preload list when it starts.
cmd_models_install() {
    local only="$1"
    _models_load_env
    [[ -f "$PROJECT_DIR/.install/state.json" ]] \
        || log_info "no .install/state.json (a checkout, not an installed directory): every model group is installed"
    # Before Docker would make a missing mount folder, owned by root (an update brings new mounts).
    model_cache_make_dirs "$PROJECT_DIR" || return 1
    if model_setup_run_groups "$_MODELS_TIERS" "$only"; then
        if [[ -n "${MODEL_SETUP_UNAVAILABLE_GROUPS:-}" ]]; then
            log_warn "no model was supplied for: ${MODEL_SETUP_UNAVAILABLE_GROUPS}; the plate detector goes at <model cache>/pytorch_models/plate_detector/plate_detector.pt (under the model store instead, when one is set), then run ./openprocessor models install --only <group> and turn the plate detector on under Models"
        fi
        log_success "model groups done"
    else
        log_error "some model groups failed; see ${PROJECT_DIR}/.install/logs"
        return 1
    fi
    if [[ -z "$only" || "$only" == engines ]] && ! _models_engines_verify; then
        log_error "an engine is missing or stale (the lines above name the field); see ${PROJECT_DIR}/.install/logs, then ./openprocessor models engines"
        return 1
    fi
    # A full install that finishes an upgrade (--no-start, --skip-models): the start list is still the old install's and
    # may name a model with no weights, which stops the engine.
    if [[ -z "$only" ]] && grep -qE '^  "upgrade_backup": ' "$PROJECT_DIR/.install/state.json" 2> /dev/null; then
        # shellcheck source=scripts/lib/legacy_models.sh
        source "${SCRIPT_DIR}/lib/legacy_models.sh"
        legacy_models_preload_trim "$PROJECT_DIR"
    fi
    dc up -d frame-engine
    dc restart frame-engine
    if [[ -z "$only" || "$only" == pe ]] && [[ "$_MODELS_TIERS" == *curation* ]]; then
        dc restart "$(compose_python_service "$PROJECT_DIR")"
    fi
}

# faces purge [--dry-run] [--yes]: forwards exactly the flags given to the purge script. A real
# purge is refused unless faces are off in .env AND in the running api (an edited .env that was
# never applied would let the api keep writing face data while it is deleted).
cmd_faces() {
    local sub="${1:-}" flag
    if [[ "$sub" != purge ]]; then
        log_error "usage: openprocessor faces purge [--dry-run] [--yes]"
        return 2
    fi
    shift
    local -a flags=()
    for flag in "$@"; do
        case "$flag" in
            --dry-run | --yes) flags+=("$flag") ;;
            *)
                log_error "unknown option '${flag}'; usage: openprocessor faces purge [--dry-run] [--yes]"
                return 2
                ;;
        esac
    done
    if [[ " ${flags[*]} " == *" --yes "* ]]; then
        local configured running
        configured="$(_env_value OP_FACES_ENABLED | tr '[:upper:]' '[:lower:]')"
        case "$configured" in
            0 | false | no | off) ;;
            *)
                log_error "refusing to purge while faces are on: set OP_FACES_ENABLED=false in ${PROJECT_DIR}/.env and restart $(compose_python_service "$PROJECT_DIR") first"
                return 2
                ;;
        esac
        if [[ -n "$(dc ps --status running -q "$(compose_python_service "$PROJECT_DIR")" 2> /dev/null)" ]]; then
            running="$(dc_py_exec "$PROJECT_DIR" printenv OP_FACES_ENABLED 2> /dev/null | tr '[:upper:]' '[:lower:]' | tr -d '\r')"
            case "$running" in
                0 | false | no | off) ;;
                *)
                    log_error "the running API still has faces on: ./openprocessor restart $(compose_python_service "$PROJECT_DIR"), then purge again"
                    return 2
                    ;;
            esac
        fi
    fi
    dc_py_run "$PROJECT_DIR" -- python -m scripts.purge_face_data "${flags[@]}"
}

# user service-keys [--rotate] [--service NAME]...: make or rotate the API keys of the services that call
# the API (the detection worker, the VLM worker). Runs scripts.admin.service_keys in the API image with
# secrets/service_keys mounted writable; the files are mounted read-only into the services, so restart a
# service after its key changed. The database must be up (a key is a row).
# user setup-link | reset-link EMAIL: print a one-time setup link (72 hours) for the install owner, or for
# the person with that email, through scripts.admin.users in the API image. The owner's first link comes
# only from here; the link is shown once.
# user password-sign-in on|off: the escape hatch (as Immich's enable-password-login): sets the server setting
# sign_in.password_sign_in through scripts.admin.users, which needs the database only.
# user list [--state STATE] | disable EMAIL | enable EMAIL | sessions-revoke EMAIL: look at people, stop or
# restore one, or end their sessions, through the same script. No password is ever asked for or passed here:
# a person sets theirs on the page a setup link opens.
# _user_link_flags -> the flags of a link command: nothing when this install has the cropwright tier (its
# page serves the link); otherwise --no-web-app and --api-url, this install's own API address (API_PORT and
# OP_BIND_ADDRESS of its .env, 127.0.0.1 when published on every address), where the link is redeemed when
# no OP_PUBLIC_URL names a page. It never names the Cropwright port of another install.
_user_link_flags() {
    [[ ",$(_env_value COMPOSE_PROFILES)," == *,cropwright,* ]] && return 0
    local port bind
    port="$(_env_value API_PORT)"
    bind="$(_env_value OP_BIND_ADDRESS)"
    case "$bind" in '' | 0.0.0.0 | 127.*) bind=127.0.0.1 ;; esac
    echo --no-web-app --api-url "http://${bind}:${port:-4603}"
}

cmd_user() {
    local -a link_flags
    read -r -a link_flags <<< "$(_user_link_flags)"
    local usage="usage: openprocessor user list [--state STATE] | disable EMAIL | enable EMAIL | sessions-revoke EMAIL | setup-link | reset-link EMAIL | password-sign-in on|off | service-keys [--rotate] [--service NAME]..."
    local sub="${1:-}"
    case "$sub" in
        service-keys)
            shift
            _user_service_keys "$usage" "$@"
            ;;
        setup-link)
            shift
            if (($#)); then
                log_error "setup-link takes no argument (reset-link EMAIL is for another person); $usage"; return 2
            fi
            dc_py_run "$PROJECT_DIR" -- python -m scripts.admin.users setup-link ${link_flags[@]+"${link_flags[@]}"}
            ;;
        password-sign-in)
            shift
            if (($# != 1)) || [[ "$1" != on && "$1" != off ]]; then
                log_error "password-sign-in takes on or off; $usage"; return 2
            fi
            dc_py_run "$PROJECT_DIR" -- python -m scripts.admin.users password-sign-in "$1"
            ;;
        reset-link)
            shift
            if (($# != 1)); then
                log_error "reset-link takes one email; $usage"; return 2
            fi
            dc_py_run "$PROJECT_DIR" -- python -m scripts.admin.users reset-link "$1" ${link_flags[@]+"${link_flags[@]}"}
            ;;
        list)
            shift
            local -a filter=()
            if (($#)); then
                if [[ "$1" != "--state" || $# != 2 ]]; then
                    log_error "list takes only --state STATE; $usage"; return 2
                fi
                filter=("$1" "$2")
            fi
            dc_py_run "$PROJECT_DIR" -- python -m scripts.admin.users list "${filter[@]}"
            ;;
        disable | enable | sessions-revoke)
            shift
            if (($# != 1)); then
                log_error "${sub} takes one email; $usage"; return 2
            fi
            dc_py_run "$PROJECT_DIR" -- python -m scripts.admin.users "$sub" "$1"
            ;;
        *)
            log_error "$usage"; return 2
            ;;
    esac
}

_user_service_keys() {
    local usage="$1"
    shift
    local -a flags=()
    while (($#)); do
        case "$1" in
            --rotate)
                flags+=("$1"); shift
                ;;
            --service)
                if [[ -z "${2:-}" ]]; then
                    log_error "--service needs a name; $usage"
                    return 2
                fi
                flags+=("$1" "$2"); shift 2
                ;;
            *)
                log_error "unknown option '$1'; $usage"
                return 2
                ;;
        esac
    done
    ensure_service_key_files "$PROJECT_DIR" || return 1
    dc_py_run "$PROJECT_DIR" -v "${PROJECT_DIR}/secrets/service_keys:/out" -- \
        python -m scripts.admin.service_keys --out-dir /out "${flags[@]}"
    if compose_home_layout "$PROJECT_DIR"; then
        log_info "reload the processes that read a changed key: ./openprocessor reload curation-detection; ./openprocessor reload curation-vlm"
    else
        log_info "restart the services that read a changed key: ./openprocessor restart <service>"
    fi
}

# ocr purge [--dry-run] [--yes]: forwards exactly the flags given to the purge script, which
# removes every recognised text line of every project through the erasure runner (one job per
# project; the queue's workers must be running).
cmd_ocr() {
    local sub="${1:-}" flag
    if [[ "$sub" != purge ]]; then
        log_error "usage: openprocessor ocr purge [--dry-run] [--yes]"
        return 2
    fi
    shift
    local -a flags=()
    for flag in "$@"; do
        case "$flag" in
            --dry-run | --yes) flags+=("$flag") ;;
            *)
                log_error "unknown option '${flag}'; usage: openprocessor ocr purge [--dry-run] [--yes]"
                return 2
                ;;
        esac
    done
    dc_py_run "$PROJECT_DIR" -- python -m scripts.purge_text_data "${flags[@]}"
}

# places install [--force]: fetch the GeoNames place names and load them (the library's place job
# does nothing until they are loaded). The installer runs the same step.
cmd_places() {
    local sub="${1:-}" flag
    if [[ "$sub" != install ]]; then
        log_error "usage: openprocessor places install [--force]"
        return 2
    fi
    shift
    local -a flags=()
    for flag in "$@"; do
        case "$flag" in
            --force) flags+=("$flag") ;;
            *)
                log_error "unknown option '${flag}'; usage: openprocessor places install [--force]"
                return 2
                ;;
        esac
    done
    # shellcheck source=scripts/lib/model_setup.sh
    source "${SCRIPT_DIR}/lib/model_setup.sh"
    model_setup_places "${flags[@]}"
}

# plate-text purge --project SLUG [--dry-run | --yes]: forwards the project and the flag to the
# purge script, which removes every stored reading of plate text (plates and the like) of that
# project through the job plate_text_purge (the library workers must be running). The project's own
# mode decides: the script and the job refuse unless the project's effective mode is off (its policy row
# is in the database, so every container sees a change at once) and an active region profile marks
# plate text. No deployment-wide setting is needed: one project can be purged while others stay raw.
cmd_plate_text() {
    local usage="usage: openprocessor plate-text purge --project SLUG [--dry-run | --yes]"
    local sub="${1:-}" project="" flag="" arg
    if [[ "$sub" != purge ]]; then
        log_error "$usage"
        return 2
    fi
    shift
    while [[ $# -gt 0 ]]; do
        arg="$1"
        case "$arg" in
            --project)
                project="${2:-}"
                if [[ -z "$project" ]]; then
                    log_error "--project needs a project slug; $usage"
                    return 2
                fi
                shift 2
                ;;
            --dry-run | --yes)
                if [[ -n "$flag" && "$flag" != "$arg" ]]; then
                    log_error "use --dry-run or --yes, not both; $usage"
                    return 2
                fi
                flag="$arg"
                shift
                ;;
            *)
                log_error "unknown option '${arg}'; $usage"
                return 2
                ;;
        esac
    done
    if [[ -z "$project" ]]; then
        log_error "name the project: $usage"
        return 2
    fi
    local -a flags=(--project "$project")
    [[ -n "$flag" ]] && flags+=("$flag")
    dc_py_run "$PROJECT_DIR" -- python -m scripts.purge_plate_text "${flags[@]}"
}

# cmd_download [all|essential|ocr|<model>]: download the publishers' pinned source files into
# the model cache's pytorch_models/ (export/install_weights.py --sources-only, in the export image), without converting them.
# `models install` downloads and converts; this is for fetching the files ahead, or for the video export.
cmd_download() {
    local target="${1:-all}" models
    case "$target" in
        all) models="--all" ;;
        essential) models="yolo26_small_trt scrfd_10g_bnkps arcface_w600k_r50" ;;
        ocr | paddleocr) models="paddleocr_det_trt_uint8 paddleocr_rec_trt_uint8" ;;
        *) models="$target" ;;
    esac
    log_step "Downloading the publishers' files (${target})..."
    # shellcheck disable=SC2086  # a list of model names, or --all
    if dc run --rm --no-deps -T model-export python /app/export/install_weights.py --sources-only $models; then
        log_success "Downloaded into the model cache (pytorch_models/)"
        return 0
    fi
    log_error "download failed; the message above names the file"
    return 1
}

# =============================================================================
# Curation subsystem — EXPERIMENTAL, opt-in compose profile
# =============================================================================
# Mirrors the `curation-*` Makefile targets. The curation worker services
# (curation-detection-worker, curation-vlm-worker, curation-auto-label-worker,
# curation-assist-loop-worker,) all carry `profiles: [curation]` in
# docker-compose.yml, so `start`/`stop` above never touch them.

# Every service in the curation profile, plus the on-demand evaluator (profile
# `evaluator`, so a bare `curation up` leaves it alone).
CURATION_EVALUATOR=curation-evaluator
CURATION_SERVICES="curation-detection-worker curation-vlm-worker curation-auto-label-worker curation-assist-loop-worker $CURATION_EVALUATOR"

cmd_curation() {
    local subcommand="${1:-status}"
    shift 2> /dev/null || true

    cd "$PROJECT_DIR"

    # On the home layout the curation workers are members of the combined api container, not services of their own.
    # The on-demand evaluator is a service of its own profile on every layout (docker-compose.yml, profile
    # `evaluator`; nothing else reads queue gpu_eval), so naming it starts or stops it here too.
    if compose_home_layout "$PROJECT_DIR" && [[ "$subcommand" =~ ^(up|down)$ && "$*" == "$CURATION_EVALUATOR" ]]; then
        if [[ "$subcommand" == up ]]; then
            log_step "Starting $CURATION_EVALUATOR..."
            dc --profile evaluator up -d "$CURATION_EVALUATOR"
        else
            log_step "Stopping $CURATION_EVALUATOR..."
            dc --profile evaluator rm --stop --force "$CURATION_EVALUATOR"
        fi
        return
    fi
    if compose_home_layout "$PROJECT_DIR" && [[ "$subcommand" =~ ^(up|down|logs|status)$ ]]; then
        log_info "on the home layout the curation workers run inside the api container (curation-detection and curation-vlm; its worker reads the auto-label and assist-loop queues) and follow the installed tier, not this command"
        log_info "tiers: ./openprocessor upgrade --tiers LIST; one member: ./openprocessor reload curation-detection; its lines: ./openprocessor logs curation-detection"
        return 0
    fi

    case "$subcommand" in
        up)
            if (($# > 0)); then
                local svc
                for svc in "$@"; do
                    case " $CURATION_SERVICES " in
                        *" $svc "*) ;;
                        *)
                            log_error "Not a curation service: $svc"
                            echo "Curation services: $CURATION_SERVICES"
                            return 1
                            ;;
                    esac
                done
                log_step "Starting curation services: $*..."
            else
                log_step "Starting curation subsystem (profile: curation)..."
            fi
            dc --profile curation up -d "$@"
            log_success "Curation services starting. Check with: $0 curation status"
            ;;
        down)
            log_step "Stopping curation subsystem (profile: curation)..."
            dc --profile curation down
            log_success "Curation services stopped"
            ;;
        logs)
            dc --profile curation logs -f \
                curation-detection-worker curation-vlm-worker \
                curation-auto-label-worker curation-assist-loop-worker # layout-ok: scale only, the home layout returned above
            ;;
        status)
            dc --profile curation ps \
                curation-detection-worker curation-vlm-worker \
                curation-auto-label-worker curation-assist-loop-worker curation-evaluator # layout-ok: scale only, the home layout returned above
            ;;
        seed)
            log_warn "curation seed: not yet implemented."
            echo "scripts/curation/seed_live_harness.py does not exist on this branch yet"
            echo "(live write-path verification harness). Nothing was run."
            ;;
        *)
            log_error "Unknown curation subcommand: $subcommand"
            echo "Available: up [service...], down, logs, status, seed"
            return 1
            ;;
    esac
}

# =============================================================================
# Update
# =============================================================================

cmd_update() {
    if [[ "$IS_CHECKOUT" != 1 ]]; then
        cmd_upgrade "$@"
        return
    fi
    log_step "Updating OpenProcessor (checkout)..."

    cd "$PROJECT_DIR"
    # A pulled checkout can mount a secret file it has not made yet, which stops every `dc run` below.
    refuse_lost_files || return 1
    ensure_bind_mount_dirs "$PROJECT_DIR" || return 1

    # Pull latest images
    log_info "Pulling latest Docker images..."
    dc pull

    # Rebuild if needed
    log_info "Rebuilding containers..."
    dc build
    # The one-shot export image sits in the `setup` profile, which a plain build skips.
    dc --profile setup build model-export

    # A new engine image may carry a new TensorRT pin, which makes every built engine stale by design: say so here.
    _models_load_env
    if ! _models_engines_verify; then
        log_warn "the TensorRT engines are not current for these images; a family on auto runs the rust executor until they are rebuilt: ./openprocessor models engines"
    fi

    log_success "Update complete"
    log_info "Restart to apply: ./scripts/openprocessor.sh restart"
}

# =============================================================================
# Help
# =============================================================================

show_help() {
    cat << EOF
OpenProcessor Management CLI

Usage: ./openprocessor <command> [options]

Service Commands:
  start               Start all services, then wait until the models are loaded and the API
                      is ready (bound: OP_READY_TIMEOUT seconds, default 3600; exit 2 when
                      they are still loading, the services keep going)
  stop                Stop all services
  restart [service]   Recreate a service from the current config (all: plain restart)
  logs [service] [-f] View logs (optionally follow)
  status              Show service status and health
  health              Print the API's /ready answer (models loaded, services up)

Model Commands:
  models [status]     List the model weights of this install
  models install [--only GROUP] [--yes]
                      Fetch and verify the model weights, then restart the frame engine
  models repair       Same as install: re-runs failed or missing groups, then checks the TensorRT engines
  models engines [--rebuild]
                      Build the TensorRT engines the frame engine's settings need (all of them
                      with --rebuild), check them, restart the frame engine
  download <model>    Download the publishers' pinned files without converting them
                      Options: all, essential, ocr, <model-name>

Configuration:
  profile [name]      Show/switch GPU profile
                      Options: minimal, small, standard, library, full
  footprint [show]    Show the install's footprint (tiny, small or standard), its layout and the
                      values in force
  footprint set auto|tiny|small|standard
                      Change the footprint: re-runs this install's installer, which checks the host
                      against the footprint's floors (exit 4 below them, unless --force), rewrites
                      its values in .install/managed.env and restarts the services;
                      refused while a training, probe or bake-off run holds the GPUs
  layout [show]       Show the install's layout: home (one combined api container, 8 containers in
                      all) or scale (one container per queue)
  layout set home|scale [--wait] [--timeout SECONDS]
                      Change the layout: re-runs this install's installer, which stops the services the
                      new layout does not start and starts the new set; no data is moved. Refused while
                      a run holds the GPUs and while any job runs, unless --wait (bounded by --timeout,
                      default 1800 s); scale needs the standard footprint
  reload MEMBER       Home layout: restart one process of the api container (front, api-py, worker,
                      worker-fast, beat, curation-detection, curation-vlm); code edits only, a changed
                      .env needs restart. Scale layout: restarts that service's container

Image engine clients (another app that calls the frame engine; also on an engine-only install):
  engine-clients list
                      The clients of secrets/engine/clients.toml (never a secret)
  engine-clients add NAME [--class live|interactive|bulk|backfill] [--in-flight N] [--mount PATH]...
                      A new client with its own secret file (default: bulk, 16 calls in flight;
                      interactive and live: 4), and how the other app connects
  engine-clients rotate NAME | remove NAME
                      Give a client a new secret, or take it away (the product's own client
                      'openprocessor' can be rotated, not removed: its containers are recreated)
  engine-clients check NAME
                      Sign in as the client through the running engine, and see that a wrong
                      secret is refused
  engine-clients publish [--address IPV4] | unpublish
                      Open or close the engine's signed port on this host (default 127.0.0.1; a LAN
                      address needs TLS files in secrets/tls); the engine is recreated

Testing:
  test [type]         Run tests
                      Options: quick (default), full, visual

Face data (OP_FACES_ENABLED):
  faces purge [--dry-run] [--yes]
                      Report (default, or --dry-run) or delete (--yes) every stored face
                      record, person id and name; --yes needs OP_FACES_ENABLED=false first
                      (the library workers must be running)

Storage:
  storage move --to s3://<bucket> [--storage-endpoint URL] [--storage-region REGION]
               [--storage-access-key-id-file PATH --storage-secret-key-file PATH] [--dry-run] [--yes]
                      Move the local file store into a bucket: without --yes only counts the
                      files and checks the bucket; with --yes stops the stack, copies, verifies
                      every file by SHA-256, switches .env and starts the stack again

Recognized text:
  ocr purge [--dry-run] [--yes]
                      Report (default, or --dry-run) or delete (--yes) every recognized text
                      line of every project (the library workers must be running)

Place names (the library's places and map):
  places install [--force]
                      Fetch the GeoNames place names (CC BY 4.0) and load them; a loaded data
                      set is left alone unless --force. The installer runs this once.

Plate text (OP_PLATE_TEXT_MAX_MODE):
  plate-text purge --project SLUG [--dry-run | --yes]
                      Report (default, or --dry-run) or remove (--yes) every stored reading of
                      plate text of one project; --yes needs that project's mode off and,
                      in a workspace, an active region profile that marks plate text (the
                      library workers must be running; other projects keep their own mode)

People and sign-in (run on the server's terminal; the stack must be up):
  user list [--state STATE]
                      List people: email, name, role, state, last sign-in
  user disable EMAIL | enable EMAIL
                      Stop a person's way in (ends their sessions and keys) or restore it
  user sessions-revoke EMAIL
                      End every session of a person
  user setup-link | reset-link EMAIL
                      Print a one-time link (72 hours) to set a password: the install owner's
                      (setup-link), or for any person including the owner (reset-link)
  user password-sign-in on|off
                      The way back for an administrator who locked everyone out: turn password
                      sign-in on (needs the database only); off is refused unless the single
                      sign-on provider is set and answers
  user service-keys [--rotate] [--service NAME]...
                      Make or rotate the API keys of the services that call the API

Library backup (restic; what is and is not copied: INSTALLATION.md):
  backup init         Make the default backup place and print the recovery sheet (safe to repeat)
  backup target add NAME --repository URL [--create]
                      Add a place (a folder below OP_BACKUP_DIR, s3:..., rest:...); passwords and
                      keys are asked for on the terminal, never taken from the command line
  backup target list | target remove NAME
                      List the places; remove one (its repository and password file stay)
  backup now|verify [--target NAME] [--offline]
                      Back up now, or check the newest copy (--offline: the stack is stopped)
  backup list [--target NAME] [--offline]
                      List the restore points
  backup restore <point|latest> [--target NAME] [--yes] [--offline [--fresh]]
                      Go back to a restore point; --offline works on a stopped stack, --fresh on an
                      empty new machine
  backup recovery-sheet
                      Print where each backup place and its password file are
  backup maintenance status|resume
                      Show a restore that stopped, or carry it on from its step

Curation (experimental, opt-in compose profile):
  curation [action]   Manage the curation worker services
                      Options: up [service...], down, logs, status (default), seed

Maintenance:
  clean [target]      Clean files
                      Options: cache (default), models, exports, all
  update              Checkout: pull + rebuild. Install dir: same as upgrade
  upgrade [--version vX.Y.Z]   Upgrade this install (setup-openprocessor.sh)
  repair              Re-verify files, re-pull images, re-run failed model groups
  uninstall [--purge-volumes] [--purge-data] [--remove-images]

Deploy:
  sample coco [--full]  Fetch the public COCO sample (inside the API image)
  config show           Print the footprint, where files are kept and .env with every secret redacted
  config image SERVICE TAG|IMAGE  Set the image of one service (its OP_*_IMAGE key); checks the image exists
  config workers [N]    Show or set API_WORKERS, the API's process count (both layouts)
  gpu plan              Show the GPU placement from .install/managed.env and .env
  vlm list|status|use <id> [--force] [--yes]|apply|probe|key set <slug>
  quarantine on|off|status
                        Let the front write to the source folder (the quarantine overlay), or not;
                        recreates what changed and prints the front's mount
  train-mode on|off     Stop/start the VLM (and a co-located segmenter) for training

Setup:
  setup               Run initial setup wizard

Examples:
  ./scripts/openprocessor.sh status
  ./scripts/openprocessor.sh logs api -f
  ./scripts/openprocessor.sh export all
  ./scripts/openprocessor.sh profile standard
  ./scripts/openprocessor.sh test full
  ./scripts/openprocessor.sh clean cache

EOF
}

# =============================================================================
# New in the deploy-mode CLI (installer plan section 5.5)
# =============================================================================

cmd_sample() {
    local sub="${1:-coco}"
    shift 2> /dev/null || true
    case "$sub" in
        coco)
            # shellcheck source=scripts/lib/model_setup.sh
            source "${SCRIPT_DIR}/lib/model_setup.sh"
            log_step "Fetching the public COCO sample (writes to /app/data/samples, no host Python)..."
            model_setup_sample_coco "${1:-}"
            ;;
        *)
            log_error "unknown sample: $sub (only 'coco' is supported)"
            return 1
            ;;
    esac
}

# _config_storage_line: the one line that says where the product keeps its own files. It reads the URL
# and the endpoint only, never a credential.
_config_storage_line() {
    local url endpoint
    url="$(_env_value OP_STORAGE_URL)"
    endpoint="$(_env_value OP_STORAGE_S3_ENDPOINT)"
    if [[ "$url" != s3://* ]]; then
        echo "storage: local folders"
    elif [[ "$endpoint" == "http://s3-local:9000" ]]; then
        echo "storage: local S3 server (profile s3local)"
    else
        echo "storage: bucket ${url#s3://} at ${endpoint:-the default S3 endpoint}"
    fi
}

# _config_upload_line: the one line that says how photos reach the product's storage. It reads the switch and
# the two addresses only, never a credential.
_config_upload_line() {
    local direct public endpoint
    direct="$(_env_value OP_UPLOAD_DIRECT)"
    if [[ ! "$direct" =~ ^([Tt]rue|1|[Yy]es|[Oo]n)$ ]]; then
        echo "upload: through the API"
        return 0
    fi
    public="$(_env_value OP_STORAGE_S3_PUBLIC_ENDPOINT)"
    endpoint="$(_env_value OP_STORAGE_S3_ENDPOINT)"
    echo "upload: direct to the bucket, the browser reaches it at ${public:-${endpoint:-the default S3 endpoint}}"
}

cmd_config() {
    local sub="${1:-show}"
    case "$sub" in
        show)
            local env_file="${PROJECT_DIR}/.env"
            [[ -f "$env_file" ]] || {
                log_error "no .env at ${env_file}"; return 1
            }
            _config_footprint_line
            _config_layout_line
            _config_storage_line
            _config_upload_line
            # Redact every token/key/secret/password/credential/auth value, with or
            # without a leading `export`.
            sed -E 's/^([[:space:]]*(export[[:space:]]+)?[A-Z0-9_]*(TOKEN|KEY|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH)[A-Z0-9_]*)=.*/\1=***/' "$env_file"
            ;;
        image)
            shift
            cmd_config_image "$@"
            ;;
        workers)
            shift
            cmd_config_workers "$@"
            ;;
        *)
            log_error "unknown config subcommand: $sub (show, image SERVICE TAG|IMAGE, workers [N])"
            return 1
            ;;
    esac
}

# Explain where the PE image encoder runs and refuse a FRAME_ENGINE_GPU_ID that this
# host cannot honour (missing card, mixed architectures, no room).
# One code path: lifecycle commands run this install's own verified
# setup-openprocessor.sh against this directory.
_run_setup() {
    if [[ "$IS_CHECKOUT" == 1 || ! -x "$PROJECT_DIR/setup-openprocessor.sh" ]]; then
        log_error "this is not an installer-managed directory (use git + make in a checkout)"
        return 1
    fi
    resolve_project
    exec "$PROJECT_DIR/setup-openprocessor.sh" --dir "$PROJECT_DIR" "$@"
}

cmd_upgrade() { _run_setup "$@"; }
cmd_repair() { _run_setup --repair "$@"; }
cmd_uninstall() { _run_setup --uninstall "$@"; }
