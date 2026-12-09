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

# shellcheck source=cli_footprint.sh
source "$(dirname "${BASH_SOURCE[0]}")/cli_footprint.sh"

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
                    --build-target)
                        OP_TRT_BUILD_TARGET="${2:?--build-target needs default or small}"; shift 2
                        ;;
                    --workspace)
                        OP_TRT_WORKSPACE_GB="${2:?--workspace needs a whole number of GB}"; shift 2
                        ;;
                    --yes | -y) shift ;; # never prompts; accepted so scripted callers can pass the same flag everywhere
                    *)
                        log_error "unknown option: $1"; return 2
                        ;;
                esac
            done
            export OP_TRT_BUILD_TARGET OP_TRT_WORKSPACE_GB
            cmd_models_install "$only"
            ;;
        *)
            log_error "usage: openprocessor models status|install|repair [--only GROUP] [--build-target default|small] [--workspace GB] [--yes]"
            return 2
            ;;
    esac
}

# Engines that were not built at the preferred precision (the installer's
# precision ledger). A local file, so it prints even when Triton is down.
_models_precision_section() {
    local degraded model precision reason
    # shellcheck source=scripts/lib/model_setup.sh
    source "${SCRIPT_DIR}/lib/model_setup.sh"
    local stamps trt cc sha
    stamps="$(OP_DIR="$PROJECT_DIR" model_setup_stamp_report)"
    if [[ -n "$stamps" ]]; then
        echo -e "${BOLD}Engine build stamps:${NC}"
        while IFS=$'\t' read -r model precision trt cc sha; do
            echo "  ${model}: ${precision}, TensorRT ${trt}, compute capability ${cc}, ONNX ${sha}"
        done <<< "$stamps"
        echo ""
    fi
    degraded="$(OP_DIR="$PROJECT_DIR" model_setup_precision_report)"
    [[ -n "$degraded" ]] || return 0
    echo -e "${BOLD}Degraded precision:${NC}"
    while IFS=$'\t' read -r model precision reason; do
        echo -e "  ${YELLOW}[${precision^^}]${NC} ${model}: not the FP16 default. ${reason}"
    done <<< "$degraded"
    echo "  Retry FP16 after fixing the cause: ./openprocessor models install --only pe"
    echo ""
}

# Every engine of the install's groups against its build stamp: current, stale (the release pins
# another ONNX, another TensorRT, another recipe or build setting) or missing. Local files only,
# so it prints even when Triton is down. A stale engine keeps serving its old build until rebuilt.
_models_engine_section() {
    local row group model state why
    local -a groups=() rows=()
    mapfile -t groups < <(model_setup_groups_for_tiers "$_MODELS_TIERS")
    mapfile -t rows < <(model_setup_engine_report "${groups[@]}")
    [[ ${#rows[@]} -gt 0 ]] || return 0
    echo -e "${BOLD}Engines against this release:${NC}"
    for row in "${rows[@]}"; do
        IFS=$'\t' read -r group model state why <<< "$row"
        case "$state" in
            current) echo -e "  ${GREEN}[CURRENT]${NC} ${model}" ;;
            stale) echo -e "  ${YELLOW}[STALE]${NC} ${model}: ${why}. It keeps serving its old build; run ./openprocessor models repair --only ${group}" ;;
            *) echo -e "  ${RED}[MISSING]${NC} ${model}: ${why}; run ./openprocessor models install --only ${group}" ;;
        esac
    done
    echo ""
}

cmd_models_status() {
    _models_precision_section
    _models_load_env
    _models_engine_section
    log_info "Fetching the model repository index from Triton..."
    local response
    response=$(curl -s -X POST "localhost:${TRITON_HTTP_PORT}/v2/repository/index" 2> /dev/null)
    if [[ -z "$response" ]]; then
        log_error "Triton not responding"
        return 1
    fi
    echo ""
    echo -e "${BOLD}Models:${NC}"
    # No host Python: split the JSON array into objects with sed.
    printf '%s\n' "$response" | sed 's/},{/}\n{/g' | while IFS= read -r obj; do
        local name state
        name="$(printf '%s' "$obj" | sed -n -E 's/.*"name":"([^"]*)".*/\1/p')"
        state="$(printf '%s' "$obj" | sed -n -E 's/.*"state":"([^"]*)".*/\1/p')"
        [[ -z "$name" ]] && continue
        if [[ "$state" == READY ]]; then
            echo -e "  ${GREEN}[READY]${NC} ${name}"
        else
            echo -e "  ${YELLOW}[${state:-UNAVAILABLE}]${NC} ${name}"
        fi
    done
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
    OP_DIR="$PROJECT_DIR"
    OP_FACES_ENABLED="$(_env_value OP_FACES_ENABLED)"
    OP_CORE_ENCODER="$(_env_value OP_CORE_ENCODER)"
    OP_HEALTH_HOST=127.0.0.1
    GPU_PROFILE="$(_env_value GPU_PROFILE)"
    FRAME_ENGINE_GPU_ID="$(_env_value FRAME_ENGINE_GPU_ID)"
    API_GPU_ID="$(_env_value API_GPU_ID)"
    # A flag beats .env; .env (what the model-export-worker also reads) beats the profile.
    OP_TRT_BUILD_TARGET="${OP_TRT_BUILD_TARGET:-$(_env_value OP_TRT_BUILD_TARGET)}"
    OP_TRT_WORKSPACE_GB="${OP_TRT_WORKSPACE_GB:-$(_env_value OP_TRT_WORKSPACE_GB)}"
    PE_CROP_SIZE="${PE_CROP_SIZE:-$(_env_value PE_CROP_SIZE)}"
    if [[ -f "$PROJECT_DIR/.install/state.json" ]]; then
        # --encoder both was recorded: both engine sets are built whichever one serves.
        [[ "$(sed -n -E 's/^  "encoders": "([^"]*)",?$/\1/p' "$PROJECT_DIR/.install/state.json" | head -n1)" == both ]] \
            && MODEL_SETUP_BOTH_ENCODERS=1
    fi
    export OP_DIR OP_FACES_ENABLED OP_CORE_ENCODER MODEL_SETUP_BOTH_ENCODERS OP_HEALTH_HOST GPU_PROFILE \
        FRAME_ENGINE_GPU_ID API_GPU_ID OP_TRT_BUILD_TARGET OP_TRT_WORKSPACE_GB PE_CROP_SIZE
}

# One implementation with the installer: scripts/lib/model_setup.sh.
cmd_models_install() {
    local only="$1"
    _models_load_env
    [[ -f "$PROJECT_DIR/.install/state.json" ]] \
        || log_info "no .install/state.json (a checkout, not an installed directory): every model group is built"
    # shellcheck source=scripts/lib/uint8_config_heal.sh
    source "${SCRIPT_DIR}/lib/uint8_config_heal.sh"
    heal_uint8_engine_configs "$PROJECT_DIR/models"
    dc up -d triton-server
    if model_setup_run_groups "$_MODELS_TIERS" "$only"; then
        if [[ -n "${MODEL_SETUP_STALE_GROUPS:-}" ]]; then
            log_error "the rebuild failed for: ${MODEL_SETUP_STALE_GROUPS}; the old engines keep serving; see ${PROJECT_DIR}/.install/logs"
            return 1
        fi
        if [[ -n "${MODEL_SETUP_UNAVAILABLE_GROUPS:-}" ]]; then
            log_warn "no ONNX asset set to install from for: ${MODEL_SETUP_UNAVAILABLE_GROUPS}; set OP_ONNX_ASSET_SOURCE in .env (a folder, a file:// URL or an https:// URL), then run ./openprocessor models install --only <group>"
        fi
        log_success "model groups done"
    else
        log_error "some model groups failed; see ${PROJECT_DIR}/.install/logs"
        return 1
    fi
    if [[ -z "$only" || "$only" == pe ]] && [[ "$_MODELS_TIERS" == *curation* ]]; then
        dc restart api-py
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
                log_error "refusing to purge while faces are on: set OP_FACES_ENABLED=false in ${PROJECT_DIR}/.env and restart api-py first"
                return 2
                ;;
        esac
        if [[ -n "$(dc ps --status running -q api-py 2> /dev/null)" ]]; then
            running="$(dc exec -T api-py printenv OP_FACES_ENABLED 2> /dev/null | tr '[:upper:]' '[:lower:]' | tr -d '\r')"
            case "$running" in
                0 | false | no | off) ;;
                *)
                    log_error "the running api-py still has faces on: ./openprocessor restart api-py, then purge again"
                    return 2
                    ;;
            esac
        fi
    fi
    dc run --rm --no-deps -T -w /app api-py python -m scripts.purge_face_data "${flags[@]}"
}

# user service-keys [--rotate] [--service NAME]...: make or rotate the API keys of the services that call
# the API (the detection worker, the VLM worker). Runs scripts.admin.service_keys in the API image with
# secrets/service_keys mounted writable; the files are mounted read-only into the services, so restart a
# service after its key changed. The database must be up (a key is a row).
# user setup-link | reset-link EMAIL: print a one-time setup link (72 hours) for the install owner, or for
# the person with that email, through scripts.admin.users in the API image. The owner's first link comes
# only from here; the link is shown once.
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
    local usage="usage: openprocessor user list [--state STATE] | disable EMAIL | enable EMAIL | sessions-revoke EMAIL | setup-link | reset-link EMAIL | service-keys [--rotate] [--service NAME]..."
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
            dc run --rm --no-deps -T -w /app api-py python -m scripts.admin.users setup-link ${link_flags[@]+"${link_flags[@]}"}
            ;;
        reset-link)
            shift
            if (($# != 1)); then
                log_error "reset-link takes one email; $usage"; return 2
            fi
            dc run --rm --no-deps -T -w /app api-py python -m scripts.admin.users reset-link "$1" ${link_flags[@]+"${link_flags[@]}"}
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
            dc run --rm --no-deps -T -w /app api-py python -m scripts.admin.users list "${filter[@]}"
            ;;
        disable | enable | sessions-revoke)
            shift
            if (($# != 1)); then
                log_error "${sub} takes one email; $usage"; return 2
            fi
            dc run --rm --no-deps -T -w /app api-py python -m scripts.admin.users "$sub" "$1"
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
    dc run --rm --no-deps -T -w /app -v "${PROJECT_DIR}/secrets/service_keys:/out" api-py \
        python -m scripts.admin.service_keys --out-dir /out "${flags[@]}"
    log_info "restart the services that read a changed key: ./openprocessor restart <service>"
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
    dc run --rm --no-deps -T -w /app api-py python -m scripts.purge_text_data "${flags[@]}"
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

# identity-text purge --project SLUG [--dry-run | --yes]: forwards the project and the flag to the
# purge script, which removes every stored reading of text on objects (plates and the like) of that
# project through the job identity_text_purge (the library workers must be running). The project's own
# mode decides: the script and the job refuse unless the project's effective mode is off (its policy row
# is in the database, so every container sees a change at once) and an active region profile marks
# identity text. No deployment-wide setting is needed: one project can be purged while others stay raw.
cmd_identity_text() {
    local usage="usage: openprocessor identity-text purge --project SLUG [--dry-run | --yes]"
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
    dc run --rm --no-deps -T -w /app api-py python -m scripts.purge_identity_text "${flags[@]}"
}

cmd_export() {
    local model="${1:-all}"

    load_export_lib
    OP_FACES_ENABLED="$(_env_value OP_FACES_ENABLED)"
    export OP_FACES_ENABLED

    case "$model" in
        all)
            export_all_models
            ;;
        essential)
            export_essential_models
            ;;
        status)
            check_exported_models
            ;;
        *)
            export_model "$model"
            ;;
    esac
}

cmd_download() {
    local target="${1:-all}"

    load_download_lib

    case "$target" in
        all)
            download_all_models
            ;;
        essential)
            download_essential_models
            ;;
        ocr | paddleocr)
            download_paddleocr_models
            ;;
        status)
            check_downloaded_models
            ;;
        *)
            download_model "$target"
            ;;
    esac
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
CURATION_SERVICES="curation-detection-worker curation-vlm-worker curation-auto-label-worker curation-assist-loop-worker curation-evaluator"

cmd_curation() {
    local subcommand="${1:-status}"
    shift 2> /dev/null || true

    cd "$PROJECT_DIR"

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
                curation-auto-label-worker curation-assist-loop-worker
            ;;
        status)
            dc --profile curation ps \
                curation-detection-worker curation-vlm-worker \
                curation-auto-label-worker curation-assist-loop-worker curation-evaluator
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

    # Pull latest images
    log_info "Pulling latest Docker images..."
    dc pull

    # Rebuild if needed
    log_info "Rebuilding containers..."
    dc build
    # The one-shot export image sits in the `setup` profile, which a plain build skips.
    dc --profile setup build model-export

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
  health              Check API health endpoint

Model Commands:
  models [status]     List Triton models and their state
  models install [--only GROUP] [--build-target default|small] [--workspace GB] [--yes]
                      Export/load model groups (skips up-to-date ones)
  models repair       Same as install: re-runs failed or missing groups
  export <model>      Export model to TensorRT
                      Options: yolo, scrfd, arcface, clip-image, clip-text, ocr, all, essential, status
  download <model>    Download model
                      Options: all, essential, ocr, status, <model-name>

Configuration:
  profile [name]      Show/switch GPU profile
                      Options: minimal, small, standard, full
  footprint [show]    Show the install's footprint (tiny, small or standard), its layout and the
                      values in force
  footprint set auto|tiny|small|standard
                      Change the footprint: re-runs this install's installer, which checks the host
                      against the footprint's floors (exit 4 below them, unless --force), rewrites
                      its values in .env and restarts the services;
                      refused while a training, probe or bake-off run holds the GPUs

Testing:
  test [type]         Run tests
                      Options: quick (default), full, visual

Face data (OP_FACES_ENABLED):
  faces purge [--dry-run] [--yes]
                      Report (default, or --dry-run) or delete (--yes) every stored face
                      record, person id and name; --yes needs OP_FACES_ENABLED=false first
                      (the library workers must be running)

Recognized text:
  ocr purge [--dry-run] [--yes]
                      Report (default, or --dry-run) or delete (--yes) every recognized text
                      line of every project (the library workers must be running)

Place names (the library's places and map):
  places install [--force]
                      Fetch the GeoNames place names (CC BY 4.0) and load them; a loaded data
                      set is left alone unless --force. The installer runs this once.

Text on objects (OP_IDENTITY_TEXT_MAX_MODE):
  identity-text purge --project SLUG [--dry-run | --yes]
                      Report (default, or --dry-run) or remove (--yes) every stored reading of
                      text on objects of one project; --yes needs that project's mode off and,
                      in a workspace, an active region profile that marks identity text (the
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
  gpu plan              Show the GPU placement from .env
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
            _config_storage_line
            _config_upload_line
            # Redact every token/key/secret/password/credential/auth value, with or
            # without a leading `export`.
            sed -E 's/^([[:space:]]*(export[[:space:]]+)?[A-Z0-9_]*(TOKEN|KEY|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH)[A-Z0-9_]*)=.*/\1=***/' "$env_file"
            ;;
        *)
            log_error "unknown config subcommand: $sub"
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
