#!/bin/bash
# compose_files.sh - the one list of compose files an install is run with.
#
# `docker compose -f A -f B` merges the files in order and the later one wins (Docker docs, "Merge
# Compose files": https://docs.docker.com/compose/how-tos/multiple-compose-files/merge/), and a file
# that is left out is silently not part of the project. The deploy CLI (`openprocessor`), the
# installer (`setup-openprocessor.sh`) and `scripts/setup.sh` all call compose_file_args, so a
# postgres the installer starts for the pre-upgrade dump sits on the same volume (or OP_DATA_DIR)
# the CLI uses. Pair the result with `--project-directory DIR` (Docker docs, "docker compose":
# https://docs.docker.com/reference/cli/docker/compose/) so relative paths resolve against DIR.
# Every overlay is read from DIR itself, so the list follows the files of the install being acted on.

[[ -n "${_COMPOSE_FILES_SH_LOADED:-}" ]] && return 0
_COMPOSE_FILES_SH_LOADED=1

# shellcheck source=model_groups.sh
source "$(dirname "${BASH_SOURCE[0]}")/model_groups.sh"

# compose_env_value ENV_FILE KEY: the last value of KEY in the file (exact key match), else empty.
compose_env_value() {
    [[ -f "$1" ]] || return 0
    awk -v k="$2" '{ i = index($0, "=") } i > 1 && substr($0, 1, i - 1) == k { v = substr($0, i + 1) } END { print v }' "$1"
}

# compose_inactive_encoder_models DIR: the models of the embedding family OP_CORE_ENCODER does not name, as a
# space separated list, for an install that has no OP_MODEL_PRELOAD of its own. With encoder pe (the default) they
# are the MobileCLIP models; with mobileclip they are the PE models, which stay when workspaces need them (the
# curation tier is installed, or the install has no recorded tiers, as in src/services/models/model_readiness.py).
# An OP_CORE_ENCODER that is neither prints nothing (the API refuses to start with it).
compose_inactive_encoder_models() {
    local dir="$1" tiers
    case "$(compose_setting "$dir" OP_CORE_ENCODER | tr '[:upper:]' '[:lower:]')" in
        '' | pe) model_setup_group_models mobileclip ;;
        mobileclip)
            tiers="$(compose_setting "$dir" OP_TIERS)"
            [[ -z "$tiers" || ",${tiers// /}," == *,curation,* ]] || model_setup_group_models pe
            ;;
        *) ;;
    esac
}

# The default models whose weights the project does not publish: the user supplies them, and an install
# that did not has the model's config in its repository but no weights. The engine refuses to start with a
# preloaded model it cannot load, so such a model is left out of the preload list (its feature then reports
# itself unavailable, src/services/system_capabilities.py). Every other default model is published, and its
# weights missing must stop the engine loudly.
COMPOSE_USER_SUPPLIED_MODELS=(identity_text_detector)

# compose_unsupplied_models DIR: the user-supplied models whose folder in DIR/models has a config and no
# version folder with weights, as a space separated list.
compose_unsupplied_models() {
    local dir="$1" model
    for model in "${COMPOSE_USER_SUPPLIED_MODELS[@]}"; do
        [[ -f "$dir/models/$model/config.pbtxt" && ! -s "$dir/models/$model/1/model.safetensors" ]] && printf '%s ' "$model"
    done
    return 0
}

# compose_model_preload DIR: the OP_MODEL_PRELOAD value an install needs when neither its .env nor the
# shell sets one: docker-compose.yml's default list without the models the install never calls. Those are the
# face models with faces off (OP_FACES_ENABLED=false) and the models of the embedding family OP_CORE_ENCODER
# does not name (compose_inactive_encoder_models): the active family stays resident and the other loads through
# the engine's repository calls when a call needs it (src/clients/model_residency.py, inactive_encoder_models),
# so its models no longer hold card memory all day.
# It prints nothing when no model is left out and the compose default applies as written. The default list is
# read from docker-compose.yml itself, so the file stays the one place that names it (a compose file that has
# no such default prints nothing).
compose_model_preload() {
    local dir="$1" env_file="$1/.env" list left_out="" name
    local -a names=() kept=()
    [[ -z "${OP_MODEL_PRELOAD:-}" && -z "$(compose_env_value "$env_file" OP_MODEL_PRELOAD)" ]] || return 0
    case "$(compose_env_value "$env_file" OP_FACES_ENABLED | tr '[:upper:]' '[:lower:]')" in
        0 | false | no | off) left_out+=" $(model_setup_group_models faces)" ;;
        *) ;;
    esac
    left_out+=" $(compose_inactive_encoder_models "$dir")"
    left_out+=" $(compose_unsupplied_models "$dir")"
    list="$(sed -n -E 's/^ *- OP_FRAME_ENGINE_PRELOAD=\$\{OP_MODEL_PRELOAD:-([^}]*)\}$/\1/p' "$dir/docker-compose.yml" 2> /dev/null)"
    [[ -n "$list" ]] || return 0
    left_out+=" "
    IFS=',' read -ra names <<< "$list"
    for name in "${names[@]}"; do
        [[ "$left_out" == *" ${name} "* ]] || kept+=("$name")
    done
    ((${#kept[@]} < ${#names[@]})) || return 0
    (
        IFS=','
        echo "${kept[*]}"
    )
}

# compose_setting DIR KEY: the value of KEY from the shell, else from DIR/.env, else empty (Compose's own
# order: the shell wins over .env).
compose_setting() {
    local value="${!2:-}"
    [[ -n "$value" ]] || value="$(compose_env_value "$1/.env" "$2")"
    printf '%s\n' "$value"
}

# compose_home_footprint DIR: succeeds when the install at DIR runs the home layout (OP_FOOTPRINT tiny or
# small, docker-compose.home.yml).
compose_home_footprint() {
    case "$(compose_setting "$1" OP_FOOTPRINT | tr '[:upper:]' '[:lower:]')" in
        tiny | small) [[ -f "$1/docker-compose.home.yml" ]] ;;
        *) return 1 ;;
    esac
}

# compose_home_curation_queues DIR: the queues the home `worker` consumes besides the core ones, as a comma
# list: the curation tier's three when COMPOSE_PROFILES holds `curation` (the tier whose workers it
# replaces), else nothing. The overlay appends it to -Q (docker-compose.home.yml, OP_HOME_CURATION_QUEUES).
compose_home_curation_queues() {
    case ",$(compose_setting "$1" COMPOSE_PROFILES)," in
        *,curation,*) echo 'cluster,autolabel,assist_loop' ;;
    esac
}

# compose_file_args DIR: sets the array COMPOSE_FILE_ARGS to the -f list for the install or checkout
# at DIR, in merge order: the base file, the dev overlay in a checkout (src/main.py exists), the home
# layout on a tiny or small footprint, then the overlays that DIR/.env switches on, then the user's own
# docker-compose.local.yml last so it wins.
# It also exports OP_MODEL_PRELOAD when compose_model_preload has a value (the shell wins over .env
# in Compose's interpolation, which is why a value no overlay carries can reach the engine), and
# OP_HOME_CURATION_QUEUES the same way on the home layout.
compose_file_args() {
    local dir="$1" env_file="$1/.env" preload queues
    COMPOSE_FILE_ARGS=(-f "$dir/docker-compose.yml")
    if [[ -f "$dir/src/main.py" ]]; then
        COMPOSE_FILE_ARGS+=(-f "$dir/docker-compose.dev.yml")
    fi
    # A value this function exported earlier is not the user's: drop it, so a changed .env is read afresh.
    if [[ -n "${_COMPOSE_PRELOAD_DERIVED:-}" && "${OP_MODEL_PRELOAD:-}" == "$_COMPOSE_PRELOAD_DERIVED" ]]; then
        unset OP_MODEL_PRELOAD _COMPOSE_PRELOAD_DERIVED
    fi
    preload="$(compose_model_preload "$dir")"
    if [[ -n "$preload" ]]; then
        export OP_MODEL_PRELOAD="$preload"
        _COMPOSE_PRELOAD_DERIVED="$preload"
    fi
    # The home layout: two merged Celery workers instead of one container per queue.
    if [[ -n "${_COMPOSE_HOME_QUEUES_DERIVED:-}" && "${OP_HOME_CURATION_QUEUES:-}" == "$_COMPOSE_HOME_QUEUES_DERIVED" ]]; then
        unset OP_HOME_CURATION_QUEUES _COMPOSE_HOME_QUEUES_DERIVED
    fi
    if compose_home_footprint "$dir"; then
        COMPOSE_FILE_ARGS+=(-f "$dir/docker-compose.home.yml")
        queues="$(compose_home_curation_queues "$dir")"
        if [[ -n "$queues" && -z "${OP_HOME_CURATION_QUEUES:-}" ]]; then
            export OP_HOME_CURATION_QUEUES="$queues"
            _COMPOSE_HOME_QUEUES_DERIVED="$queues"
        fi
    fi
    # The database, search and queue data under OP_DATA_DIR (an SSD directory) instead of named volumes.
    if [[ -f "$dir/docker-compose.data-dir.yml" && -n "$(compose_env_value "$env_file" OP_DATA_DIR)" ]]; then
        COMPOSE_FILE_ARGS+=(-f "$dir/docker-compose.data-dir.yml")
    fi
    # The home worker's view of the Postgres folder, from the data directory (the base file's named volume stays empty there).
    if compose_home_footprint "$dir" && [[ -f "$dir/docker-compose.home-data-dir.yml" && -n "$(compose_env_value "$env_file" OP_DATA_DIR)" ]]; then
        COMPOSE_FILE_ARGS+=(-f "$dir/docker-compose.home-data-dir.yml")
    fi
    # The NAS backup place: backup-worker (and the home layout's merged `worker`) mount OP_BACKUP_NAS_DIR at
    # /backup/nas. The start checks that the folder is a mounted share (scripts/lib/backup_nas.sh).
    if [[ -f "$dir/docker-compose.backup-nas.yml" && -n "$(compose_env_value "$env_file" OP_BACKUP_NAS_DIR)" ]]; then
        COMPOSE_FILE_ARGS+=(-f "$dir/docker-compose.backup-nas.yml")
        if compose_home_footprint "$dir" && [[ -f "$dir/docker-compose.home-backup-nas.yml" ]]; then
            COMPOSE_FILE_ARGS+=(-f "$dir/docker-compose.home-backup-nas.yml")
        fi
    fi
    # The extra source roots of OP_SOURCE_EXTRA_ROOTS, mounted into every service that reads sources
    # (generated by scripts/lib/source_roots.sh).
    if [[ -f "$dir/docker-compose.source-roots.yml" ]]; then
        COMPOSE_FILE_ARGS+=(-f "$dir/docker-compose.source-roots.yml")
    fi
    # Quarantine (OP_QUARANTINE_OVERLAY=true): the front may write to the source folder it names so
    # emptying the trash moves originals to .op-quarantine/ (docs/CURATION.md "Quarantine").
    case "$(compose_env_value "$env_file" OP_QUARANTINE_OVERLAY | tr '[:upper:]' '[:lower:]')" in
        1 | true | yes | on)
            if [[ -f "$dir/docker-compose.quarantine.yml" ]]; then
                COMPOSE_FILE_ARGS+=(-f "$dir/docker-compose.quarantine.yml")
            fi
            ;;
    esac
    # The user's own overrides (extra bind mounts, a second source root). docker-compose.override.yml
    # is not read: the file name is yours.
    if [[ -f "$dir/docker-compose.local.yml" ]]; then
        COMPOSE_FILE_ARGS+=(-f "$dir/docker-compose.local.yml")
    fi
}

# compose_args_run_up ARGS...: succeeds when the compose subcommand in ARGS (after the global flags and
# `--profile X`) is `up`, the call that creates or recreates containers.
compose_args_run_up() {
    while (($# > 0)); do
        case "$1" in
            --profile) shift 2 ;;
            -*) shift ;;
            up) return 0 ;;
            *) return 1 ;;
        esac
    done
    return 1
}

# compose_remove_leftovers PROJECT: remove the half-renamed containers an interrupted `up` left behind.
# Compose builds the replacement of a changed container under `<12 hex of the old id>_<project>-<service>-<n>`,
# removes the old one and only then renames the replacement; an interrupt in between leaves that container
# in state `created` and the next `up` fails with "container ... has no healthcheck configured"
# (https://github.com/agent-CI-Infra/bot/issues/264 describes the sequence). Only this project's
# containers (label), in state `created` (never started), whose name has the hex prefix are removed;
# `docker rm` without -f also refuses a running one.
compose_remove_leftovers() {
    local project="$1" name
    local -a left=()
    while IFS= read -r name; do
        [[ "$name" =~ ^[0-9a-f]{12}_${project}- ]] && left+=("$name")
    done < <(docker ps -a --filter "label=com.docker.compose.project=${project}" --filter status=created \
        --format '{{.Names}}' 2> /dev/null || true)
    ((${#left[@]})) || return 0
    printf 'removing %d container(s) an interrupted start left half-created: %s\n' "${#left[@]}" "${left[*]}" >&2
    docker rm "${left[@]}" > /dev/null
}
