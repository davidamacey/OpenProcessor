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
# The tracked overlays live in DIR/deploy/compose; the base file, the generated source-roots file and the
# user's docker-compose.local.yml stay in DIR. Compose resolves relative paths against the first -f file
# (the base file, which stays in DIR) or --project-directory, never against an overlay's own folder
# (Docker docs, "Merge Compose files": https://docs.docker.com/compose/how-tos/multiple-compose-files/merge/).

[[ -n "${_COMPOSE_FILES_SH_LOADED:-}" ]] && return 0
_COMPOSE_FILES_SH_LOADED=1

# The library directory by expansion: no `dirname` process per sourced file (a bare name has no slash).
_COMPOSE_FILES_SH_DIR="${BASH_SOURCE[0]}"
[[ "$_COMPOSE_FILES_SH_DIR" == */* ]] && _COMPOSE_FILES_SH_DIR="${_COMPOSE_FILES_SH_DIR%/*}" || _COMPOSE_FILES_SH_DIR=.
# shellcheck source=model_groups.sh
source "${_COMPOSE_FILES_SH_DIR}/model_groups.sh"
# shellcheck source=footprint.sh
source "${_COMPOSE_FILES_SH_DIR}/footprint.sh"
# shellcheck source=env_generator.sh
source "${_COMPOSE_FILES_SH_DIR}/env_generator.sh"

COMPOSE_OVERLAY_DIR=deploy/compose

# compose_overlay DIR NAME: the path of the tracked overlay docker-compose.NAME.yml of the install at DIR.
# The installer sets COMPOSE_OVERLAY_DIR empty for an install of a release that kept them beside the base file.
compose_overlay() {
    printf '%s/docker-compose.%s.yml\n' "$1${COMPOSE_OVERLAY_DIR:+/$COMPOSE_OVERLAY_DIR}" "$2"
}

# _compose_env_sources ENV_FILE: sets COMPOSE_ENV_SOURCES to the files compose_env_lookup reads, in order. For the .env
# of an install the installer's computed values (.install/managed.env beside it) come first and .env wins, the order
# of `docker compose --env-file managed --env-file .env`
# (https://docs.docker.com/compose/how-tos/environment-variables/set-environment-variables/).
_compose_env_sources() {
    COMPOSE_ENV_SOURCES=()
    if [[ "${1##*/}" == .env && -f "${1%/*}/.install/managed.env" ]]; then
        COMPOSE_ENV_SOURCES+=("${1%/*}/.install/managed.env")
    fi
    [[ ! -f "$1" ]] || COMPOSE_ENV_SOURCES+=("$1")
}

# The keys one compose_file_args call reads from DIR/.env (compose_setting and compose_env_value). They are read by one
# awk when the call starts (_compose_cache_load) and answered from memory until it returns, so the call costs one
# process, not one per setting.
COMPOSE_SETTING_KEYS="OP_MODEL_PRELOAD OP_TIERS OP_CORE_ENCODER OP_MODEL_ON_DEMAND OP_FACES_ENABLED OP_LAYOUT OP_FOOTPRINT COMPOSE_PROFILES OP_DATA_DIR OP_BACKUP_NAS_DIR OP_DB_POOLER OP_QUARANTINE_OVERLAY"
declare -gA _COMPOSE_CACHE=()
_COMPOSE_CACHE_ENV=""

# _compose_cache_load DIR: read COMPOSE_SETTING_KEYS of DIR/.env (over its managed.env) once.
_compose_cache_load() {
    _COMPOSE_CACHE=()
    _COMPOSE_CACHE_ENV="$1/.env"
    _compose_env_sources "$_COMPOSE_CACHE_ENV"
    ((${#COMPOSE_ENV_SOURCES[@]} == 0)) || env_get_keys _COMPOSE_CACHE "$COMPOSE_SETTING_KEYS" "${COMPOSE_ENV_SOURCES[@]}"
}

# _compose_cache_clear: a value changed between two calls (the installer writes .env between `dc` calls) is read afresh.
_compose_cache_clear() {
    _COMPOSE_CACHE=()
    _COMPOSE_CACHE_ENV=""
}

# compose_env_lookup ENV_FILE KEY: the last value of KEY (exact key match), status 1 when no file sets it. For the
# .env of an install the installer's computed values are read first and .env wins (_compose_env_sources). While a
# compose_file_args call runs, the keys of COMPOSE_SETTING_KEYS of that call's .env come from the one read it made.
compose_env_lookup() {
    if [[ -n "$_COMPOSE_CACHE_ENV" && "$1" == "$_COMPOSE_CACHE_ENV" && " $COMPOSE_SETTING_KEYS " == *" $2 "* ]]; then
        [[ -v _COMPOSE_CACHE[$2] ]] || return 1
        printf '%s\n' "${_COMPOSE_CACHE[$2]}"
        return 0
    fi
    _compose_env_sources "$1"
    ((${#COMPOSE_ENV_SOURCES[@]} > 0)) || return 1
    awk -v k="$2" '{ i = index($0, "=") } i > 1 && substr($0, 1, i - 1) == k { v = substr($0, i + 1); f = 1 } END { if (f) print v; exit !f }' "${COMPOSE_ENV_SOURCES[@]}"
}

# compose_env_value ENV_FILE KEY: compose_env_lookup, printing nothing when no file sets KEY.
compose_env_value() {
    compose_env_lookup "$@" || true
}

# compose_env_file_args DIR: sets COMPOSE_ENV_FILE_ARGS to the --env-file options of the install at DIR, the
# installer's computed values first and .env second (the later file wins), each when it exists. Pair the result with
# `--project-directory DIR`, as the compose file list.
compose_env_file_args() {
    COMPOSE_ENV_FILE_ARGS=()
    [[ ! -f "$1/.install/managed.env" ]] || COMPOSE_ENV_FILE_ARGS+=(--env-file "$1/.install/managed.env")
    [[ ! -f "$1/.env" ]] || COMPOSE_ENV_FILE_ARGS+=(--env-file "$1/.env")
}

# compose_inactive_encoder_models DIR: the models of the embedding family OP_CORE_ENCODER does not name, as a
# space separated list, for an install that has no OP_MODEL_PRELOAD of its own. With encoder pe (the default) they
# are the MobileCLIP models; with mobileclip they are the PE models, which stay when workspaces need them (the
# curation tier is installed, or the install has no recorded tiers, as in src/services/models/model_readiness.py).
# An OP_CORE_ENCODER that is neither prints nothing (the API refuses to start with it).
compose_inactive_encoder_models() {
    local dir="$1" tiers encoder
    encoder="$(compose_setting "$dir" OP_CORE_ENCODER)"
    case "${encoder,,}" in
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
COMPOSE_USER_SUPPLIED_MODELS=(plate_detector)

# compose_unsupplied_models DIR: the user-supplied models whose folder in DIR/models has a config and no
# version folder with weights, as a space separated list.
compose_unsupplied_models() {
    local dir="$1" model
    for model in "${COMPOSE_USER_SUPPLIED_MODELS[@]}"; do
        [[ -f "$dir/models/$model/config.pbtxt" && ! -s "$dir/models/$model/1/model.safetensors" ]] && printf '%s ' "$model"
    done
    return 0
}

# compose_preload_default DIR: the frame-engine preload list docker-compose.yml names as its default (the
# OP_MODEL_PRELOAD fallback), comma separated; empty when the file has none.
compose_preload_default() {
    sed -n -E 's/^ *- OP_FRAME_ENGINE_PRELOAD=\$\{OP_MODEL_PRELOAD:-([^}]*)\}$/\1/p' "$1/docker-compose.yml" 2> /dev/null
}

# compose_library_text_model DIR: the text tower of the embedding family OP_CORE_ENCODER names (the default,
# pe, or mobileclip); nothing for an encoder that is neither (the API refuses to start with it).
compose_library_text_model() {
    local encoder
    encoder="$(compose_setting "$1" OP_CORE_ENCODER)"
    case "${encoder,,}" in
        '' | pe) echo pe_text_encoder ;;
        mobileclip) echo mobileclip2_s2_text_encoder ;;
        *) ;;
    esac
}

# compose_library_preload DIR: the preload list of an install without the curation tier whose models load on demand
# (OP_MODEL_ON_DEMAND=true, which the installer writes with the tiers): the active encoder's text tower alone, so a
# search answers at once and every other model takes card memory only while a stage that needs it runs
# (docs/design/v080_rust/19_library_gpu_memory_plan.md). Prints nothing when the install records no tiers, has the
# curation tier, or does not load on demand: a model that is neither preloaded nor loadable on demand would be
# refused on its first call, so those installs keep the list compose_model_preload derives.
compose_library_preload() {
    local dir="$1" model on_demand
    tiers_lack_curation "$(compose_setting "$dir" OP_TIERS)" || return 0
    on_demand="$(compose_setting "$dir" OP_MODEL_ON_DEMAND)"
    on_demand="${on_demand,,}"
    [[ "$on_demand" == true || "$on_demand" == 1 || "$on_demand" == yes || "$on_demand" == on ]] || return 0
    model="$(compose_library_text_model "$dir")"
    [[ -n "$model" && ",$(compose_preload_default "$dir")," == *",${model},"* ]] && echo "$model"
    return 0
}

# compose_model_preload DIR: the OP_MODEL_PRELOAD value an install needs when neither its .env nor the
# shell sets one: docker-compose.yml's default list without the models the install never calls. An install
# without the curation tier that loads on demand gets the text tower alone (compose_library_preload). Those are the
# face models with faces off (OP_FACES_ENABLED=false) and the models of the embedding family OP_CORE_ENCODER
# does not name (compose_inactive_encoder_models): the active family stays resident and the other loads through
# the engine's repository calls when a call needs it (src/clients/model_residency.py, inactive_encoder_models),
# so its models no longer hold card memory all day.
# It prints nothing when no model is left out and the compose default applies as written. The default list is
# read from docker-compose.yml itself, so the file stays the one place that names it (a compose file that has
# no such default prints nothing).
compose_model_preload() {
    local dir="$1" env_file="$1/.env" list left_out="" name faces
    local -a names=() kept=()
    [[ -z "${OP_MODEL_PRELOAD:-}" && -z "$(compose_env_value "$env_file" OP_MODEL_PRELOAD)" ]] || return 0
    list="$(compose_library_preload "$dir")"
    [[ -z "$list" ]] || {
        echo "$list"; return 0
    }
    faces="$(compose_setting "$dir" OP_FACES_ENABLED)"
    case "${faces,,}" in
        0 | false | no | off) left_out+=" $(model_setup_group_models faces)" ;;
        *) ;;
    esac
    left_out+=" $(compose_inactive_encoder_models "$dir")"
    left_out+=" $(compose_unsupplied_models "$dir")"
    list="$(compose_preload_default "$dir")"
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

# compose_setting DIR KEY: the value of KEY from the shell, else from DIR/.env over DIR/.install/managed.env, else
# empty (Compose's own order: the shell wins over the files, .env over the installer's file).
compose_setting() {
    local value="${!2:-}"
    [[ -n "$value" ]] || value="$(compose_env_value "$1/.env" "$2")"
    printf '%s\n' "$value"
}

# compose_layout DIR: the layout of the install at DIR: OP_LAYOUT (shell, else .env), else the one its OP_FOOTPRINT
# implies (an install made before layouts existed keeps its shape: tiny and small are home, standard is scale).
compose_layout() {
    local layout footprint
    layout="$(compose_setting "$1" OP_LAYOUT)"
    layout="${layout,,}"
    if [[ -z "$layout" ]]; then
        footprint="$(compose_setting "$1" OP_FOOTPRINT)"
        footprint="${footprint,,}"
        layout="$(layout_for_footprint "${footprint:-standard}" 2> /dev/null || echo scale)"
    fi
    echo "$layout"
}

# compose_home_layout DIR: succeeds when the install at DIR runs the home layout: one combined `api` container
# (deploy/compose/docker-compose.home.yml), selected by OP_LAYOUT.
compose_home_layout() {
    [[ "$(compose_layout "$1")" == home && -f "$(compose_overlay "$1" home)" ]]
}

# compose_python_service DIR: the service that runs the Python API: `api` on home (the combined container), `api-py`
# on scale. Naming a service on a command line activates its profile (Compose "Using profiles",
# https://docs.docker.com/compose/how-tos/profiles/), so a literal `api-py` on home would start a second, split
# copy of the API next to the combined one. Every command that addresses the Python API goes through
# these helpers; tests/installer/test_no_literal_layout_services.py guards the callers.
compose_python_service() {
    if compose_home_layout "$1"; then echo api; else echo api-py; fi
}

# dc_py_exec DIR ARGS...: `dc exec -T` in the Python API's service. Needs dc() of the caller.
dc_py_exec() {
    local dir="$1"
    shift
    dc exec -T "$(compose_python_service "$dir")" "$@"
}

# dc_py_run DIR [RUN OPTIONS...] -- COMMAND...: a one-off `dc run --rm --no-deps -T -w /app` of COMMAND in the Python
# API's image. On home the service's entrypoint is the supervisor (/init), which would start a second front, workers
# and beat and run the command as its CMD; `--entrypoint ''` makes the container run the command alone
# (`docker compose run --entrypoint`, https://docs.docker.com/reference/cli/docker/compose/run/). Needs dc().
dc_py_run() {
    local dir="$1"
    shift
    local -a opts=()
    while (($# > 0)) && [[ "$1" != -- ]]; do
        opts+=("$1")
        shift
    done
    (($# > 0)) || return 2
    shift
    if compose_home_layout "$dir"; then
        opts+=(--entrypoint '')
    fi
    dc run --rm --no-deps -T -w /app "${opts[@]}" "$(compose_python_service "$dir")" "$@"
}

# compose_home_curation DIR: prints 1 when the curation tier is on (COMPOSE_PROFILES holds `curation`), else nothing. The
# combined container's curation members and the curation queues of its bulk worker follow it
# (deploy/compose/docker-compose.home.yml, OP_HOME_CURATION). Nothing reads OP_TIERS for this: an empty OP_TIERS means every tier.
compose_home_curation() {
    case ",$(compose_setting "$1" COMPOSE_PROFILES)," in
        *,curation,*) echo 1 ;;
    esac
}

# compose_stop_inactive DIR: stop and remove the containers of the project that run a service the install's file
# list no longer starts because of its LAYOUT. A start with `up -d --remove-orphans` removes the containers of
# services no file defines any more (the old home `worker` and `worker-fast`), and does not stop a running service
# whose profile became inactive: after the home overlay moves `api-py`, `jobs-beat` and the curation workers into
# the profile `split-app`, they would keep running beside the combined `api` (two containers answering the name
# `api-py`, the old beat holding the beat lock). So, before every such start: the services the layout profiles
# add (`--profile split-app --profile split-workers config --services`) minus the active ones
# (`config --services`), that have a container (`docker ps -a` with the compose service label), are stopped and
# removed. A service of another profile (flower, segmenter, evaluator, monitoring) is not a layout service and is
# never touched. Needs dc(), log_info() and OP_PROJECT from the caller; non-zero when compose or docker cannot answer.
# Docs: https://docs.docker.com/reference/cli/docker/compose/config/ , https://docs.docker.com/compose/how-tos/profiles/
# (naming a service on the command line enables its profile, which is why stop and rm can address them),
# https://docs.docker.com/reference/cli/docker/compose/stop/ , https://docs.docker.com/reference/cli/docker/compose/rm/
compose_stop_inactive() {
    local layout_only running svc
    local -a stale=()
    layout_only="$(compose_layout_only_services)" || return 1
    running="$(docker ps -a --filter "label=com.docker.compose.project=${OP_PROJECT:?OP_PROJECT not set}" \
        --format '{{.Label "com.docker.compose.service"}}')" || return 1
    while IFS= read -r svc; do
        [[ -n "$svc" ]] || continue
        grep -qxF -- "$svc" <<< "$running" || continue
        [[ " ${stale[*]:-} " == *" ${svc} "* ]] || stale+=("$svc")
    done <<< "$layout_only"
    ((${#stale[@]})) || return 0
    log_info "the ${OP_PROJECT} project still runs services this layout does not start (${stale[*]}); stopping and removing them first"
    dc stop "${stale[@]}" || return 1
    dc rm -f "${stale[@]}"
}

# compose_layout_only_services: the services only the layout profiles add and the file list does not start:
# `--profile split-app --profile split-workers config --services` minus `config --services`. Needs dc().
compose_layout_only_services() {
    local active with_layout svc
    active="$(dc config --services)" || return 1
    with_layout="$(dc --profile split-app --profile split-workers config --services)" || return 1
    while IFS= read -r svc; do
        [[ -n "$svc" ]] || continue
        grep -qxF -- "$svc" <<< "$active" || echo "$svc"
    done <<< "$with_layout"
}

# The processes of the combined container on home, by their s6 service names (plan 07 section 3.1; the folder names
# under docker/app/s6-rc.d/). `reload MEMBER` restarts one of them inside the container.
COMPOSE_HOME_MEMBERS=(front api-py worker worker-fast beat curation-detection curation-vlm)

# compose_service_for DIR NAME: the compose service to act on for NAME. On home a name that is a member of the
# combined container (a process of COMPOSE_HOME_MEMBERS, or a split service the layout profiles keep out of the file
# list, e.g. a one-queue worker) is `api`: restarting any of them recreates the container. Otherwise NAME.
compose_service_for() {
    local dir="$1" name="$2" svc
    compose_home_layout "$dir" || {
        echo "$name"
        return 0
    }
    [[ "$name" != api ]] || {
        echo api
        return 0
    }
    for svc in "${COMPOSE_HOME_MEMBERS[@]}"; do
        [[ "$svc" != "$name" ]] || {
            echo api
            return 0
        }
    done
    # captured first: under `set -o pipefail` a `grep -q` that stops reading would fail its writer with SIGPIPE
    local split
    split="$(compose_layout_only_services)" || return 1
    if grep -qxF -- "$name" <<< "$split"; then echo api; else echo "$name"; fi
}

# compose_app_services DIR: the services that run the app image or the front, for a pull or a build: `api` on home (the
# combined container), `api` and `api-py` on scale (the front image and the Python API image).
compose_app_services() {
    if compose_home_layout "$1"; then echo api; else echo "api api-py"; fi
}

# compose_reload_members DIR MEMBER...: restart the named processes of the combined container with
# `s6-svc -r` (a restart, not a recreate: it applies code edits, never a changed .env key or mount). The s6 tools live
# in /command, which is not on the image's PATH. Refuses a name that is not a member. Needs dc().
compose_reload_members() {
    local dir="$1" member known svc
    shift
    for member in "$@"; do
        known=0
        for svc in "${COMPOSE_HOME_MEMBERS[@]}"; do [[ "$svc" == "$member" ]] && known=1; done
        ((known)) || {
            log_error "${member} is not a member of the combined api container (${COMPOSE_HOME_MEMBERS[*]})"
            return 2
        }
        dc exec -T "$(compose_python_service "$dir")" /command/s6-svc -r "/run/service/${member}" || return 1
    done
}

# compose_file_args DIR: sets the array COMPOSE_FILE_ARGS to the -f list for the install or checkout
# at DIR, in merge order: the base file, the dev overlay in a checkout (src/main.py exists), the home
# layout (OP_LAYOUT) and in a checkout its dev twin, then the overlays that DIR/.env switches on (data dir,
# NAS backup place, PgBouncer, source roots, quarantine), then the user's own docker-compose.local.yml
# last so it wins.
# It also exports OP_MODEL_PRELOAD when compose_model_preload has a value (the shell wins over .env
# in Compose's interpolation, which is why a value no overlay carries can reach the engine), and
# OP_HOME_CURATION the same way on the home layout.
compose_file_args() {
    local rc=0
    _compose_cache_load "$1"
    _compose_file_args "$1" || rc=$?
    _compose_cache_clear
    return "$rc"
}

_compose_file_args() {
    local dir="$1" preload curation quarantine
    COMPOSE_FILE_ARGS=(-f "$dir/docker-compose.yml")
    if [[ -f "$dir/src/main.py" ]]; then
        COMPOSE_FILE_ARGS+=(-f "$(compose_overlay "$dir" dev)")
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
    # The home layout: one combined `api` container instead of one container per queue.
    if [[ -n "${_COMPOSE_HOME_CURATION_DERIVED:-}" && "${OP_HOME_CURATION:-}" == "$_COMPOSE_HOME_CURATION_DERIVED" ]]; then
        unset OP_HOME_CURATION _COMPOSE_HOME_CURATION_DERIVED
    fi
    if compose_home_layout "$dir"; then
        COMPOSE_FILE_ARGS+=(-f "$(compose_overlay "$dir" home)")
        if [[ -f "$dir/src/main.py" && -f "$(compose_overlay "$dir" home-dev)" ]]; then
            COMPOSE_FILE_ARGS+=(-f "$(compose_overlay "$dir" home-dev)")
        fi
        curation="$(compose_home_curation "$dir")"
        if [[ -n "$curation" && -z "${OP_HOME_CURATION:-}" ]]; then
            export OP_HOME_CURATION="$curation"
            _COMPOSE_HOME_CURATION_DERIVED="$curation"
        fi
    fi
    # The database, search and queue data under OP_DATA_DIR (an SSD directory) instead of named volumes.
    if [[ -f "$(compose_overlay "$dir" data-dir)" && -n "$(compose_setting "$dir" OP_DATA_DIR)" ]]; then
        COMPOSE_FILE_ARGS+=(-f "$(compose_overlay "$dir" data-dir)")
    fi
    # The NAS backup place: backup-worker mounts OP_BACKUP_NAS_DIR at /backup/nas on both layouts. The start
    # checks that the folder is a mounted share (scripts/lib/backup_nas.sh).
    if [[ -f "$(compose_overlay "$dir" backup-nas)" && -n "$(compose_setting "$dir" OP_BACKUP_NAS_DIR)" ]]; then
        COMPOSE_FILE_ARGS+=(-f "$(compose_overlay "$dir" backup-nas)")
    fi
    # PgBouncer in front of PostgreSQL (OP_DB_POOLER=pgbouncer): a scale-layout overlay, because the combined home
    # container talks to PostgreSQL directly and the overlay names the split services. A start that left it out
    # would remove `pgbouncer` as an orphan and recreate the services without the pooled settings, and an install
    # that does not ship the file (the bundle; it is checkout only) must refuse, not run without the pooler.
    if [[ "$(compose_setting "$dir" OP_DB_POOLER)" == pgbouncer ]] && ! compose_home_layout "$dir"; then
        if [[ ! -f "$(compose_overlay "$dir" pgbouncer)" ]]; then
            echo "OP_DB_POOLER=pgbouncer needs $(compose_overlay "$dir" pgbouncer), which this install does not ship: use a source checkout, or set OP_DB_POOLER=none" >&2
            return 1
        fi
        COMPOSE_FILE_ARGS+=(-f "$(compose_overlay "$dir" pgbouncer)")
    fi
    # The extra source roots of OP_SOURCE_EXTRA_ROOTS, mounted into every service that reads sources
    # (generated by scripts/lib/source_roots.sh).
    if [[ -f "$dir/docker-compose.source-roots.yml" ]]; then
        COMPOSE_FILE_ARGS+=(-f "$dir/docker-compose.source-roots.yml")
    fi
    # Quarantine (OP_QUARANTINE_OVERLAY=true): the front may write to the source folder it names so
    # emptying the trash moves originals to .op-quarantine/ (docs/CURATION.md "Quarantine").
    quarantine="$(compose_setting "$dir" OP_QUARANTINE_OVERLAY)"
    case "${quarantine,,}" in
        1 | true | yes | on)
            if [[ -f "$(compose_overlay "$dir" quarantine)" ]]; then
                COMPOSE_FILE_ARGS+=(-f "$(compose_overlay "$dir" quarantine)")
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
