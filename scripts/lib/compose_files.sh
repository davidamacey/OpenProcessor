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

# compose_env_value ENV_FILE KEY: the last value of KEY in the file (exact key match), else empty.
compose_env_value() {
    [[ -f "$1" ]] || return 0
    awk -v k="$2" '{ i = index($0, "=") } i > 1 && substr($0, 1, i - 1) == k { v = substr($0, i + 1) } END { print v }' "$1"
}

# compose_file_args DIR: sets the array COMPOSE_FILE_ARGS to the -f list for the install or checkout
# at DIR, in merge order: the base file, the dev overlay in a checkout (src/main.py exists), then the
# overlays that DIR/.env switches on, then the user's own docker-compose.local.yml last so it wins.
compose_file_args() {
    local dir="$1" env_file="$1/.env" faces
    COMPOSE_FILE_ARGS=(-f "$dir/docker-compose.yml")
    if [[ -f "$dir/src/main.py" ]]; then
        COMPOSE_FILE_ARGS+=(-f "$dir/docker-compose.dev.yml")
    fi
    # The opt-in ingest load profile (OP_LOAD_PROFILE=ingest): Triton preloads only the models photo
    # ingest calls.
    if [[ -f "$dir/docker-compose.ingest-focus.yml" && "$(compose_env_value "$env_file" OP_LOAD_PROFILE)" == "ingest" ]]; then
        COMPOSE_FILE_ARGS+=(-f "$dir/docker-compose.ingest-focus.yml")
    fi
    # Faces off (OP_FACES_ENABLED=false): Triton does not preload the face models. The ingest-focus
    # overlay already omits them and both replace `command`, so never add both.
    faces="$(compose_env_value "$env_file" OP_FACES_ENABLED | tr '[:upper:]' '[:lower:]')"
    case "$faces" in
        0|false|no|off)
            if [[ -f "$dir/docker-compose.faces-off.yml" && "$(compose_env_value "$env_file" OP_LOAD_PROFILE)" != "ingest" ]]; then
                COMPOSE_FILE_ARGS+=(-f "$dir/docker-compose.faces-off.yml")
            fi
            ;;
    esac
    # The database, search and queue data under OP_DATA_DIR (an SSD directory) instead of named volumes.
    if [[ -f "$dir/docker-compose.data-dir.yml" && -n "$(compose_env_value "$env_file" OP_DATA_DIR)" ]]; then
        COMPOSE_FILE_ARGS+=(-f "$dir/docker-compose.data-dir.yml")
    fi
    # One Triton server per card, written by the installer for a TRITON_GPU_ID that lists several.
    if [[ -f "$dir/docker-compose.triton-cards.yml" ]]; then
        COMPOSE_FILE_ARGS+=(-f "$dir/docker-compose.triton-cards.yml")
    fi
    # The user's own overrides (extra bind mounts, a second source root). docker-compose.override.yml
    # is not read: the file name is yours.
    if [[ -f "$dir/docker-compose.local.yml" ]]; then
        COMPOSE_FILE_ARGS+=(-f "$dir/docker-compose.local.yml")
    fi
}
