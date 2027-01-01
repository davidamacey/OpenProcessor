#!/bin/bash
# =============================================================================
# lost_files.sh - data exist, but a file that belongs to them is gone: stop
# =============================================================================
# The installer, `openprocessor start`, `backup init`, scripts/setup.sh and `make up` make .env and the files under
# secrets/ when they are not there. On a first install that is right. Beside data it is not: a new password does not
# open the old database, and a new .env no longer names the folder the data lie in (OP_DATA_DIR), so the library
# would start empty. lost_files_refuse runs before any of them writes, and never asks a question.
#
# Looked at: the four files whose loss a start does not repair.
#   .env                                       where the data lie, and the person's settings
#   secrets/postgres/super_password            the image reads it only when it makes the database
#                                              (https://hub.docker.com/_/postgres, "POSTGRES_PASSWORD")
#   secrets/library/token_key                  opens the stored sign-ins of connected calendars
#   secrets/backup/local/repository_password   opens the copies of the default backup place
#                                              (https://restic.readthedocs.io/en/stable/070_encryption.html)
# Not looked at, because their loss does not hide or lock data: the other database roles, the queue, Grafana, Flower and
# the engine's client secret are set again from a new file by a full start (src/db/roles.py, docker-compose.yml); the
# keys of a bucket, of the local S3 server, of a service or of another product are asked for by what uses them.
#
# Needs log_error and log_warn of the caller.

[[ -n "${_LOST_FILES_SH_LOADED:-}" ]] && return 0
_LOST_FILES_SH_LOADED=1

# _lost_env_value KEY FILE... -> the KEY line of the FILEs, the last one wins; empty when there is none
_lost_env_value() {
    local key="$1" file
    local -a files=()
    shift
    for file in "$@"; do [[ ! -f "$file" ]] || files+=("$file"); done
    ((${#files[@]})) || return 0
    awk -v k="$key" '{ i = index($0, "=") } i > 1 && substr($0, 1, i - 1) == k { v = substr($0, i + 1) } END { print v }' "${files[@]}"
}

# _lost_folder_in_use DIR -> 0 when DIR holds something, or cannot be read by this user (a container's folder)
_lost_folder_in_use() {
    [[ -d "$1" ]] || return 1
    [[ -r "$1" && -x "$1" ]] || return 0
    [[ -n "$(ls -A "$1" 2> /dev/null)" ]]
}

# _lost_file_line FILE TEXT -> one line of the list of lost files
_lost_file_line() {
    local note=""
    [[ ! -d "$1" ]] || note=" (Docker made a folder in its place: remove that folder before you put the file back)"
    printf '  %s: %s%s\n' "$1" "$2" "$note" >&2
}

# lost_files_refuse ROOT [--project NAME] [--data-dir DIR] [--backup-dir DIR] [--secrets-dir DIR] [--env-optional]
# -> 1 with the reason when a file above is missing or empty although its data exist. A DIR or NAME left out or empty
# is read from the install's own settings. --env-optional is for a caller that does not write .env and runs without
# one in a checkout: there a missing .env counts only when Docker knows a data folder that nothing else names.
# OP_ACCEPT_LOST_FILES=<project> (the installer's --accept-lost-files) is the person's express answer to go on with a
# new .env or calendar key. It does not apply where going on cannot work (the database password, the password of
# existing backup copies, a folder in place of a file) or could end in an empty library beside data that are known: a
# data folder that was not named, is not connected, or is named wrongly.
# Nothing is written here, and with all four files in place nothing is asked of Docker either.
lost_files_refuse() {
    local root="$1" project="" data_dir="" backup_dir="" sdir="" env_optional=0
    shift
    while (($# > 0)); do
        case "$1" in
            --project) project="$2" && shift 2 ;;
            --data-dir) data_dir="$2" && shift 2 ;;
            --backup-dir) backup_dir="$2" && shift 2 ;;
            --secrets-dir) sdir="$2" && shift 2 ;;
            --env-optional) env_optional=1 && shift ;;
            *)
                log_error "lost_files_refuse: unknown option $1"; return 1
                ;;
        esac
    done
    local env_file="${root}/.env" managed="${root}/.install/managed.env" state="${root}/.install/state.json"
    # Only a checkout points at another secrets folder; an install keeps its own.
    [[ -n "$sdir" || -f "$state" ]] || sdir="$(_lost_env_value OP_SECRETS_DIR "$env_file")"
    sdir="${sdir:-secrets}"
    [[ "$sdir" == /* ]] || sdir="${root}/${sdir#./}"
    local super="${sdir}/postgres/super_password" token="${sdir}/library/token_key"
    local backup="${sdir}/backup/local/repository_password"
    local no_env=0 no_super=0 no_token=0 no_backup=0
    [[ -f "$env_file" && -s "$env_file" ]] || no_env=1
    [[ -f "$super" && -s "$super" ]] || no_super=1
    [[ -f "$token" && -s "$token" ]] || no_token=1
    [[ -f "$backup" && -s "$backup" ]] || no_backup=1
    ((no_env || no_super || no_token || no_backup)) || return 0

    [[ -n "$project" ]] || project="${COMPOSE_PROJECT_NAME:-$(_lost_env_value COMPOSE_PROJECT_NAME "$env_file")}"
    [[ -n "$project" ]] || project=openprocessor

    # --- which data are there ---
    # An install that finished once: state.json names its version. The engine alone has no database to lose sight of.
    local installed=0 found="" recorded="" named="$data_dir" unclear="" volumes
    if grep -q '^  "version": "[^"]' "$state" 2> /dev/null && ! grep -q '^  "tiers": ".*engine' "$state"; then installed=1; fi
    if ((no_env)); then
        # The store of a data-folder install is a volume that keeps the folder it was made with.
        recorded="$(docker volume inspect --format '{{index .Options "device"}}' "${project}_openprocessor-store" 2> /dev/null || true)"
        if [[ "$recorded" == /*/store ]]; then recorded="${recorded%/store}"; else recorded=""; fi
        data_dir="${named:-$recorded}"
    fi
    ((! env_optional)) || [[ -n "$recorded" ]] || no_env=0
    ((no_env || no_super || no_token || no_backup)) || return 0
    [[ -n "$data_dir" ]] || data_dir="$(_lost_env_value OP_DATA_DIR "$env_file")"
    if [[ -n "$data_dir" ]] && _lost_folder_in_use "${data_dir}/postgres"; then
        found="the folder ${data_dir}/postgres"
        ((! no_env)) || [[ -n "$named" ]] || unclear="not-named"
    else
        # Also when a data folder is named but empty: the data may still be in the volume they are to move out of.
        volumes="$(docker volume ls -q --filter "label=com.docker.compose.project=${project}" \
            --filter "label=com.docker.compose.volume=openprocessor-pg" 2> /dev/null)" || {
                log_error "files of this install are missing, and Docker did not say whether data of '${project}' exist. Nothing was changed; start Docker and run this again."
                return 1
            }
        [[ -z "$volumes" ]] || found="the Docker volume ${volumes%%$'\n'*}"
        if ((no_env)) && [[ -n "$recorded" ]]; then
            unclear="not-connected"
            if _lost_folder_in_use "${recorded}/postgres"; then
                found="the folder ${recorded}/postgres" unclear="named-wrongly"
            fi
        elif ((no_env)) && [[ -n "$named" && -n "$found" ]]; then
            unclear="named-wrongly"
        fi
    fi
    [[ -n "$backup_dir" ]] || backup_dir="$(_lost_env_value OP_BACKUP_DIR "$managed" "$env_file")"
    [[ -n "$backup_dir" ]] || backup_dir=./library-backup
    [[ "$backup_dir" == /* ]] || backup_dir="${root}/${backup_dir#./}"

    # --- which of the missing files belong to them ---
    ((installed)) || [[ -n "${found}${recorded}" ]] || no_env=0
    [[ -n "$found" ]] || no_super=0 no_token=0
    _lost_folder_in_use "${backup_dir}/repository" || no_backup=0
    if ((no_backup && ! installed)) && [[ -z "${found}${recorded}" ]]; then
        # A new computer: the install comes first, then the old password (INSTALLATION.md, "A new machine").
        log_warn "${backup_dir} holds backup copies of an earlier install. Give this install their password after it is set up: ./openprocessor backup target password local --file PATH"
        no_backup=0
    fi
    ((no_env || no_super || no_token || no_backup)) || return 0

    # --- the person said to go on ---
    if [[ "${OP_ACCEPT_LOST_FILES:-}" == "$project" && -z "$unclear" && ! -d "$env_file" && ! -d "$token" ]] \
        && ((! no_super && ! no_backup)); then
        log_warn "going on without the missing files, as you said; new ones are made"
        ((! no_env)) || log_warn ".env: every setting starts from its default; the library is $([[ -n "$found" ]] && echo "the one in ${found}" || echo "a new, empty one")"
        ((! no_token)) || log_warn "calendars: connect each one again"
        return 0
    fi

    _lost_files_explain
    return 1
}

# _lost_files_explain -> the message of lost_files_refuse, whose variables it reads
_lost_files_explain() {
    local copy="" f checkout=0
    [[ ! -f "${root}/src/main.py" ]] || checkout=1
    log_error "there are data here, but files that belong to them are missing or empty. Nothing was changed."
    ((! no_env)) || _lost_file_line "$env_file" "your settings, with the folder your data lie in"
    ((! no_super)) || _lost_file_line "$super" "the password of the database; without it the library cannot be opened"
    ((! no_token)) || _lost_file_line "$token" "the key of your connected calendars; without it each one must be connected again"
    ((! no_backup)) || _lost_file_line "$backup" "the password of the backup copies in ${backup_dir}; without it they cannot be opened"
    [[ -z "$found" ]] || log_error "the database: ${found}"
    ((installed || checkout)) || log_error "If OpenProcessor is installed in another folder, running or stopped, these are its data: use it from that folder."
    log_error "Best: put the files back where they were and run this again."
    if ((no_env)); then
        # the names are UTC times, so the last one is the newest
        for f in "${root}"/backups/*/.env; do [[ ! -s "$f" ]] || copy="$f"; done
        if [[ -n "$copy" ]]; then
            printf '  a copy of .env: %s\n' "$copy" >&2
        elif [[ -s "${env_file}.pre-0.8.0" ]]; then
            printf '  a copy of .env from before 0.8.0: %s\n' "${env_file}.pre-0.8.0" >&2
        else
            printf '  .env: your own copy, or a library backup that includes the server settings\n' >&2
        fi
    fi
    if ((no_super || no_token || no_backup)); then
        printf '  secrets/: only your own copy; no backup of OpenProcessor holds these files\n' >&2
    fi
    log_error "To start anew and leave the old data untouched: use another folder and another project name (installer: --dir and --project, and another --data-dir if you use one; a checkout: COMPOSE_PROJECT_NAME)."
    # No command that deletes is printed: these may be the data of an install that is only stopped.
    if ((no_super)) || [[ "$unclear" == not-connected ]]; then
        log_error "To delete a library you do not want any more: INSTALLATION.md, \"An old library in the way\" (project name: ${project})."
    fi
    ((! no_super)) || return 0 # the old database does not open without its password: no way to go on beside it
    if ((no_backup)) && [[ -z "$found" ]]; then
        log_error "To keep the old copies locked and begin new ones: rename the folder ${backup_dir}/repository, then run this again."
    elif ((no_backup)); then
        # the installer takes a restore point first, and that needs a place it can open
        log_error "To keep the old copies locked and begin new ones: rename the folder ${backup_dir}/repository, then run ./openprocessor backup init before the installer"
        ((! no_env)) || log_error "  (backup init needs a .env: write one first with COMPOSE_PROJECT_NAME=${project} and, for data in a folder of their own, OP_DATA_DIR=<that folder>)"
    fi
    case "$unclear" in
        not-connected)
            log_error "The data were in ${recorded}, where no database is now. If they are on a disk, connect it first, then run this again."
            return 0
            ;;
        named-wrongly)
            log_error "${named} holds no database, so the library would start EMPTY there. Leave out --data-dir, or name the right folder."
            return 0
            ;;
        not-named)
            if ((checkout)); then
                log_error "To use these data with new settings: write OP_DATA_DIR=${recorded} into ${env_file} and run this again."
            else
                log_error "To use these data with new settings: run the installer with --accept-lost-files --data-dir ${recorded}"
            fi
            return 0
            ;;
    esac
    ((no_env || no_token)) || return 0
    if ((no_env)) && [[ -z "$found" ]]; then
        log_error "No database was found. If your data lie in a folder of their own, name it with --data-dir DIR; without that the library starts EMPTY."
    fi
    if ((checkout)); then
        log_error "To go on with new files: set OP_ACCEPT_LOST_FILES=${project} for this one command."
    else
        log_error "To go on with new files: run the installer with --accept-lost-files"
    fi
}
