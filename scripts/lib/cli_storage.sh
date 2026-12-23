#!/bin/bash
# =============================================================================
# cli_storage.sh - `openprocessor storage move --to s3://<bucket>`
# =============================================================================
# Moves the install's local file store into a bucket. The Python half is scripts/storage/move.py, run in the
# API image with `docker compose run` (dc_py_run); it copies every file, reads every object back and compares
# SHA-256, and only then prints the lines of the switch (`ENV NAME=value`, then `STATE NAME=value`). This half
# stops the stack first (a writer would add files the copy never sees), gives the Python half this install's id
# (`.install/install_id`; the Python half writes a marker object with it into the bucket and refuses a bucket that
# holds other objects or another install's marker), writes the bucket's key files and the `.env` lines after a clean verify, and starts the stack again. The installer keeps no storage record besides
# `.env` (storage_installed_mode in setup-openprocessor.sh reads OP_STORAGE_URL and its companions there); the starter
# name OP_STORAGE_URL goes to `.env` and the computed ones to `.install/managed.env`, as the installer's env_set does,
# and all roll back together. Ctrl-C during
# the copy leaves the stack stopped and `.env` unchanged: run the same command again, it resumes. The old folder
# is never touched. The switch is one way: the installer refuses a bucket back to a folder.
# Sourced by `openprocessor` (dc, dc_py_run, _env_value, _vlm_env_set and log_* come from there).

_STORAGE_USAGE="usage: openprocessor storage move --to s3://<bucket> [--storage-endpoint URL] [--storage-region REGION]
                                   [--storage-access-key-id-file PATH --storage-secret-key-file PATH] [--dry-run] [--yes]
  without --yes the command counts the local files and checks the bucket, and changes nothing (--dry-run exits 0, the plain run exits 2)"

# The key files are mounted here inside the one-off container (read-only), never passed through argv.
_STORAGE_KEY_MOUNT=/run/storage_move

# _storage_key_file_ok FILE LABEL: the checks the installer makes of a key file (setup-openprocessor.sh check_secret_file).
_storage_key_file_ok() {
    local file="$1" label="$2" perms
    [[ -f "$file" ]] || {
        log_error "${label} not found: ${file}"; return 1
    }
    [[ -O "$file" ]] || {
        log_error "${label} must be owned by you: ${file}"; return 1
    }
    perms="$(stat -c '%a' "$file")" || return 1
    if (((8#$perms & 8#077) != 0)); then
        log_error "${label} permissions too open (${perms}); run: chmod 600 ${file}"
        return 1
    fi
    [[ -s "$file" ]] || {
        log_error "${label} is empty: ${file}"; return 1
    }
}

# _storage_put_secret FILE VALUE: a credential file at mode 600; the value never reaches argv or a log.
_storage_put_secret() {
    (
        umask 077
        printf '%s' "$2" > "$1"
    ) || return 1
    chmod 600 "$1"
}

# _storage_http_consent ENDPOINT: a plain http:// endpoint sends the photos unencrypted (the installer's rule).
_storage_http_consent() {
    local reply
    [[ "$1" == http://* ]] || return 0
    [[ "${OP_ALLOW_HTTP_STORAGE:-0}" == 1 ]] && return 0
    if [[ ! -t 0 ]] || ! { : < /dev/tty; } 2> /dev/null; then
        log_error "the storage endpoint ${1} is plain http: the photos would cross the network unencrypted; set OP_ALLOW_HTTP_STORAGE=1 to allow it"
        return 1
    fi
    log_warn "The storage endpoint ${1} is plain http: the photos cross the network unencrypted."
    printf "Type 'http' to continue: " > /dev/tty
    IFS= read -r reply < /dev/tty || return 1
    [[ "$reply" == http ]] || {
        log_error "plain http storage endpoint not confirmed"; return 1
    }
}

# _storage_install_id PERSIST: this install's id (a UUID, not a secret), kept in .install/install_id so a resumed move
# names the same install; the marker the move writes into the bucket carries it. Without PERSIST=1 (a dry run) a
# missing id is made up for the run and not stored.
_storage_install_id() {
    local file="${PROJECT_DIR}/.install/install_id" id=""
    [[ ! -f "$file" ]] || id="$(< "$file")"
    if [[ ! "$id" =~ ^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$ ]]; then
        id="$(< /proc/sys/kernel/random/uuid)" || return 1
        if [[ "$1" == 1 ]]; then
            mkdir -p "${PROJECT_DIR}/.install" && printf '%s\n' "$id" > "$file" || return 1
        fi
    fi
    printf '%s' "$id"
}

# _storage_old_folder -> where the local store lives, for the sentence after a move
_storage_old_folder() {
    local dir
    dir="$(_env_value OP_DATA_DIR)"
    if [[ -n "$dir" ]]; then
        echo "${dir}/store"
    else
        echo "the Docker volume ${OP_PROJECT}_openprocessor-store"
    fi
}

# _storage_apply LINES...: the switch. Key files first (the services read them when they start), then every
# `ENV NAME=value` line into .env. A failing .env write puts the old values back. The `STATE` lines of the Python
# half repeat the same values for the installer's state; there is nothing more to write (see the header), so a
# STATE line that differs from its ENV line stops the switch. The values go to `.env` and to the installer's
# `.install/managed.env` (where it keeps what it wrote), and both are put back together.
_storage_apply() {
    local keyid="$1" secret="$2" out="$3" line name value
    local -a names=() values=() olds=()
    local -A state=()
    while IFS= read -r line; do
        case "$line" in
            "ENV "*)
                name="${line#ENV }"
                value="${name#*=}"
                name="${name%%=*}"
                names+=("$name")
                values+=("$value")
                olds+=("$(_env_value "$name")")
                ;;
            "STATE "*)
                name="${line#STATE }"
                state["${name%%=*}"]="${name#*=}"
                ;;
        esac
    done <<< "$out"
    ((${#names[@]} > 0)) || {
        log_error "the move printed no switch line; nothing was changed"; return 1
    }
    local i
    for i in "${!names[@]}"; do
        [[ "${state[${names[$i]}]-<none>}" == "${values[$i]}" ]] || {
            log_error "the install state line of ${names[$i]} differs from its .env line; nothing was changed"; return 1
        }
    done
    if [[ -n "$keyid" ]]; then
        _storage_put_secret "${PROJECT_DIR}/secrets/storage_s3/access_key_id" "$(< "$keyid")" \
            && _storage_put_secret "${PROJECT_DIR}/secrets/storage_s3/secret_access_key" "$(< "$secret")" || {
                log_error "could not write the bucket keys under ${PROJECT_DIR}/secrets/storage_s3; nothing else was changed"; return 1
            }
    fi
    for i in "${!names[@]}"; do
        _storage_set "${names[$i]}" "${values[$i]}" || {
            local j
            for ((j = 0; j < i; j++)); do _storage_set "${names[$j]}" "${olds[$j]}" || true; done
            log_error "could not write ${PROJECT_DIR}/.env; the lines already written were put back"
            return 1
        }
    done
}

# _storage_set NAME VALUE: the installer's env_set (env_set_for_install): the starter name OP_STORAGE_URL goes to
# .env, any other name is computed and goes to .install/managed.env, and its line in .env is dropped (it would win)
_storage_set() {
    _vlm_env_set_for_install "$1" "$2"
}

_storage_move() {
    local to="" endpoint="" region="" keyid="" secret="" dry=0 yes=0
    while (($# > 0)); do
        case "$1" in
            --to | --storage-endpoint | --storage-region | --storage-access-key-id-file | --storage-secret-key-file)
                (($# >= 2)) && [[ "$2" != --* ]] || {
                    log_error "$1 needs a value; ${_STORAGE_USAGE}"; return 2
                }
                case "$1" in
                    --to) to="$2" ;;
                    --storage-endpoint) endpoint="$2" ;;
                    --storage-region) region="$2" ;;
                    --storage-access-key-id-file) keyid="$2" ;;
                    --storage-secret-key-file) secret="$2" ;;
                esac
                shift 2
                ;;
            --dry-run)
                dry=1; shift
                ;;
            --yes)
                yes=1; shift
                ;;
            *)
                log_error "unknown option '$1'; ${_STORAGE_USAGE}"; return 2
                ;;
        esac
    done
    [[ "$to" =~ ^s3://[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$ ]] || {
        log_error "--to must be s3://<bucket> (the bucket name only, no path); ${_STORAGE_USAGE}"; return 2
    }
    if [[ -n "$endpoint" && ! "$endpoint" =~ ^https?://[^/[:space:]]+ ]]; then
        log_error "--storage-endpoint must be an http(s) URL (got '${endpoint}')"; return 2
    fi
    if [[ -n "$keyid" && -z "$secret" ]] || [[ -z "$keyid" && -n "$secret" ]]; then
        log_error "give both --storage-access-key-id-file and --storage-secret-key-file, or neither (an instance role)"; return 2
    fi
    if ((dry && yes)); then
        log_error "--dry-run and --yes cannot go together"; return 2
    fi
    if [[ -n "$keyid" ]]; then
        # Absolute, because the run changes into the project folder; ':' and ',' would break a -v mount.
        keyid="$(realpath -e -- "$keyid" 2> /dev/null)" && secret="$(realpath -e -- "$secret" 2> /dev/null)" || {
            log_error "a key file was not found"; return 2
        }
        [[ "${keyid}${secret}" != *[:,]* ]] || {
            log_error "a key file path may not contain ':' or ','"; return 2
        }
        _storage_key_file_ok "$keyid" "--storage-access-key-id-file" && _storage_key_file_ok "$secret" "--storage-secret-key-file" || return 2
    fi
    _storage_http_consent "$endpoint" || return 2

    resolve_project
    case "$(_env_value OP_STORAGE_URL)" in
        s3://*)
            log_error "the store is already in a bucket ($(_env_value OP_STORAGE_URL)); nothing to move"; return 2
            ;;
    esac

    local -a args=(--to "$to") mounts=()
    [[ -z "$endpoint" ]] || args+=(--endpoint "$endpoint")
    [[ -z "$region" ]] || args+=(--region "$region")
    [[ "$endpoint" != http://* ]] || args+=(--allow-http)
    if [[ -n "$keyid" ]]; then
        mounts+=(-v "${keyid}:${_STORAGE_KEY_MOUNT}/access_key_id:ro" -v "${secret}:${_STORAGE_KEY_MOUNT}/secret_access_key:ro")
        args+=(--access-key-id-file "${_STORAGE_KEY_MOUNT}/access_key_id" --secret-key-file "${_STORAGE_KEY_MOUNT}/secret_access_key")
    fi
    cd "$PROJECT_DIR" || return 1
    local install_id
    install_id="$(_storage_install_id "$yes")" || {
        log_error "could not make this install's id under ${PROJECT_DIR}/.install; nothing was moved"; return 1
    }
    args+=(--install-id "$install_id")

    if ((! yes)); then
        # Counts, and with --dry-run the bucket check; nothing is written, so the stack keeps running.
        ((dry)) && args+=(--dry-run)
        dc_py_run "$PROJECT_DIR" ${mounts[@]+"${mounts[@]}"} -- python -m scripts.storage.move "${args[@]}"
        return
    fi

    local was_up=0 rc=0 out=''
    [[ -z "$(dc ps --status running -q "$(compose_python_service "$PROJECT_DIR")" 2> /dev/null)" ]] || was_up=1
    log_step "Stopping the stack so no file is written while the store is copied..."
    dc stop || {
        log_error "the stack could not be stopped; nothing was moved"; return 1
    }
    if [[ -n "$(docker ps -q --filter "label=com.docker.compose.project=${OP_PROJECT}" 2> /dev/null)" ]]; then
        log_error "a container of this install is still running (a one-off command or a service outside the profiles); stop it, then run the move again. Nothing was moved."
        rc=1
    else
        out="$(dc_py_run "$PROJECT_DIR" ${mounts[@]+"${mounts[@]}"} -- python -m scripts.storage.move "${args[@]}" --yes)" || rc=$?
    fi
    printf '%s\n' "${out-}" | grep -vE '^(ENV|STATE) ' || true
    if ((rc == 0)); then
        _storage_apply "$keyid" "$secret" "$out" || rc=1
    fi
    if ((was_up)); then
        dc up -d --remove-orphans || {
            log_error "the stack did not start again: run ./openprocessor start"
            ((rc != 0)) || rc=1
        }
    fi
    if ((rc != 0)); then
        log_error "the install stays on its local store; fix the cause above and run the same command again (it resumes from the files already in the bucket)"
        return "$rc"
    fi
    log_success "the store is now ${to}"
    log_info "The old local store ($(_storage_old_folder)) is kept until you remove it yourself; the product no longer reads it, and erases from it what it erases from the bucket."
}

cmd_storage() {
    case "${1:-}" in
        move)
            shift
            _storage_move "$@"
            ;;
        *)
            log_error "$_STORAGE_USAGE"
            return 2
            ;;
    esac
}
