#!/bin/bash
# =============================================================================
# cli_backup.sh - `openprocessor backup ...` (replaces the old `db backup|restore`)
# =============================================================================
# Sourced by the openprocessor CLI (dc, _env_value, log_*, API_PORT come from there).
# The server half is scripts/backup/cli.py, run inside backup-worker with
# `docker compose run` (https://docs.docker.com/reference/cli/docker/compose/run/).
# This half writes the secrets (never through argv), asks the questions, and starts what an
# offline command needs. restic repositories: https://restic.readthedocs.io/en/stable/030_preparing_a_new_repo.html
# Losing a repository password loses the copies: https://restic.readthedocs.io/en/stable/070_encryption.html

# Workers and apps that must be stopped while the database is replaced (backup-worker too: its
# beat-driven stall tick must not send the restore's executor again while the CLI runs it). The list is filtered by
# the active services below, so on the home layout the split names are not part of it and `api` is the combined
# container; tests/installer/test_backup_app_services.py pins every name to a service some layout defines.
_BACKUP_APP_SERVICES=(
    api api-py jobs-worker interactive-worker periodic-worker open-vocab-worker jobs-beat flower cluster-worker library-worker library-scan-worker phone-ingest-worker media-remux-worker media-transcode-worker media-analyse-worker library-render
    curation-detection-worker curation-vlm-worker curation-auto-label-worker
    curation-assist-loop-worker backup-worker
)

_BACKUP_USAGE="usage: openprocessor backup init
       openprocessor backup target add NAME --repository URL [--create] | target list | target remove NAME
       openprocessor backup target password NAME --file PATH
       openprocessor backup now|verify [--target NAME] [--offline | --direct]
       openprocessor backup list [--target NAME] [--offline | --direct]
       openprocessor backup restore <point|latest> [--target NAME] [--yes] [--offline [--fresh]]
       openprocessor backup recovery-sheet
       openprocessor backup maintenance status|resume"

_BACKUP_STARTED=()
_BACKUP_HOST_ARGS=()

# `-e OP_API_KEY` without a value hands the container the caller's own OP_API_KEY (docker compose run:
# https://docs.docker.com/reference/cli/docker/compose/run/), so the key is in neither argv nor a file; it is
# left out when the shell has none, and the command then says it needs one.
_backup_key_args() {
    _BACKUP_KEY_ARGS=()
    [[ -z "${OP_API_KEY:-}" ]] || _BACKUP_KEY_ARGS=(-e OP_API_KEY)
}

# The server half, with its dependencies (postgres, valkey, the migration) started by compose.
_backup_py() {
    _backup_key_args
    dc run --rm -T ${_BACKUP_KEY_ARGS[@]+"${_BACKUP_KEY_ARGS[@]}"} backup-worker python -m scripts.backup.cli "$@"
}

# The server half for commands that only call the API: nothing else is started.
_backup_py_online() {
    _backup_key_args
    dc run --rm --no-deps -T ${_BACKUP_KEY_ARGS[@]+"${_BACKUP_KEY_ARGS[@]}"} backup-worker python -m scripts.backup.cli "$@"
}

# Read-only commands that need only the database (recovery-sheet, target list). `dc run` with dependencies
# would start and wait for every dependency of backup-worker (the migration too) with no limit; here only
# PostgreSQL is started, for at most _BACKUP_DB_WAIT_S seconds, and then the command runs with nothing else
# (https://docs.docker.com/reference/cli/docker/compose/up/ : --wait-timeout).
_BACKUP_DB_WAIT_S=60
_backup_py_db() {
    dc up -d --wait --wait-timeout "$_BACKUP_DB_WAIT_S" postgres || {
        log_error "PostgreSQL did not become ready within ${_BACKUP_DB_WAIT_S} s; run ./openprocessor start and look at ./openprocessor logs postgres"
        return 1
    }
    _backup_py_online "$@"
}

# The host folders behind the worker's /backup/local and /backup/nas (OP_BACKUP_DIR, default ./library-backup in
# the install folder; OP_BACKUP_NAS_DIR, when set), as flags for the commands that print where a place is: the
# recovery sheet names what a person on a new machine must find, not the path inside the container.
_backup_host_dir_args() {
    local dir nas
    dir="${OP_BACKUP_DIR:-$(_env_value OP_BACKUP_DIR)}"
    dir="${dir:-./library-backup}"
    [[ "$dir" == /* ]] || dir="${PROJECT_DIR}/${dir#./}"
    nas="${OP_BACKUP_NAS_DIR:-$(_env_value OP_BACKUP_NAS_DIR)}"
    _BACKUP_HOST_ARGS=(--host-dir "$dir")
    [[ -z "$nas" ]] || _BACKUP_HOST_ARGS+=(--nas-host-dir "$nas")
}

# The API answers when its container of this project runs and gives any HTTP answer, even a 503 in
# maintenance; 000 means nothing answers (another stack on the port does not count).
_backup_api_answers() {
    local code
    [[ -n "$(dc ps -q api 2> /dev/null)" ]] || return 1
    code="$(_api_ready_fetch "localhost:${API_PORT}/live" | head -n 1)"
    [[ -n "$code" && "$code" != 000 ]]
}

# Start the services an offline command needs and remember which were not running before.
_backup_up_offline() {
    local svc
    _BACKUP_STARTED=()
    for svc in "$@"; do
        [[ -n "$(dc ps -q "$svc" 2> /dev/null)" ]] || _BACKUP_STARTED+=("$svc")
    done
    dc up -d --wait "$@"
}

_backup_down_offline() {
    ((${#_BACKUP_STARTED[@]} == 0)) || dc stop "${_BACKUP_STARTED[@]}" || true
    _BACKUP_STARTED=()
}

# "Stopped" after an offline restore that did not finish means the apps (the API and the workers) are down;
# postgres and valkey stay running. A failed restore leaves the stack stopped: the library may be half restored,
# and an API started over it would serve (and write to) that. Starting it again is the person's decision, and
# so is the retry.
_backup_stay_stopped() {
    log_error "$1; the stack stays stopped because the library may be only partly restored"
    log_error "next: ./openprocessor backup maintenance status shows where it stopped; fix the cause and run the same command again (--offline works while the stack is stopped); ./openprocessor start brings the library up as it is now. postgres and valkey keep running meanwhile"
}

# The restore script refused (its exit 2: no such restore point, a library that holds photos under --fresh, no
# room, a restore already holding the install) before it changed anything: say so, and how to carry on.
_backup_restore_refused() {
    log_error "the restore was refused and nothing was changed: the library is as it was"
    log_error "next: fix what the line above says and run the same command again (--offline works while the stack is stopped), or ./openprocessor start brings the library back as it was; the apps stay stopped until then, postgres and valkey keep running"
}

# The restore itself is done; only the app over it is not there yet.
_backup_restored_not_up() {
    log_error "$1; the library is restored, so do not restore it again"
    log_error "next: ./openprocessor logs api-py shows why; ./openprocessor start starts the services and waits for the app again"
}

_backup_need_tty() {
    { : < /dev/tty; } 2> /dev/null || {
        log_error "no terminal to read the $1 from"; return 1
    }
}

# _backup_read_secret PROMPT -> the typed value in $REPLY_SECRET (input hidden, from the terminal only).
_backup_read_secret() {
    REPLY_SECRET=""
    printf '%s (input hidden): ' "$1" > /dev/tty
    IFS= read -rs REPLY_SECRET < /dev/tty || true
    printf '\n' > /dev/tty
}

_backup_write_secret() {
    local file="$1" value="$2"
    (
        umask 077
        printf '%s' "$value" > "$file"
    ) || return 1
    chmod 600 "$file"
}

_backup_init() {
    refuse_lost_files || return 1
    # Without it compose would make the database with a folder in the place of its password.
    if [[ ! -s "$(_ec_secrets_dir)/postgres/super_password" ]]; then
        log_error "this install has no database yet: run the installer (a checkout: ./openprocessor start) first; it makes the backup place too"
        return 1
    fi
    # Secrets first, as the installing user: Docker would make a missing bind-mounted file a root-owned folder.
    ensure_backup_secrets "$PROJECT_DIR" || {
        log_error "could not create secrets/backup"; return 1
    }
    mkdir -p "${PROJECT_DIR}/library-backup" 2> /dev/null || true
    _backup_host_dir_args
    _backup_py init "${_BACKUP_HOST_ARGS[@]}"
}

# The NAS place needs OP_BACKUP_NAS_DIR in .env and the share mounted; else nothing is made.
_backup_nas_ready() {
    local nas
    nas="$(backup_nas_value "${PROJECT_DIR}/.env")"
    if [[ -z "$nas" ]]; then
        log_error "a place below /backup/nas needs OP_BACKUP_NAS_DIR in .env (the absolute folder of the mounted NAS share); then run ./openprocessor start"
        return 1
    fi
    backup_nas_require_mounted "$nas" "$PROJECT_DIR"
}

_backup_target_add() {
    local name="${1:-}" repo="" create=0 kind dir pw pw2 value
    shift || true
    while (($# > 0)); do
        case "$1" in
            --repository)
                [[ -n "${2:-}" ]] || {
                    log_error "--repository needs a value"; return 2
                }
                repo="$2"; shift 2
                ;;
            --create)
                create=1; shift
                ;;
            *)
                log_error "unknown option for backup target add: $1"; return 2
                ;;
        esac
    done
    if [[ ! "$name" =~ ^[a-z0-9][a-z0-9_-]{0,31}$ ]] || [[ -z "$repo" ]]; then
        log_error "usage: openprocessor backup target add NAME --repository URL [--create] (NAME: a-z 0-9 _ -, up to 32)"
        return 2
    fi
    case "$repo" in
        s3:*) kind=s3 ;;
        rest:*) kind=rest ;;
        *) kind=local ;;
    esac
    if [[ "$repo" == *://*@* ]]; then
        log_error "the repository URL must not carry a user name or password; they are asked for here and kept in files"
        return 2
    fi
    # A folder of the NAS share is made only while the share is proven mounted (scripts/lib/backup_nas.sh).
    if [[ "$repo" == /backup/nas || "$repo" == /backup/nas/* ]]; then
        _backup_nas_ready || return 2
    fi
    _backup_need_tty "password" || return 2
    dir="${PROJECT_DIR}/secrets/backup/${name}"
    if [[ -e "$dir" ]]; then
        log_error "secrets/backup/${name} already exists; remove the target first or choose another name"
        return 2
    fi
    _backup_read_secret "Password for the repository '${name}' (leave empty to make one, with --create)"
    pw="$REPLY_SECRET"
    if [[ -z "$pw" ]]; then
        ((create)) || {
            log_error "an existing repository needs its password"; return 2
        }
        pw="$(head -c 32 /dev/urandom | base64 | tr -d '\n')"
        log_info "a password was made for you; it is in secrets/backup/${name}/repository_password: keep a copy off this server"
    elif ((create)); then
        _backup_read_secret "Password again"
        pw2="$REPLY_SECRET"
        [[ "$pw" == "$pw2" ]] || {
            log_error "the two passwords differ; nothing was written"; return 2
        }
    fi
    (
        umask 077
        mkdir -p "$dir"
    ) || return 1
    chmod 700 "${PROJECT_DIR}/secrets/backup" "$dir"
    _backup_write_secret "${dir}/repository_password" "$pw" || {
        rm -rf -- "$dir"; return 1
    }
    pw="" pw2=""
    case "$kind" in
        s3)
            _backup_read_secret "S3 access key id"
            value="$REPLY_SECRET"
            [[ -n "$value" ]] || {
                rm -rf -- "$dir"
                log_error "empty access key id"; return 2
            }
            _backup_write_secret "${dir}/AWS_ACCESS_KEY_ID" "$value"
            _backup_read_secret "S3 secret access key"
            value="$REPLY_SECRET"
            [[ -n "$value" ]] || {
                rm -rf -- "$dir"
                log_error "empty secret access key"; return 2
            }
            _backup_write_secret "${dir}/AWS_SECRET_ACCESS_KEY" "$value"
            ;;
        rest)
            _backup_read_secret "REST server user (empty for none)"
            value="$REPLY_SECRET"
            if [[ -n "$value" ]]; then
                _backup_write_secret "${dir}/RESTIC_REST_USERNAME" "$value"
                _backup_read_secret "REST server password"
                value="$REPLY_SECRET"
                _backup_write_secret "${dir}/RESTIC_REST_PASSWORD" "$value"
            fi
            ;;
    esac
    value=""
    local -a add=(target add "$name" --repository "$repo")
    ((create)) && add+=(--create)
    if ! _backup_py "${add[@]}"; then
        rm -rf -- "$dir"
        log_error "the backup place was not added; its secrets were removed"
        return 1
    fi
}

# now|verify|list: through the API, or straight into the services (--offline for a stopped stack, --direct
# whether or not the API answers: an admin tool on the server needs no API key, as the installer's
# pre-upgrade backup does). Both queue to backup-worker, the only consumer, so there is never a second runner.
_backup_gateway_cmd() {
    local cmd="$1" offline=0 direct=0 arg
    shift
    local -a rest=()
    for arg in "$@"; do
        case "$arg" in
            --offline) offline=1 ;;
            --direct) direct=1 ;;
            *) rest+=("$arg") ;;
        esac
    done
    if ((offline && direct)); then
        log_error "--offline and --direct are two ways to the same thing; give one"
        return 2
    fi
    if ((! offline && ! direct)); then
        _backup_api_answers || {
            log_error "the API does not answer; start the stack, or add --offline to work on a stopped one"; return 2
        }
        _backup_py_online "$cmd" ${rest[@]+"${rest[@]}"}
        return
    fi
    if ((offline)) && _backup_api_answers; then
        log_error "the API is answering, so a second runner is refused; run ./openprocessor stop first, or leave out --offline (or use --direct)"
        return 2
    fi
    local rc=0 mode=--offline
    ((direct)) && mode=--direct
    local -a services=(postgres valkey)
    # a backup or a check is run by backup-worker, the only consumer of the backup queue
    [[ "$cmd" == list ]] || services=(backup-worker)
    _backup_up_offline "${services[@]}" || {
        _backup_down_offline; return 1
    }
    _backup_py "$cmd" "$mode" ${rest[@]+"${rest[@]}"} || rc=$?
    _backup_down_offline
    return "$rc"
}

_backup_restore() {
    local point="" target="" yes=0 offline=0 fresh=0 reply svc
    while (($# > 0)); do
        case "$1" in
            --yes)
                yes=1; shift
                ;;
            --offline)
                offline=1; shift
                ;;
            --fresh)
                fresh=1; shift
                ;;
            --target)
                [[ -n "${2:-}" ]] || {
                    log_error "--target needs a name"; return 2
                }
                target="$2"; shift 2
                ;;
            -*)
                log_error "unknown option for backup restore: $1"; return 2
                ;;
            *)
                [[ -z "$point" ]] || {
                    log_error "backup restore takes one restore point"; return 2
                }
                point="$1"; shift
                ;;
        esac
    done
    [[ -n "$point" ]] || {
        log_error "usage: openprocessor backup restore <point|latest> [--target NAME] [--yes] [--offline [--fresh]]"; return 2
    }
    ((fresh == 0 || offline == 1)) || {
        log_error "--fresh is for --offline (an empty new machine)"; return 2
    }
    local -a pick=()
    [[ -z "$target" ]] || pick=(--target "$target")
    if ((offline)); then
        if _backup_api_answers; then
            log_error "the API is answering; --offline is for a stopped stack: run ./openprocessor stop first, or leave out --offline"
            return 2
        fi
    else
        _backup_api_answers || {
            log_error "the API does not answer; start the stack, or add --offline"; return 2
        }
    fi
    if ((! yes)); then
        _backup_need_tty "answer" || return 1
        printf "Replace the library with restore point '%s'? Everything written since then is lost. [y/N] " "$point" > /dev/tty
        IFS= read -r reply < /dev/tty || return 1
        [[ "$reply" =~ ^[Yy]$ ]] || {
            log_info "nothing changed"; return 1
        }
    fi
    if ((! offline)); then
        _backup_py_online restore "$point" ${pick[@]+"${pick[@]}"}
        return
    fi
    local active
    active="$(dc config --services 2> /dev/null || true)"
    local -a stop=()
    for svc in "${_BACKUP_APP_SERVICES[@]}"; do
        grep -qx -- "$svc" <<< "$active" && stop+=("$svc")
    done
    if ((${#stop[@]} > 0)); then
        dc stop "${stop[@]}" || {
            _backup_stay_stopped "the apps could not be stopped"; return 1
        }
    fi
    dc up -d --wait postgres valkey || {
        _backup_stay_stopped "postgres or valkey did not come up"; return 1
    }
    # The role bootstrap first, so the roles exist on a fresh host before pg_restore grants anything.
    dc run --rm --no-deps db-migrate || {
        _backup_stay_stopped "the role bootstrap failed"; return 1
    }
    local -a args=(--target "${target:-local}" --run "$point")
    ((fresh)) && args+=(--fresh)
    local restore_rc=0
    dc run --rm --no-deps -T backup-worker python -m scripts.backup.restore "${args[@]}" || restore_rc=$?
    case "$restore_rc" in
        0) ;;
        2)
            _backup_restore_refused; return 1
            ;;
        *)
            _backup_stay_stopped "the restore did not finish (./openprocessor backup maintenance status says where it stopped)"
            return 1
            ;;
    esac
    log_success "restored restore point ${point}: the library is back in the database"
    dc up -d || {
        _backup_restored_not_up "the services did not start"; return 1
    }
    # always 1: 2 is this command's "refused, nothing was restored"
    api_ready_wait "localhost:${API_PORT}" "${OP_READY_TIMEOUT:-$API_READY_DEFAULT_TIMEOUT_S}" || {
        _backup_restored_not_up "the app is not ready"; return 1
    }
    log_success "the app runs on the restored library"
}

_backup_maintenance() {
    case "${1:-}" in
        status) _backup_py_online maintenance status ;;
        resume)
            dc up -d --wait valkey backup-worker || return 1
            _backup_py_online maintenance resume
            ;;
        *)
            log_error "usage: openprocessor backup maintenance status|resume"; return 2
            ;;
    esac
}

# target password NAME --file PATH: a place whose repository was made by another install (a restore onto a new
# machine) is opened with that install's password. The file is copied over secrets/backup/NAME/repository_password
# (restic reads it as RESTIC_PASSWORD_FILE: https://restic.readthedocs.io/en/stable/030_preparing_a_new_repo.html);
# the password it replaces is kept beside it, mode 600, so nothing is lost. No password is ever printed.
_backup_target_password() {
    local name="${1:-}" file="" dir dest kept
    shift || true
    while (($# > 0)); do
        case "$1" in
            --file)
                [[ -n "${2:-}" ]] || {
                    log_error "--file needs a value"; return 2
                }
                file="$2"; shift 2
                ;;
            *)
                log_error "unknown option for backup target password: $1"; return 2
                ;;
        esac
    done
    if [[ ! "$name" =~ ^[a-z0-9][a-z0-9_-]{0,31}$ ]] || [[ -z "$file" ]]; then
        log_error "usage: openprocessor backup target password NAME --file PATH"
        return 2
    fi
    dir="${PROJECT_DIR}/secrets/backup/${name}"
    dest="${dir}/repository_password"
    [[ -d "$dir" ]] || {
        log_error "no backup place named '${name}' on this install (secrets/backup/${name} is missing)"; return 2
    }
    [[ -f "$file" && -s "$file" ]] || {
        log_error "${file} is not a non-empty password file"; return 2
    }
    if [[ -e "$dest" && "$file" -ef "$dest" ]]; then
        log_error "${file} already is this place's password file"; return 2
    fi
    if [[ -e "$dest" ]]; then
        kept="${dest}.replaced-$(date -u +%Y%m%dT%H%M%SZ)"
        (
            umask 077
            cp -- "$dest" "$kept"
        ) || return 1
        chmod 600 "$kept"
    fi
    (
        umask 077
        cp -- "$file" "$dest"
    ) || return 1
    chmod 600 "$dest"
    log_info "the password of '${name}' is now the one in ${file}${kept:+; the old one is kept in ${kept#"${PROJECT_DIR}"/}}"
}

cmd_backup() {
    local sub="${1:-}"
    shift || true
    case "$sub" in
        init) _backup_init "$@" ;;
        target)
            local action="${1:-}"
            shift || true
            case "$action" in
                add) _backup_target_add "$@" ;;
                list) _backup_py_db target list ;;
                password) _backup_target_password "$@" ;;
                remove)
                    [[ -n "${1:-}" ]] || {
                        log_error "usage: openprocessor backup target remove NAME"; return 2
                    }
                    _backup_py target remove "$1"
                    ;;
                *)
                    log_error "$_BACKUP_USAGE"; return 2
                    ;;
            esac
            ;;
        now | verify | list) _backup_gateway_cmd "$sub" "$@" ;;
        restore) _backup_restore "$@" ;;
        recovery-sheet)
            _backup_host_dir_args
            _backup_py_db recovery-sheet "${_BACKUP_HOST_ARGS[@]}"
            ;;
        maintenance) _backup_maintenance "$@" ;;
        *)
            log_error "$_BACKUP_USAGE"; return 2
            ;;
    esac
}
