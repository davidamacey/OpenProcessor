#!/bin/bash
# =============================================================================
# settings_import.sh - import the settings an upgrade moved out of .env into the app
# =============================================================================
# Sourced by the deploy CLI (openprocessor) and by setup-openprocessor.sh from the verified release.
# migrate_retired_env (retired_env.sh) writes the values of the names that now live in the app to
# .install/settings-import.env (mode 600, owned by the installing user); this runs the importer
# (python -m src.services.settings_import, plan 25 section 4.4) on it in a one-off db-migrate container,
# after the migrations and before any app service starts, and deletes the file once it is imported.
# The importer writes a value only where the app has none, is idempotent and prints names only, so a
# run that stopped half way is simply run again. Needs the caller's dc, log_info and log_error, and
# RETIRED_MOVED_ENV and _retired_env_has from retired_env.sh (both callers source that first).
# Limit: the importer runs as the owner of the import file, so the file, secrets/ and the install must belong to
# one user (the normal install). An install made as one user and upgraded with sudo gets a root-owned file, and
# db-migrate (cap_drop ALL) then cannot read secrets/postgres: upgrade as the user that installed.

[[ -n "${_SETTINGS_IMPORT_SH_LOADED:-}" ]] && return 0
_SETTINGS_IMPORT_SH_LOADED=1

# settings_import_file DIR -- the file migrate_retired_env writes for the install in DIR.
settings_import_file() {
    printf '%s/.install/settings-import.env' "$1"
}

# settings_import_pending DIR -- 0 when there is something to import. A dry run rewrites no file, so it
# plans the import for an install whose .env still holds a name that moved.
settings_import_pending() {
    local dir="$1" entry
    [[ -f "$(settings_import_file "$dir")" ]] && return 0
    [[ "${OP_DRY_RUN:-0}" == 1 ]] || return 1
    for entry in ${RETIRED_MOVED_ENV[@]+"${RETIRED_MOVED_ENV[@]}"}; do
        _retired_env_has "$dir/.env" "${entry%%|*}" && return 0
    done
    return 1
}

# settings_import_run DIR -- import the file of the install in DIR, then delete it. Returns 1 when the
# importer refuses a value or cannot run; the file stays, so the next run tries again.
# The file is mode 600 and the container runs as another user by default, so the importer runs as the
# file's owner (the user that owns secrets/, which the container reads the database passwords from):
# https://docs.docker.com/reference/cli/docker/compose/run/ (--user, -v). The migration runs first in the
# same container: the import needs the schema of this release, and `up` runs the migration again as a no-op.
settings_import_run() {
    local dir="$1" file owner
    settings_import_pending "$dir" || return 0
    file="$(settings_import_file "$dir")"
    if [[ -f "$file" ]]; then
        owner="$(stat -c '%u:%g' "$file")" || return 1
    else
        owner="$(id -u):$(id -g)"
    fi
    log_info "importing the settings that moved out of .env into the app (names only are printed)"
    # `migrate check` between the two fails closed: `upgrade` exits 0 without migrating while a restore holds the
    # database; --strict refuses a name with no handler and keeps the file.
    if ! dc run --rm -T --user "$owner" -v "${file}:/run/op-import/settings.env:ro" db-migrate \
        sh -c 'python -m scripts.db.migrate upgrade && python -m scripts.db.migrate check && python -m src.services.settings_import --strict /run/op-import/settings.env'; then
        log_error "the settings import stopped: ${file} still holds your values. Fix the value the message names there (or in .env, where a name put back is moved again by the next run), then run the same command again"
        return 1
    fi
    rm -f "$file"
}
