#!/bin/bash
# =============================================================================
# secrets_control_plane.sh - Postgres, Valkey, Flower, library and engine-client secrets
# =============================================================================
# Created as the installing user, mode 600 in 700 directories, with umask 077 before compose
# runs (else Docker creates a root-owned directory). Missing or empty files are created, existing
# ones are never rotated, so the same call serves a fresh install, `upgrade` and `repair`.
# A value is written by the printf builtin and never becomes an argument of another process.
#
# Ownership rule (spikes S0 and S1, "rule B"): the files stay owned by the installing user at mode
# 600 in 700 directories. Postgres reads its superuser password as root and keeps CAP_DAC_OVERRIDE
# for it. Valkey runs as the installing user (`user: OP_UID:OP_GID`, recorded in an existing .env
# below), because the image's own drop to uid 999 cannot read those files. The application image
# runs as uid 1000, so the installing user should be uid 1000 as for secrets/vlm. The same holds for
# secrets/huggingface (700): model-export runs as uid 1000 and huggingface_hub catches only a missing token file,
# so on a host whose installing user is another uid every Hub call in model-export, ungated downloads included,
# fails with PermissionError.

[[ -n "${_SECRETS_CONTROL_PLANE_SH_LOADED:-}" ]] && return 0
_SECRETS_CONTROL_PLANE_SH_LOADED=1

# The library directory by expansion: no `dirname` process per sourced file (a bare name has no slash).
_SECRETS_CONTROL_PLANE_SH_DIR="${BASH_SOURCE[0]}"
[[ "$_SECRETS_CONTROL_PLANE_SH_DIR" == */* ]] && _SECRETS_CONTROL_PLANE_SH_DIR="${_SECRETS_CONTROL_PLANE_SH_DIR%/*}" || _SECRETS_CONTROL_PLANE_SH_DIR=.
# shellcheck source=env_generator.sh
source "${_SECRETS_CONTROL_PLANE_SH_DIR}/env_generator.sh"

# _cp_random -> 48 hex characters on stdout
_cp_random() {
    head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n'
}

# _cp_refuse_directory FILE -> fail when FILE is a directory. Docker creates a root-owned directory at a
# missing bind-mount path; never delete it for the user.
_cp_refuse_directory() {
    local file="$1"
    [[ -d "$file" ]] || return 0
    echo "error: $file is a directory (Docker creates one when a container starts before the secrets exist)." >&2
    echo "  Stop the stack, remove it yourself (it may be root-owned: sudo rm -r '$file'), then rerun." >&2
    return 1
}

# _cp_ensure_empty_file FILE -> create an empty FILE at mode 600 when none exists; never writes into an
# existing one. An empty credential file means "use the default chain" (the bucket settings, lane BK1).
_cp_ensure_empty_file() {
    local file="$1"
    _cp_refuse_directory "$file" || return 1
    [[ -e "$file" ]] && return 0
    (
        umask 077
        : > "$file"
    ) || return 1
    chmod 600 "$file"
}

# _cp_ensure_file FILE [PREFIX] -> create FILE with PREFIX + a random value unless it has content
_cp_ensure_file() {
    local file="$1" prefix="${2:-}" value
    _cp_refuse_directory "$file" || return 1
    [[ -f "$file" && -s "$file" ]] && return 0
    value="$(_cp_random)" || return 1
    [[ -n "$value" ]] || return 1
    (
        umask 077
        printf '%s%s' "$prefix" "$value" > "$file"
    ) || return 1
    chmod 600 "$file"
}

# _cp_fernet_key -> a Fernet key on stdout: 32 random bytes in URL-safe base64, 44 characters
# (https://cryptography.io/en/latest/fernet/#cryptography.fernet.Fernet.generate_key)
_cp_fernet_key() {
    head -c 32 /dev/urandom | base64 | tr '+/' '-_' | tr -d '\n'
}

# _cp_ensure_fernet_file FILE -> create FILE with one Fernet key unless it has content. The file holds
# keys one per line, newest first (MultiFernet); an existing file is never rewritten, a rotation adds
# a line on top by hand.
_cp_ensure_fernet_file() {
    local file="$1" value
    _cp_refuse_directory "$file" || return 1
    [[ -f "$file" && -s "$file" ]] && return 0
    value="$(_cp_fernet_key)" || return 1
    [[ "${#value}" -eq 44 ]] || return 1
    (
        umask 077
        printf '%s\n' "$value" > "$file"
    ) || return 1
    chmod 600 "$file"
}

# _cp_ensure_base64_file FILE -> create FILE with 32 random bytes in base64 (44 characters) unless it has
# content. The default backup repository's password must exist before the first backup and is never
# rotated: losing it loses the copies (https://restic.readthedocs.io/en/stable/070_encryption.html).
_cp_ensure_base64_file() {
    local file="$1" value
    _cp_refuse_directory "$file" || return 1
    [[ -f "$file" && -s "$file" ]] && return 0
    value="$(head -c 32 /dev/urandom | base64 | tr -d '\n')" || return 1
    [[ "${#value}" -eq 44 ]] || return 1
    (
        umask 077
        printf '%s' "$value" > "$file"
    ) || return 1
    chmod 600 "$file"
}

# ensure_backup_secrets ROOT -> secrets/backup/local/repository_password (the default backup target's
# password) and secrets/backup/verify_db_password (the scratch server a verify restores into), mode 600
# in 700 folders, created here so Docker never makes the bind-mounted file a root-owned folder. Existing
# files are never rewritten, so `backup init` run twice, or on a machine that already has them, changes nothing.
ensure_backup_secrets() {
    local sdir="${1:-.}/secrets/backup"
    (
        umask 077
        mkdir -p "$sdir/local"
    ) || return 1
    chmod 700 "$sdir" "$sdir/local"
    _cp_ensure_base64_file "$sdir/local/repository_password" || return 1
    _cp_ensure_base64_file "$sdir/verify_db_password" || return 1
}

# ensure_storage_secret_files ROOT -> secrets/storage_s3 (the bucket credentials the store services mount
# at /run/secrets/op_s3) and secrets/storage_s3_local (the root user of the local S3 server profile),
# each file empty at mode 600 when missing and never rotated; compose bind-mounts both folders.
ensure_storage_secret_files() {
    local sdir="${1:-.}/secrets" dir file
    for dir in storage_s3 storage_s3_local; do
        (
            umask 077
            mkdir -p "$sdir/$dir"
        ) || return 1
        chmod 700 "$sdir/$dir"
    done
    for file in storage_s3/access_key_id storage_s3/secret_access_key \
        storage_s3_local/root_user storage_s3_local/root_password; do
        _cp_ensure_empty_file "$sdir/$file" || return 1
    done
}

# SERVICE_KEY_NAMES: the services that call the API with a key of their own (SERVICE_KEY_SCOPES in
# src/services/accounts/service_keys.py; tests/installer keeps the two lists equal).
SERVICE_KEY_NAMES=(detection-worker vlm-worker)

# ensure_service_key_files ROOT -> secrets/service_keys/<name>, each empty at mode 600 when missing and
# never rewritten: compose bind-mounts each file, and a missing one becomes a root-owned directory. The
# keys are written into them by `./openprocessor user service-keys` (the database must be up).
ensure_service_key_files() {
    local sdir="${1:-.}/secrets" name
    (
        umask 077
        mkdir -p "$sdir/service_keys"
    ) || return 1
    chmod 700 "$sdir/service_keys"
    for name in "${SERVICE_KEY_NAMES[@]}"; do
        _cp_ensure_empty_file "$sdir/service_keys/$name" || return 1
    done
}

# _cp_remove_empty_dir PATH -> the empty folder Docker leaves at a missing file's path is removed; a folder this user
# cannot remove is named with the command that does.
_cp_remove_empty_dir() {
    [[ -d "$1" ]] || return 0
    rmdir "$1" 2> /dev/null && return 0
    echo "error: $1 is a folder where a file belongs, and it cannot be removed (it holds files, or this user may not)." >&2
    echo "  Stop the stack, remove it yourself (it may be root-owned: sudo rm -r '$1'), then rerun." >&2
    return 1
}

# ensure_engine_client_files ROOT [SECRETS_DIR] -> secrets/engine/{clients.toml,clients/openprocessor}: who may call
# the frame engine, and the product's secret. The engine mounts the folder, each caller of the product the one secret
# file; mode 600 in 700 folders (rule B above: the engine and the app images run as uid 1000). Each file is written
# only when missing or empty and never rewritten: a person adds clients to clients.toml. SECRETS_DIR is for a stack
# that mounts another checkout's secrets (`make` passes OP_SECRETS_DIR). The variable is not read here: an installed
# folder keeps its secrets in its own ./secrets.
ensure_engine_client_files() {
    local dir="${2:-${1:-.}/secrets}/engine" secret clients
    secret="$dir/clients/openprocessor"
    clients="$dir/clients.toml"
    (
        umask 077
        mkdir -p "$dir/clients"
    ) || return 1
    chmod 700 "$dir" "$dir/clients" || return 1
    _cp_remove_empty_dir "$secret" || return 1
    _cp_remove_empty_dir "$clients" || return 1
    _cp_ensure_file "$secret" || return 1
    [[ -s "$clients" ]] && return 0
    # Written beside and renamed: a half-written file would never be written again.
    (
        umask 077
        cat > "$clients.new" << 'TOML'
# Who may call the frame engine. secret_file is the path inside the engine's container, which mounts this folder.
[[client]]
name = "openprocessor"
secret_file = "/run/secrets/op_engine/clients/openprocessor"
max_class = "live"
max_in_flight = 512
mounts = ["landing", "source", "projects"]
operator = true
TOML
    ) || return 1
    chmod 600 "$clients.new" && mv -f "$clients.new" "$clients"
}

# ensure_tls_dir ROOT [--check] -> secrets/tls (the folder the web app and phone upload mount for the
# certificate and key) made by the installing user at mode 755: the containers mount only this folder and
# read it as their own users (nginx as uid 101) and both files are 644; at 700 nginx found no certificate,
# served plain http while the API expected https, and nobody could sign in. secrets/ stays 700. Docker creates a missing bind source as root
# (https://docs.docker.com/engine/storage/bind-mounts/), after which nothing here can write into it:
# an unwritable empty folder is replaced (the parent is the user's, so rmdir works); one with files in it
# is refused with the exact command that hands it back. With --check nothing is created or removed, so
# the installer can refuse before it stops anything.
ensure_tls_dir() {
    local root="${1:-.}" tls="${1:-.}/secrets/tls"
    if [[ -d "$tls" && ! -w "$tls" ]]; then
        if [[ -n "$(ls -A "$tls" 2> /dev/null)" ]]; then
            echo "error: ${tls} is not writable by this user (Docker made it root-owned) and holds files." >&2
            echo "  Hand it back, then run this again: sudo chown -R \"\$(id -u):\$(id -g)\" ${tls}" >&2
            return 1
        fi
        [[ "${2:-}" == --check ]] || rmdir "$tls" || return 1
    fi
    [[ "${2:-}" == --check ]] && return 0
    (
        umask 077
        mkdir -p "$root/secrets" "$tls"
    ) || return 1
    chmod 700 "$root/secrets" && chmod 755 "$tls"
}

# _cp_ensure_grafana_password SDIR -> secrets/grafana/admin_password: a random value when the file has none, never
# rotated. Grafana runs as its own uid (472), not the installing user's, so the folder is 755 and the file 644 (the
# mode is set every call, so a value the upgrade moved out of .env at 600 becomes readable); secrets/ itself stays
# 700, so no other host user reaches it. Grafana reads the file only when it creates its database, so the gateway
# wrapper in docker-compose.yml sets it on an existing volume at every start (grafana cli admin reset-admin-password).
_cp_ensure_grafana_password() {
    local dir="$1/grafana"
    (
        umask 077
        mkdir -p "$dir"
    ) || return 1
    _cp_ensure_file "$dir/admin_password" || return 1
    chmod 755 "$dir" && chmod 644 "$dir/admin_password"
}

# _cp_ensure_vlm_env_key SDIR -> the built-in VLM endpoint's key is secrets/vlm/env_endpoint. An install that
# stored its key as secrets/vlm/env (0.7.0 read that file before the environment) has it moved there once. It is
# moved, not copied: secret:env is valid on any endpoint, so a second copy would let an endpoint with another
# base_url send the built-in's key away, which secret:env_endpoint refuses. A stored endpoint that named
# secret:env then shows its key as missing, and its key is set again with `openprocessor vlm key set`.
_cp_ensure_vlm_env_key() {
    local dir="$1/vlm"
    [[ -s "$dir/env" && ! -e "$dir/env_endpoint" ]] || return 0
    mv "$dir/env" "$dir/env_endpoint" && chmod 600 "$dir/env_endpoint"
}

# ensure_control_plane_secrets ROOT [IMAGE] -> secrets/{postgres,valkey,flower,library,smtp,transcribe,huggingface,grafana,engine}
# under ROOT (and the secrets/vlm directory, so Docker never creates it root-owned). secrets/huggingface/token is empty
# until the installer or the owner puts the Hugging Face token there; secrets/grafana/admin_password is random. secrets/library holds the calendar
# token key; the owner adds google_oauth_client.json beside it. secrets/smtp is empty until the owner adds the
# mail account's `password` file (OP_SMTP_PASSWORD_FILE); the directory exists so Docker never creates it root-owned.
# secrets/transcribe is empty until the owner adds the OpenTranscribe service token as `token`
# (OP_TRANSCRIBE_TOKEN_FILE); the directory exists for the same reason.
ensure_control_plane_secrets() {
    local root="${1:-.}" image="${2:-}" sdir pw
    sdir="$root/secrets"
    # 0.6.0 bind-mounts ./secrets/vlm without creating it, so Docker made ./secrets root-owned on
    # an install that never stored a remote VLM key; hand it back through the image, as the
    # installer does for models/ and data/.
    if [[ -d "$sdir" && ! -w "$sdir" ]]; then
        [[ -n "$image" ]] || image="$(env_get_key "$root/.env" OP_API_IMAGE 2> /dev/null || env_get_key "$root/.install/managed.env" OP_API_IMAGE 2> /dev/null || true)"
        [[ -n "$image" ]] || image="${OP_IMAGE_REPO:-davidamacey}/openprocessor:${OP_IMAGE_TAG:-latest}"
        docker run --rm --user 0 --entrypoint chown -v "${root}:/w" "$image" \
            -R "$(id -u):$(id -g)" /w/secrets || return 1
    fi
    (
        umask 077
        mkdir -p "$sdir/vlm" "$sdir/postgres" "$sdir/valkey" "$sdir/flower" "$sdir/library" "$sdir/smtp" "$sdir/transcribe" "$sdir/huggingface"
    ) || return 1
    chmod 700 "$sdir" "$sdir/vlm" "$sdir/postgres" "$sdir/valkey" "$sdir/flower" "$sdir/library" "$sdir/smtp" "$sdir/transcribe" "$sdir/huggingface"
    _cp_ensure_empty_file "$sdir/huggingface/token" || return 1
    _cp_ensure_grafana_password "$sdir" || return 1
    _cp_ensure_vlm_env_key "$sdir" || return 1
    local name
    for name in super_password owner_password app_password vector_password; do
        _cp_ensure_file "$sdir/postgres/$name" || return 1
    done
    _cp_ensure_file "$sdir/valkey/password" || return 1
    pw="$(< "$sdir/valkey/password")"
    # The conf is derived from the password, so a lost or stale conf is rebuilt, never the password.
    if [[ ! -f "$sdir/valkey/valkey.conf" || "$(< "$sdir/valkey/valkey.conf")" != "requirepass ${pw}" ]]; then
        (
            umask 077
            printf 'requirepass %s\n' "$pw" > "$sdir/valkey/valkey.conf"
        ) || return 1
    fi
    chmod 600 "$sdir/valkey/valkey.conf"
    _cp_ensure_file "$sdir/flower/auth" "admin:" || return 1
    _cp_ensure_fernet_file "$sdir/library/token_key" || return 1
    ensure_storage_secret_files "$root" || return 1
    ensure_service_key_files "$root" || return 1
    ensure_engine_client_files "$root" || return 1
    ensure_tls_dir "$root" || return 1
    ensure_backup_secrets "$root" || return 1
    # Compose reads these for the valkey service's user; an existing value is never overwritten.
    # They are computed from the installing user, so they live in .install/managed.env (a value a person put in .env
    # stays and wins).
    if [[ -f "$root/.env" ]]; then
        local id_key id_value
        for id_key in OP_UID OP_GID; do
            id_value="$(id -u)"
            [[ "$id_key" == OP_UID ]] || id_value="$(id -g)"
            env_get_key "$root/.env" "$id_key" > /dev/null \
                || env_get_key "$root/.install/managed.env" "$id_key" > /dev/null \
                || {
                    (
                        umask 077
                        mkdir -p "$root/.install"
                    ) && env_set_key "$root/.install/managed.env" "$id_key" "$id_value"
                } || return 1
        done
    fi
    if [[ "$(id -u)" != 1000 ]]; then
        echo "note: the application image runs as uid 1000; secrets owned by uid $(id -u) need a matching host user" >&2
    fi
}
